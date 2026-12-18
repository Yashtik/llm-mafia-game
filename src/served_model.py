"""Client for locally served models using the OpenAI chat protocol."""

import os
import time


class ServedModel:
    """Use an explicit endpoint, without falling back to another model."""

    def __init__(self, config):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install requirements-experiment.txt to use served models") from exc

        self.model = config['model']
        self.display_name = self.model
        self.temperature = config.get('temperature', 0.7)
        self.extra_body = config.get('extra_body', {})
        reserved = {'model', 'messages', 'temperature', 'max_tokens', 'seed', 'stream'}
        if reserved.intersection(self.extra_body):
            raise ValueError("extra_body cannot override model, messages, sampling, or streaming")
        self.seed = config.get('seed')
        self.calls = 0
        self.last_response = None
        self.client = OpenAI(
            base_url=config['base_url'],
            api_key=os.getenv(config.get('api_key_env', 'VLLM_API_KEY')) or 'local',
            timeout=config.get('timeout', 120.0),
            max_retries=0,
        )

    def check_model(self):
        """Catch wrong ports/model names before starting a batch."""
        available = [model.id for model in self.client.models.list().data]
        if self.model not in available:
            raise RuntimeError(f"Server does not serve {self.model!r}; available: {available}")
        return available

    def generate(self, prompt, max_tokens=50):
        self.last_response = None
        params = {
            'model': self.model,
            'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': max_tokens,
            'temperature': self.temperature,
            'extra_body': self.extra_body,
        }
        if self.seed is not None:
            params['seed'] = self.seed + self.calls
        self.calls += 1
        started = time.monotonic()
        response = self.client.chat.completions.create(**params)
        if not response.choices:
            raise RuntimeError('Model server returned no choices')
        choice = response.choices[0]
        self.last_response = {
            'id': response.id,
            'model': response.model,
            'finish_reason': choice.finish_reason,
            'usage': response.usage.model_dump() if response.usage else None,
            'seconds': time.monotonic() - started,
            'seed': params.get('seed'),
        }
        if not choice.message.content or not choice.message.content.strip():
            raise RuntimeError(f"Model returned empty content ({choice.finish_reason})")
        return choice.message.content.strip()

    def close(self):
        self.client.close()
