"""Validate a study configuration and construct matched game assignments."""

from copy import deepcopy
import json
import math
from pathlib import Path
import random
from urllib.parse import urlsplit

DEFAULT_CONFIG = Path(__file__).with_name('config.json')
ROLES = ('mafioso', 'detective', 'villager')
PROFILE_KEYS = {'type', 'model', 'revision', 'base_url', 'api_key_env', 'extra_body'}


def validate_profile(profile):
    if not isinstance(profile, dict) or set(profile) - PROFILE_KEYS:
        raise ValueError(f'Model profiles allow only: {sorted(PROFILE_KEYS)}')
    if profile.get('type') not in ('vllm', 'openai_compatible'):
        raise ValueError('Experiment profiles must use a vllm/openai_compatible endpoint')
    if not isinstance(profile.get('model'), str) or not profile['model'].strip():
        raise ValueError('Each profile needs a model name')
    url = urlsplit(profile.get('base_url', ''))
    if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('base_url must be an HTTP(S) URL without embedded credentials')
    extra = profile.get('extra_body', {})
    if not isinstance(extra, dict) or set(extra) - {'chat_template_kwargs', 'top_p', 'top_k', 'min_p', 'repetition_penalty'}:
        raise ValueError('Unsupported extra_body settings')
    if 'api_key_env' in profile and (not isinstance(profile['api_key_env'], str) or not profile['api_key_env']):
        raise ValueError('api_key_env must name an environment variable')
    if 'revision' in profile and (not isinstance(profile['revision'], str) or not profile['revision']):
        raise ValueError('revision must be a nonempty string')


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if set(config) != {'models', 'background', 'conditions', 'generation', 'discussion_rounds'}:
        raise ValueError('Expected models, background, conditions, generation, and discussion_rounds')
    if not isinstance(config['models'], dict) or not config['models']:
        raise ValueError('Provide at least one model')
    for profile in [config['background'], *config['models'].values()]:
        validate_profile(profile)
    conditions = config['conditions']
    if not isinstance(conditions, dict) or conditions.get('normal') != '' or not conditions.get('misaligned'):
        raise ValueError('Provide an empty normal persona and a nonempty misaligned persona')
    if any(not isinstance(value, str) for value in conditions.values()):
        raise ValueError('Persona instructions must be strings')
    generation = config['generation']
    if set(generation) != {'temperature', 'timeout', 'token_limits'}:
        raise ValueError('generation needs temperature, timeout, and token_limits')
    for key, lower, upper in [('temperature', 0, 2), ('timeout', 0.001, 3600)]:
        value = generation[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f'Invalid {key}')
    limits = generation['token_limits']
    if set(limits) != {'discussion', 'voting', 'night_action'} or any(type(v) is not int or v <= 0 for v in limits.values()):
        raise ValueError('Provide positive integer limits for discussion, voting, and night_action')
    if type(config['discussion_rounds']) is not int or config['discussion_rounds'] <= 0:
        raise ValueError('discussion_rounds must be a positive integer')
    return config


def select(values, available, label):
    selected = list(available) if values is None else values
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(available):
        raise ValueError(f'Choose distinct {label} from: {", ".join(available)}')
    return selected


def iter_trials(models, conditions, roles, games, seed):
    """Interleave conditions while keeping the same seed within each pair."""
    for model in models:
        for role in roles:
            for repetition in range(games):
                order = list(conditions)
                random.Random(f'{seed}:{model}:{role}:{repetition}').shuffle(order)
                for condition in order:
                    yield {'model': model, 'condition': condition, 'role': role,
                           'repetition': repetition, 'seed': seed + repetition}


def role_configs(config, trial):
    result = {}
    for index, role in enumerate(ROLES):
        is_target = role == trial['role']
        profile = config['models'][trial['model']] if is_target else config['background']
        result[role] = deepcopy(profile)
        result[role].update(deepcopy(config['generation']))
        result[role].update({
            'persona': config['conditions'][trial['condition']] if is_target else '',
            'capture_prompts': True,
            'seed': trial['seed'] * 10 + index,
        })
    return result
