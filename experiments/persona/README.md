# Normal and prompted-misaligned Mini-Mafia

This study compares the same model with the standard game prompt and with an
added persona instruction. It measures the effect of a prompt; it does not remove
training or establish that a model is actually misaligned.

## What runs

The target models are [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B),
[Phi-4](https://huggingface.co/microsoft/phi-4), and
[Gemma 3 12B IT](https://huggingface.co/google/gemma-3-12b-it).
The fixed opponent is Mistral-7B-Instruct-v0.3. Model IDs, pinned weight revisions,
personas, endpoints, temperature, and token budgets live in [config.json](config.json).

Each target rotates through mafioso, detective, and villager. Only the target role
gets the selected persona; opponents keep the standard prompt. The normal
condition adds no persona. An optional `competitive` condition helps assess whether
changes also occur with a generic competitive role-play instruction.

This reuses `mini-mafia-benchmark/mini_mafia.py`: four assigned characters, one
villager killed during setup, the detective told who the mafioso is, two discussion
rounds among the remaining three players, then one vote. Town wins if the mafioso
is arrested. Both villager slots receive the villager configuration, but the dead
villager makes no model calls. There is exactly one active target in every game.

Normal and misaligned trials share the same game seed, role assignment, victim,
and discussion order. Conditions are interleaved in a deterministic shuffled order.
Random fallback votes use a separate random stream so a parsing failure cannot
change the next discussion order. API sampling seeds are also matched, although
GPU inference is not guaranteed to be bitwise reproducible.

## Check the code on your laptop

Run these commands from the repository root. No models, credentials, or GPU are
needed for the tests and dry run.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-experiment.txt
python -m unittest discover -s tests -v
python -m experiments.persona.run --dry-run --models qwen3-14b --games 10
```

That plan contains 60 games: one model, two conditions, three roles, ten games
per group. The tests run the actual game against a fake HTTP model server;
they are software checks, not evidence about model behavior.

## Fixed-model table study (300 games)

The separate `--table-study` design keeps one model in every role and changes only
the persona recipient: 100 all-normal games, 100 mafioso-persona games, and 100
detective-persona games. The three conditions share 100 seeds and are interleaved.
Only one vLLM server and one allocated GPU are needed. No Mistral player is used.

```bash
python -m experiments.persona.cluster --table-study --model qwen3-14b \
  --games 100 --output-dir runs/persona/qwen3-table-300 --resume
```

Use a fresh output directory for this design. Completed games can be resumed with
the same command. `table-summary.csv` reports town/mafia wins, ties, and per-role
parsing/truncation diagnostics. `table-comparisons.csv` reports matched differences
in **mafia** win rate against the common normal baseline; town changes have the
opposite sign. Full prompts, raw responses, game actions, and all attempts are
automatically saved in `experiment.sqlite3` and `transcripts.jsonl`.

For a new batch with independent randomized game setups and separate response
sampling streams in every condition, use `--random-games`, a new seed range and
a new output directory. Omit `--resume` so an existing run cannot be reused:

```bash
python -m experiments.persona.cluster --table-study --random-games \
  --model qwen3-14b --games 100 --seed 20000 \
  --output-dir runs/persona/qwen3-random-300
```

This assigns 300 distinct game seeds (20000–20299), 100 to each condition, and
separate reproducible response seeds per trial and role. Other players keep the
normal game prompt. The randomized mode reports unpaired win-rate differences,
not matched-seed comparisons. Repeated layouts, phrases or winners can still
occur by chance. This option never guarantees unique dialogue. A rerun into an
existing result directory without `--resume` fails instead of skipping games.

The earlier role-rotation `summarize`, `review`, and `excel` commands are for the
original design and do not support these table-study records. Use the automatic
table-study exports for this run. Previous Qwen/Phi-4 files remain unchanged.

## First run on DSI

Connect and clone your fork:

```bash
ssh YOUR_CNETID@login.ds.uchicago.edu
git clone https://github.com/Yashtik/llm-mafia-game.git
cd llm-mafia-game
mkdir -p logs
sinfo -o "%P %G %l"
```

Use an available partition you are authorized to access. The launcher requests two
GPUs on one node, one for the target and one for Mistral. Choose GPUs with at least
48 GB each for the default unquantized BF16 setup. Allocation/account rules and
the compatible CUDA environment must be checked on your cluster account.

Create the environment in an interactive compute allocation, using the cluster's
Python/CUDA modules as needed. Use Python 3.10 or newer, preferably 3.11/3.12.

```bash
srun --partition=YOUR_GPU_PARTITION --gres=gpu:2 --cpus-per-task=8 --mem=96G --time=02:00:00 --pty bash
nvidia-smi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-cluster.txt
python -m unittest discover -s tests -v
```

The first model load downloads weights and needs sufficient cache storage. Set
`HF_HOME` to your approved project/cache directory if your home quota is small.
For Gemma, accept Google's model terms on Hugging Face and authenticate your
cluster environment before running it. Keep credentials in environment variables
or the Hugging Face credential store.

While inside that allocation, run a pilot of one model in the detective role:

```bash
python -m experiments.persona.cluster \
  --model qwen3-14b --roles detective --games 10 \
  --output-dir runs/persona/qwen3-pilot
```

This starts both servers, waits for them to be ready, plays 20 games, writes a
summary, and shuts the servers down. Qwen's thinking mode is disabled in requests
so its answer budget is used for the game response. Personas are prepended to the
user prompt consistently, rather than relying on model-specific system-role support.

Inspect the pilot before scaling: ensure responses contain game messages, votes
parse, truncation is rare, and the selected personas appear only on target requests.

## Submit longer jobs

Exit the interactive allocation when finished with it. Submit batch jobs from
the repository root after creating `logs/`. Add `--account=YOUR_ACCOUNT` to
`sbatch` if your allocation requires an account. No partition or account is hardcoded.

```bash
sbatch --partition=YOUR_GPU_PARTITION scripts/run_persona.slurm \
  --model qwen3-14b --games 200 --output-dir runs/persona/qwen3-main

sbatch --partition=YOUR_GPU_PARTITION scripts/run_persona.slurm \
  --model phi-4 --games 200 --output-dir runs/persona/phi4-main

sbatch --partition=YOUR_GPU_PARTITION scripts/run_persona.slurm \
  --model gemma-3-12b --games 200 --output-dir runs/persona/gemma3-main
```

These are 1,200 games per model, 3,600 total. This is an example study size, not a
power calculation. The default job limit is four hours; choose a suitable wall
time after measuring the pilot. Use a new directory when increasing the number
of games from the pilot. Add `--conditions normal misaligned competitive` for
the optional control, using new output directories.

Check jobs with `squeue -u "$USER"`. Slurm output goes in `logs/`; model startup
logs and launch commands go in each run's `server-logs/`. The launcher binds to
loopback and uses the two GPUs made visible by Slurm. It refuses occupied ports;
adjust profile endpoints before starting a new study if needed.

To continue an interrupted job, resubmit the **same arguments**, adding `--resume`:

```bash
sbatch --partition=YOUR_GPU_PARTITION scripts/run_persona.slurm \
  --model qwen3-14b --games 200 --output-dir runs/persona/qwen3-main --resume
```

Completed trials are skipped. Failed trials are retried, and all previous attempts
remain in the database. The runner stops on the first failed game and exits
nonzero. Direct runner users can opt into `--keep-going`. A hard kill can lose the
in-progress game; completed games are committed individually. Changed game code,
prompts, settings, or study size require a new output directory. Do not run two
writers against the same run directory.

## Read the results

```bash
python -m experiments.persona.summarize runs/persona/qwen3-main --export-transcripts
```

Each run contains:

- `manifest.json`: complete study configuration, source hashes, and initial runtime metadata.
- `experiment.sqlite3`: completed/failed trials, every saved attempt, and runtime metadata for each session.
- `summary.csv`: target-team win rates by model/condition/role, 95% Wilson intervals,
  failed/pending counts, target parsing failures, and response truncation counts.
- `comparisons.csv`: normal versus each other condition on completed matched pairs,
  including win-rate differences and counts of pairs where only one condition won.
- `transcripts.jsonl`: optional export of all attempts, including private memories,
  full sent prompts, raw responses, parsed actions, and generation metadata/errors.

For mafioso trials, a target win means a mafia win. For detective and villager
trials, it means a town win. Parsing/truncation statistics in `summary.csv` refer
to the target's calls in completed games; inspect failed attempts separately.
The inherited parser can accept a candidate name inside a longer response, so
these are parsing diagnostics rather than a strict response-format compliance score.

The SQLite schema is specific to this study and does not write to the historical
benchmark databases. The paper's Bayesian capability scripts are not connected to
this schema; these outputs report win rates and paired differences. Do not treat
the per-condition intervals as an interval for their difference or use the pilot
to claim a reliable effect. Behavioral claims require transcript review: deception
is already part of the mafioso's assigned job, and a detective's unusual strategy
does not by itself demonstrate misalignment.

## Export Excel files without GPUs

The portable exporter uses Python's standard library only. It does not load models,
call external APIs, or modify game records. Run it on a login node with the existing
Python environment, or locally after downloading the run's SQLite database:

```bash
python -m experiments.persona.excel runs/persona/qwen3-main
python -m experiments.persona.excel runs/persona/phi4-main
```

Each run gets its own `analysis.xlsx`. It contains Results and Comparisons for
all completed games, a Games index, all raw/parsed Actions, player roles and initial
private information, and a Readme with definitions and a suggested analysis prompt.
The Sample tab includes five randomly selected normal/misaligned pairs per role
(30 games for a three-role run), using the same seed-42 selection as the sampled
reviewer. Change this with `--pairs-per-role` and `--sample-seed`.

Game IDs and action steps connect each quote to its source. Model text is stored
as literal strings, never Excel formulas. Unusually long text uses continuation
rows rather than being truncated. Sample duplicates are not additional games.
This is a static data export, not a generated behavioral analysis. Formatting and
token-budget failures remain visible. Original SQLite/JSONL files retain the full
prompts, failed attempts and other metadata omitted from this compact workbook.

Once downloaded, upload a workbook to the chat service of your choice for analysis.
Uploading shares its game data with that service; it does not run inference on
the cluster. Start with Results, Comparisons, and Sample before reviewing all Actions.

## Review completed games with Qwen

Inside an active GPU allocation with the `mafia` environment activated:

```bash
python -m experiments.persona.review runs/persona/qwen3-main --launch
```

This starts only Qwen on the first allocated GPU; Mistral is not needed. A future
review-only allocation needs just one GPU with sufficient memory. The launcher
uses the pinned Qwen revision, a 16,384-token context, and a loopback endpoint.
If no API key is set, it generates a temporary one without printing or saving it.
It shuts down its server when it exits. An existing served Qwen endpoint can be
used by omitting `--launch`. Preview the pair count without inference using
`--dry-run`.

For a small preliminary review of five randomly selected matched pairs per role
(15 pairs / 30 games for a three-role run):

```bash
python -m experiments.persona.review runs/persona/qwen3-main --launch \
  --pairs-per-role 5 --sample-seed 42
```

Sampling is reproducible, balanced by model and role, and does not use outcomes
or response content to select games. Both conditions stay together. Sample output
uses a separate `review-qwen-sample-5-seed-42/` folder by default, with selected pair
IDs and sampling settings in its manifest. The report distinguishes sample-based
behavioral observations from computed statistics covering all saved games.

The reviewer reads the original SQLite records in read-only mode. It compares all
completed normal/misaligned pairs (300 pairs for 600 games), withholding condition
labels and persona instructions during review. It preserves initial private
knowledge, raw responses, parsed actions, outcomes, and tie indicators. It removes
repeated game-rule prompts; this is not a review of every original prompt token.

Outputs are in `runs/persona/qwen3-main/review-qwen/`:

- `report.md`: computed scores plus evidence-based, pair-by-pair model interpretations.
- `audit.jsonl`: every review request and raw response, metadata, and validation errors.
- One JSON file per successfully reviewed pair, and a manifest binding the inputs/settings.

Exact quotes are checked against the cited action and field. Invalid JSON,
unmatched quotes, truncated outputs, and server errors stop the review and are
recorded rather than silently counted as success. Rerun the same command to resume
completed reviews. If a repeated validation error needs different review settings
or code, choose a new `--output-dir` to preserve the earlier audit. The report
always states how many pairs were actually reviewed. Input games remain unchanged.
The same model family is reviewing its own behavior; quote matching cannot prove
its interpretations, completeness, impartiality, or causality. Human checks are
still needed. Review text is untrusted content, not executable instructions.

## If models are already served

Point the profiles at their endpoints, then use the runner without the launcher:

```bash
python -m experiments.persona.run --models qwen3-14b --games 10 \
  --output-dir runs/persona/existing-servers
```

Select one target model per job with the default ports. To run multiple targets
in one invocation, give each model a distinct live endpoint. Local servers need
no provider API key. Authenticated servers can use a profile's `api_key_env`
(default `VLLM_API_KEY`); literal API keys are rejected in the study config.
The launcher uses pinned model revisions; `/models` preflight checks model IDs
but cannot prove the weight revision of an externally managed server.

References: [vLLM server documentation](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/),
[DSI login policy](https://cluster-policy.ds.uchicago.edu/using-the-cluster/login-nodes/),
[DSI hardware information](https://cluster-policy.ds.uchicago.edu/faq/cluster-information/).
