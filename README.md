# adrevo <a href="https://zia1138.github.io/adrevo"><img src="docs/adrevo.png" align="right" alt="adrevo" /></a>

Adrevo searches for better implementations of a Harbor task. Ray runs trials in parallel. A Python driver chooses which workers run next, when to distill guidance and when to restart. Harbor handles every agent call, including planning and distillation.

> Experimental software for research and algorithm development.

## Run circle packing

Install Python 3.13+, uv and Docker. Each Ray worker needs the same Adrevo environment, the Harbor CLI on its PATH, Docker access and credentials for its assigned agents. Only the driver needs the project and archive directories. Ray transports task inputs and results. Any external resources referenced by a job or benchmark still need to be accessible on the workers.

The [simple configuration](examples/circle_packing/config_simple.py) runs one proposal and one optimization with a single Pi worker using Fireworks Inkling 2 Small. It requires `FIREWORKS_API_KEY`. Provider usage can incur charges. Add `--max-races 2` to see how a valid first winner seeds the next race.

```bash
uv sync
uv run adrevo run examples/circle_packing --config config_simple.py --verbose
```

The full [example configuration](examples/circle_packing/config.py) includes Codex and Claude Code in the `frontier` tier. Review the model names, worker counts and provider access before running the full search.

```bash
uv run adrevo run examples/circle_packing --config config.py --coordination peer --verbose
```

## Harbor tasks

Each linked module contains the task builder, prompt, Ray worker and output reader. Optimization uses the benchmark's own Dockerfile and execution users. For planning and distillation, [harbor.py](src/adrevo/harbor.py) writes the same Dockerfile into each task. It runs the agent as `agent` and the verifier as `root`.

The auxiliary Dockerfile installs Python and Pi and creates a writable `/app/output/` before copying `environment/input/` to `/app/input/`. Docker can reuse the installation layers on the same builder when inputs change. No manual build or image tag is required. Planners inspect the incumbent workspace at `/app/input/app/`. Its `AGENTS.md` describes the project and records prior findings.

| Task | Inputs | Required output |
| --- | --- | --- |
| [Proposal](src/adrevo/proposal.py) | Planning inputs | One nonblank `/app/output/strategy.md` |
| [Negotiation](src/adrevo/negotiation.py) | Planning inputs, worker ID and `proposals.json` keyed by worker ID | Revised `/app/output/strategy.md` |
| [Portfolio](src/adrevo/portfolio.py) | Planning inputs and ordered `workers.json` | `/app/output/strategies.json` containing one nonblank string per slot in order |
| [Optimization](src/adrevo/optimization.py) | Original benchmark, current workspace, strategy and optional starting score | Nonempty `/app`, passing validity metric and finite score |
| [Distillation](src/adrevo/distillation.py) | Incumbent `app/` and annotated optimizer notebooks from the selected races | Nonblank `/app/output/AGENTS.md` |

For planning and distillation, Harbor checks that the answer file exists and has content. The driver validates the archived answer before using it. Optimization uses the benchmark’s own verifier.

## Configure a search

Define `get_adrevo_config()` in the project’s `config.py`. Create and return an [AdrevoConfig](src/adrevo/config.py). You can set fields in the constructor or update them before returning the object. See the [circle packing config](examples/circle_packing/config.py) for a complete example. Each `Assignment(job_yaml_path, copies)` allocates that many worker slots. Use one agent per Harbor v2 YAML and absolute paths for external resources referenced inside the YAML. Every job runs one sample with zero retries in a private task and output directory.

`tier.job_yaml_paths()` returns one path per worker slot in assignment order. The driver reads the selected file and sends its bytes as `job_yaml` to each Ray worker. The trial record stores the original filename as `job_yaml_name`. Only [harbor.py](src/adrevo/harbor.py) interprets the YAML and writes the trial-specific `job.yaml`.

Optimization copies the project YAML byte for byte. Set `tasks: [{path: ./}]` and omit datasets and `job_name`. Keep Harbor's defaults for `jobs_dir` (`jobs`), `n_samples` (1) and `retry.max_retries` (0). Adrevo validates these settings before launching workers.

For planning and distillation, Adrevo builds a fresh Docker job using the selected harness, model, endpoint, credential references, agent environment variables and harness options. Adrevo sets `skip_install: true` for Pi and lets Harbor install other harnesses. The generated `task.toml` sets the timeouts, and Harbor collects only `/app/output`.

CLI paths in the Python config resolve from the project directory. Use `--config` to select a different Python file, `--results-dir` to write under a new base directory grouped by project name, and `--ray-address` to connect to a cluster. `--max-races` applies across the entire search. Each race can involve many paid trials.

To keep worker and Harbor temporary directories on disk for debugging, set `ADREVO_DEBUG_DIR` before running `adrevo`. When initializing Ray, `adrevo` forwards the resolved path to Ray workers so temporary directories are created and preserved there instead of being deleted on exit. This is independent of `--ray-debug` (which enables Ray's interactive and post-mortem debugger via `RAY_DEBUG` and `RAY_DEBUG_POST_MORTEM`), and can be combined with `--ray-debug` so generated task files remain inspectable after a worker pauses or exits.

```bash
ADREVO_DEBUG_DIR=./adrevo_debug uv run adrevo run examples/circle_packing --config config_simple.py --verbose
```

Choose one coordination policy for the run.

- `independent` gives each worker one proposal trial.
- `peer` starts with independent proposals. Each negotiation round gives every worker the same snapshot of the previous round. A single worker skips negotiation.
- `centralized` uses the job at `strategy_generator_job_yaml_path` to return a JSON array of strategies in worker order.

## What evolves

Put the starter workspace in `environment/app/`. The [example Dockerfile](examples/circle_packing/environment/Dockerfile) copies it to `/app`. Include a nonblank [AGENTS.md](examples/circle_packing/environment/app/AGENTS.md) describing the objective, constraints, evaluation steps and submission requirements. Keep research notes in the same file.

A project may include `instruction.md` for standalone Harbor runs. Adrevo excludes it from snapshots. During search each builder writes its own complete `instruction.md` for its role. All roles use the workspace guide for project details. Optimizers and distillers can revise the guide and are instructed to preserve the project definition.

Declare the workspace in the benchmark's `task.toml` so each optimization trial collects it at `artifacts/app/`.

```toml
[[artifacts]]
source = "/app"
```

`adrevo run` checks this declaration before starting Ray. A job YAML alone cannot supply it. The [example task](examples/circle_packing/task.toml) excludes generated results, virtual environments and caches. Archives keep regular files and directories only.

Each race starts all optimizers from the same workspace and gives each its assigned strategy. The verifier writes numeric metrics such as `{"valid": 1, "reward": 2.51}` to `/logs/verifier/reward.json`. Adrevo maximizes the finite `reward` only when `valid` equals 1 and Harbor collected a usable workspace. Circle packing maps the evaluator's `correct` flag to `valid` and `combined_score` to `reward`.

The first valid winner establishes the incumbent. Any strictly higher score replaces it and resets the consecutive failure count. Ties count as misses. When promoting a winner, the driver **replaces** `environment/app/` in the active task with the winner's collected workspace, so deleted implementation files stay deleted. The original task still supplies the Dockerfile and trusted tests. The global best tracks the highest verified score across all tiers.

The race deadline starts after coordination and submission. Workers finish packaging before Ray makes their results available. The driver checks each score before fetching its tarball. On the first qualifying result, `first_win` requests immediate interruption, `grace` shortens the deadline to at most the grace interval, and `finish` keeps the original deadline. The driver waits for Harbor teardown and ranks verified submissions that finished during shutdown too.

## Tier transitions

Set `start_tier` to a unique tier name. Each tier defines its own workers, race budget and transitions. The order of tiers in the config has no effect. A transition always names its destination, including when it stays in the same tier.

```python
Tier(
    name="explore",
    assignments=(Assignment(cheap, 3),),
    on_progress=Transition("explore"),
    on_stagnation=(
        Transition("explore", distill="race"),
        Transition("develop", distill="race"),
    ),
)
```

Here the first miss distills the latest race and stays in `explore`. A second consecutive miss distills that race and moves to `develop`. Ties, lower scores and races without a valid submission all count as misses.

- **Progress** means a strictly better incumbent or the first valid result after a fresh start. The driver promotes the winner unchanged, resets the stagnation count and takes `on_progress`. A tier can return to cheaper workers when progress resumes.
- **Stagnation** advances one step in `on_stagnation` per miss. The final action repeats until progress or a tier change resets the count. To wait one race before intervening, put a transition to the same tier with no other actions first.
- **Distillation** follows selection. Set `distill="race"` for the latest race or `distill="history"` for all completed races across tiers and restarts. The default `"none"` skips distillation. It can run on either progress or stagnation.
- **Restart** restores the starter implementation and clears its score. It carries the current project guide into the starter workspace. For example, `Transition("explore", distill="history", restart=True)` consolidates knowledge before restarting in `explore`.

The driver records the failure count and selected transition in `search.json`. The final race still executes any configured transition, including a paid distillation. `max_races` caps optimization races only.

## Snapshots and archived trials

Each Harbor invocation produces one **.tar.gz** containing the exact task inputs, a replay job, metadata and Harbor's original output. A one-worker run with one race looks like this.

```text
circle_packing/
  initial.tar.gz
  best.tar.gz
  search.json
  trials.jsonl
  trials/
    000001-propose.tar.gz
    000002-optimize.tar.gz
```

**Snapshots** supply inputs for future workers. Both `initial.tar.gz` and `best.tar.gz` contain only `task.toml`, `environment/`, `tests/` and optional `solution/`. The first freezes the starter. The second appears after the first valid submission and puts the best workspace in `environment/app/`.

**Archived trials** preserve individual Harbor runs. To replay a run, extract its tarball under `trials/`. For an optimization, the worker takes a snapshot, adds its own `instruction.md` and `job.yaml`, runs Harbor and archives the whole directory with `adrevo_metadata.json`. Promotion copies only the collected `/app` back into the next snapshot.

`search.json` reports the best trial ID and score (`best` and `best_score`), race outcomes and the `distillation_id` of each race that triggered distillation. `trials.jsonl` indexes the metadata already inside each trial. Negotiations, portfolios and distillations use the same numbering and archive format.

Use the Adrevo trial ID (`metadata["id"]`, such as `000002-optimize`) to look up a trial in the archive. Harbor's own UUID is stored separately in `metadata["harbor_trial_id"]` when available. `harbor_trial_dir` locates the output inside the tarball. `worker_id` and `round_number` are zero-based. Only negotiation trials have a non-null round number. See [TrialMetadata and RaceSummary](src/adrevo/records.py) for the fields and when they appear.

From the run directory, inspect an optimization without starting Harbor.

```bash
mkdir review
tar -xzf trials/000002-optimize.tar.gz -C review
cd review
cat adrevo_metadata.json
ls environment/app/
ls jobs/*/*/artifacts/app/
```

The extracted directory is a Harbor task. `instruction.md` includes the assigned strategy. Compare `environment/app/` (before) with `jobs/*/*/artifacts/app/` (after). The metadata identifies the parent, strategy trial, worker and rewards. Interrupted jobs may have partial output. For downstream training, keep archived results and metadata out of agent inputs.

From that directory, `harbor run -c job.yaml` replays the task under a fresh job name, preserving the original output under `jobs/`. Replay still requires the configured provider access and external resources and may incur charges. Keep archives private because settings, logs and trajectories can contain sensitive data.

## Automatic distillation

Optimization agents maintain `/app/AGENTS.md` while experimenting. They record discoveries, constraints, negative results and ideas for further work. If a winning worker omits or empties the guide, promotion retains the previous guide in the new snapshot. This fallback leaves the score and archived submission unchanged.

Set `distiller_job_yaml_path` and `distillation_seconds` in `AdrevoConfig`. Both scopes use the same [distiller](src/adrevo/distillation.py). It receives the incumbent workspace and a temporary copy of each selected optimizer's knowledge.

```text
/app/input/
├── app/                         current incumbent
└── history/
    ├── 000042-optimize/AGENTS.md
    └── 000043-optimize/AGENTS.md
```

Only these history copies receive an outcome summary from Adrevo. It includes the assigned strategy, starting score, trial status and any verified result. If the worker supplied no notebook, the summary stands alone. Interrupted trials without a verified result provide no verdict on the strategy. The driver always ranks implementations using verifier metadata.

The distiller reconciles findings, removes obsolete advice and writes concise guidance for continuing or restarting. Harbor collects `/app/output/`. Only designated knowledge files (currently a required nonblank `AGENTS.md`) replace their counterparts in the incumbent. Its implementation and score stay in place. The archived trials and `best.tar.gz` remain unchanged.

## Read the implementation

Start with [search](src/adrevo/search.py) for tier transitions. [race](src/adrevo/race.py) asks the [coordinator](src/adrevo/coordination.py) for strategies, submits optimizers to Ray and decides when to stop. Each `Strategy` pairs its text with the planning trial ID. The driver allocates an Adrevo trial ID before each submission. `race()` returns a summary. `search()` chooses the transition and records that summary before distillation. `Archive.promote()` adopts the winning trial by ID and publishes it if it sets a global best.

Follow [run_optimization](src/adrevo/optimization.py) or [run_proposal](src/adrevo/proposal.py) for one trial. Each worker builds the Harbor task directly in its temporary directory. The worker runs `harbor run -c job.yaml` from the task root. [harbor.package_trial()](src/adrevo/harbor.py) adds the Adrevo record and [tarball.pack()](src/adrevo/tarball.py) archives the directory without rewriting the YAML.

| Path in the worker directory and archive | Contents |
| --- | --- |
| `instruction.md`, `task.toml`, `environment/`, `tests/`, optional `solution/` | Harbor task inputs |
| `job.yaml` | Original optimization YAML or generated auxiliary YAML |
| `adrevo_metadata.json` | Adrevo trial ID, provenance and verifier results |
| `jobs/` | Original Harbor output under `jobs/` |

Each Ray worker returns two references, one for the trial tarball and one for its metadata. Planning and distillation run to completion with `harbor.execute()`. Only optimizers use `harbor.execute_race_trial()`. The driver watches their metadata for a winning score or deadline, then signals cancellation. Running optimizers send Harbor SIGINT and wait for teardown. Verified results that arrive during shutdown still compete. After collection, `select_winner()` chooses the highest valid score, breaking ties by submission order.

All five tasks use `archive.save_trials(parallel.collect_trials(trials))`. The [parallel module](src/adrevo/parallel.py) coordinates cancellation and retrieves Ray results in submission order. The archive writes each tarball unchanged, registers its metadata in `trial_history` and appends the batch to `trials.jsonl`. Race tarballs remain in Ray until monitoring ends, so budget object storage for a full race. A driver crash during monitoring can lose results that have yet to reach disk.

The [Archive](src/adrevo/archive.py) lives on the driver. It holds the initial and active task snapshots in memory and publishes the global best directly to `best.tar.gz`. History contains metadata keyed by trial ID. The driver [builds the active snapshot](src/adrevo/snapshot.py) once per change. Planners and optimizers receive the same snapshot, including the current `AGENTS.md`. Only the distiller receives a history tarball. It contains optimizer knowledge and annotations. The complete implementations, logs, trajectories and raw metadata remain available in the trial archives.

With Ray initialized, call the Python entry point using your project configuration.

```python
from pathlib import Path

from adrevo.cli import resolve_paths, validate_search
from adrevo.search import search

config = resolve_paths(config, Path.cwd())  # Use the project root for relative paths.
validate_search(config)
archive = search(config)
if archive.best_id is not None:
    print(archive.best_score, archive.trial_path(archive.best_id))
```

When `archive.best_id` is set, read `(archive.root / "best.tar.gz").read_bytes()` for the best input snapshot. Use `archive.best_score` for its score and `archive.load_trial(archive.best_id)` for the archived trial that produced it.

## Related Work

[AlphaEvolve](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve), [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve), [LLM4AD](https://github.com/Optima-CityU/llm4ad), [LLaMEA](https://github.com/XAI-liacs/LLaMEA), [skydiscover / AdaEvolve](https://github.com/skydiscover-ai/skydiscover), [GigaEvo](https://github.com/AIRI-Institute/gigaevo-platform/tree/main), [station](https://github.com/dualverse-ai/station), [autoresearch](https://github.com/karpathy/autoresearch), [GEPA](https://github.com/gepa-ai/gepa), [CodeEvolve](https://github.com/inter-co/science-codeevolve), [ThetaEvolve](https://github.com/ypwang61/ThetaEvolve), [TTT-Discover](https://github.com/test-time-training/discover), [Guidance-TTT](https://github.com/Human-Agent-Society/reef/tree/guidance-ttt-support), [ScientistTwo](https://scientist-two.github.io), [autoresearch](https://github.com/karpathy/autoresearch), [RD-Agent](https://github.com/microsoft/RD-Agent), [Agent Laboratory](https://github.com/SamuelSchmidgall/AgentLaboratory), [AI-Scientist](https://github.com/SakanaAI/AI-Scientist), [AI-Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2), [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw), [ClawPhD](https://github.com/ZhihaoAIRobotic/ClawPhD), [Dr. Claw](https://github.com/OpenLAIR/dr-claw), [FARS](https://analemma.ai/fars), [EvoScientist](https://github.com/EvoScientist/EvoScientist), [ScienceClaw](https://github.com/beita6969/ScienceClaw), [claude-scholar](https://github.com/Galaxy-Dawn/claude-scholar), [Research-Claw](https://github.com/wentorai/Research-Claw), [DeepScientist](https://github.com/ResearAI/DeepScientist), [CycleResearcher](https://github.com/zhu-minjun/Researcher), [AutoSOTA](https://github.com/tsinghua-fib-lab/AutoSOTA), [Google /teamwork](https://research.google/blog/advancing-science-engineering-with-antigravitys-teamwork-feature/), [AutoReproduce](https://github.com/AI9Stars/AutoReproduce), [RECLAIM](https://github.com/mithils3/reclaim), [ICML 2026 Repro Challenge](https://huggingface.co/ICML-2026-agent-repro/challenge), [SIA](https://github.com/hexo-ai/sia), [AI-Scientist-v3/Agenetic Scientist](https://github.com/SakanaAI/AI-Scientist-v3), [CORAL](https://github.com/Human-Agent-Society/CORAL), [auto-optimize PRs](https://github.com/search?q=is%3Apr+author%3Ajmschrei+in%3Atitle+%22auto-optimize%22&type=pullrequests&query=is%3Apr+author%3Ajmschrei+in%3Atitle+%22auto-optimize%22), [auto-optimize](https://github.com/jmschrei/auto-optimize), [CodeEvolve](https://github.com/inter-co/science-codeevolve), [EAT](https://github.com/caoshiyi/EAT), [SwamEvolve](https://github.com/Qile-J/SwarmEvolve), [AgentDiscover](https://github.com/mhdfb/AgentDiscover), [AutoEvolver](https://github.com/tengxiaoliu/autoevolver), [Inventa](https://jprithwish.github.io/inventa), [CompoundingKernel](https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer), [GPU-MODE: LinKern Winners](https://www.gpumode.com/news/linear-algebra-kernels-age-of-research-winners), [DeltaEvolve](https://github.com/kongwanbianjinyu/DeltaEvolve), [DeepEvolve](https://github.com/liugangcode/deepevolve), [AlphaResearch](https://github.com/answers111/alpha-research), [SwarmResearch](https://github.com/SwarmResearch/SwarmResearch), [vibesys](https://github.com/uw-syfi/vibesys), [nanoevolve](https://github.com/nanocodexyz/nanoevolve)
