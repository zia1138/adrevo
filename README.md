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

## Verify task layouts

```bash
uv run adrevo verify examples/circle_packing --config config_simple.py
```

This builds all five tasks locally and runs each with Harbor's `nop` agent, without starting Ray, creating a search archive or calling a model. A temporary verifier checks that the agent can read the starter files and task inputs and write to the expected directory. Each check earns 1 on success and 0 on a failed filesystem check. The command exits nonzero if any check fails. Set `ADREVO_DEBUG_DIR` to keep the generated tasks and logs.

Verification requires Docker. When the verifier and agent run as different users, the image needs `runuser`. The checks do not run the benchmark evaluator or validate model credentials.

## Harbor tasks

Each linked module contains the task builder, prompt, Ray worker and output reader. Optimization uses the benchmark's own Dockerfile and execution users. For planning and distillation, [harbor.py](src/adrevo/harbor.py) writes the same Dockerfile into each task. It runs the agent as `agent` and the verifier as `root`.

The auxiliary Dockerfile installs Python and Pi and creates a writable `/app/output/` before copying `environment/input/` to `/app/input/`. Docker can reuse the installation layers on the same builder when inputs change. No manual build or image tag is required. Planners receive `objective.md` and the incumbent `app/` workspace. They use its optional `AGENTS.md` to learn from prior experiments and avoid repeating unsuccessful strategies.

| Task | Inputs | Required output |
| --- | --- | --- |
| [Proposal](src/adrevo/proposal.py) | Planning inputs | One nonblank `/app/output/strategy.md` |
| [Negotiation](src/adrevo/negotiation.py) | Planning inputs, worker ID and `proposals.json` keyed by worker ID | Revised `/app/output/strategy.md` |
| [Portfolio](src/adrevo/portfolio.py) | Planning inputs and ordered `workers.json` | `/app/output/strategies.json` containing one nonblank string per slot in order |
| [Optimization](src/adrevo/optimization.py) | Original benchmark, current workspace, strategy and optional starting score | Nonempty `/app`, passing validity metric and finite score |
| [Distillation](src/adrevo/distillation.py) | `objective.md`, incumbent `app/` and annotated optimizer notebooks from the selected races | Nonblank `/app/output/AGENTS.md` |

For planning and distillation, Harbor checks that the answer file exists and has content. The driver validates the archived answer before using it. Optimization uses the benchmark’s own verifier.

## Configure a search

Define `get_adrevo_config()` in the project’s `config.py`. Create and return an [AdrevoConfig](src/adrevo/config.py). You can set fields in the constructor or update them before returning the object. See the [circle packing config](examples/circle_packing/config.py) for a complete example. Each `Assignment(job_yaml, copies)` allocates that many worker slots. Use one agent per Harbor v2 YAML and absolute paths for external resources referenced inside the YAML. Every job runs one sample with zero retries in a private task and output directory.

Optimization keeps the project's job settings. For planning and distillation, Adrevo builds a fresh Docker job using the selected harness, model, endpoint, credential references, agent environment variables and harness options. Adrevo sets `skip_install: true` for Pi and lets Harbor install other harnesses. The generated `task.toml` sets the timeouts, and Harbor collects only `/app/output`.

CLI paths in the Python config resolve from the project directory. Use `--config` to select a different Python file, `--results-dir` to write under a new base directory grouped by project name, and `--ray-address` to connect to a cluster. `--max-races` applies across the entire search. Each race can involve many paid trials.

To keep worker and Harbor temporary directories on disk for debugging, set `ADREVO_DEBUG_DIR` before running `adrevo`. When initializing Ray, `adrevo` forwards the resolved path to Ray workers so temporary directories are created and preserved there instead of being deleted on exit. This is independent of `--ray-debug` (which enables Ray's interactive and post-mortem debugger via `RAY_DEBUG` and `RAY_DEBUG_POST_MORTEM`), and can be combined with `--ray-debug` so generated task files remain inspectable after a worker pauses or exits.

```bash
ADREVO_DEBUG_DIR=./adrevo_debug uv run adrevo run examples/circle_packing --config config_simple.py --verbose
```

Choose one coordination policy for the run.

- `independent` gives each worker one proposal trial.
- `peer` starts with independent proposals. Each negotiation round gives every worker the same snapshot of the previous round. A single worker skips negotiation.
- `centralized` uses one `strategy_generator_yaml` trial to return a JSON array of strategies in worker order.

## What evolves

Put the starter workspace in `environment/app/`. The [example Dockerfile](examples/circle_packing/environment/Dockerfile) copies it to `/app`. An agent can add, change or delete files there, including an optional `AGENTS.md`.

Declare the workspace in the benchmark's `task.toml` so every optimizer and nop snapshot collects it at `artifacts/app/`.

```toml
[[artifacts]]
source = "/app"
```

`adrevo run` checks this declaration before starting Ray. A job YAML alone cannot supply it. The [example task](examples/circle_packing/task.toml) excludes generated results, virtual environments and caches. Archives keep regular files and directories only.

Each race starts all optimizers from the same workspace and gives each its assigned strategy. The verifier writes numeric metrics such as `{"valid": 1, "reward": 2.51}` to `/logs/verifier/reward.json`. Adrevo maximizes the finite `reward` only when `valid` equals 1 and Harbor collected a usable workspace. Circle packing maps the evaluator's `correct` flag to `valid` and `combined_score` to `reward`.

The first valid winner establishes the incumbent. Any strictly higher score replaces it and resets the consecutive failure count. Ties count as misses. When promoting a winner, the driver **replaces** `environment/app/` in a copy of the starter task with the winner's collected workspace, so deleted files stay deleted. The original task still supplies the Dockerfile, objective and trusted tests. The global best tracks the highest verified score across all tiers.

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
- **Restart** restores the starter implementation and clears its score. It retains the current knowledge, including any deletion of the original notebook. For example, `Transition("explore", distill="history", restart=True)` consolidates knowledge before restarting in `explore`.

The driver records the failure count and selected transition in `search.json`. The final race still executes any configured transition, including a paid distillation. `max_races` caps optimization races only.

## Inspect one trial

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

`initial.tar.gz` and `best.tar.gz` are runnable task snapshots with a `nop` job. The latter appears after the first valid submission. `search.json` reports the best trial, race outcomes and the `distillation_id` of each race that triggered distillation. `trials.jsonl` indexes the metadata already inside each trial. Negotiations, portfolios and distillations use the same numbering and archive format.

Use the Adrevo trial ID (`metadata["id"]`, such as `000002-optimize`) to look up a trial in the archive. Harbor's own UUID is stored separately in `metadata["harbor_trial_id"]` when available. `harbor_trial_dir` locates the output inside the tarball. `worker_id` and `round_number` are zero-based. Only negotiation trials have a non-null round number. See [TrialMetadata and RaceSummary](src/adrevo/records.py) for the fields and when they appear.

From the run directory, inspect an optimization without starting Harbor.

```bash
mkdir review
tar -xzf trials/000002-optimize.tar.gz -C review
cd review
cat metadata.json
ls environment/app/
ls jobs/trial/*/artifacts/app/
```

The extracted directory is a Harbor task. `instruction.md` includes the assigned strategy. Compare `environment/app/` (before) with `jobs/trial/*/artifacts/app/` (after). The metadata identifies the parent, strategy trial, worker and rewards. Interrupted jobs may have partial output. For downstream training, keep archived results and metadata out of agent inputs.

From that directory, `harbor run -c job.yaml` replays the task under a fresh job name, preserving `jobs/trial/`. Replay still requires the configured provider access and external resources and may incur charges. Keep archives private because settings, logs and trajectories can contain sensitive data.

## Automatic distillation

Optimization agents maintain `/app/AGENTS.md` while experimenting. They record discoveries, constraints, negative results and ideas for further work. A missing notebook has no effect on scoring. Promotion carries the winner's workspace forward exactly as collected.

Set `distiller_yaml` and `distillation_seconds` in `AdrevoConfig`. Both scopes use the same [distiller](src/adrevo/distillation.py). It receives the objective, the current implementation and a temporary copy of each selected optimizer's knowledge.

```text
/app/input/
├── objective.md
├── app/                         current incumbent
└── history/
    ├── 000042-optimize/AGENTS.md
    └── 000043-optimize/AGENTS.md
```

Only these history copies receive an outcome summary from Adrevo. It includes the assigned strategy, starting score, trial status and any verified result. If the worker supplied no notebook, the summary stands alone. Interrupted trials without a verified result provide no verdict on the strategy. The driver always ranks implementations using verifier metadata.

The distiller reconciles findings, removes obsolete advice and writes concise guidance for continuing or restarting. Harbor collects `/app/output/`. Only designated knowledge files (currently a required nonblank `AGENTS.md`) replace their counterparts in the incumbent. Its implementation and score stay in place. The archived trials and `best.tar.gz` remain unchanged.

## Read the implementation

Start with [search](src/adrevo/search.py) for tier transitions. [race](src/adrevo/race.py) asks the [coordinator](src/adrevo/coordination.py) for strategies, submits optimizers to Ray and decides when to stop. The driver reads the YAML templates and allocates an Adrevo trial ID before each submission. `race()` returns a summary. `search()` chooses the transition and records that summary before distillation. `Archive.promote()` adopts the winning trial by ID and publishes it if it sets a global best.

Follow [run_optimization](src/adrevo/optimization.py) or [run_proposal](src/adrevo/proposal.py) for one trial. Each worker builds the Harbor task directly in its temporary directory. [Packaging](src/adrevo/tarball.py) preserves that layout in a single `.tar.gz` and rewrites the job paths for replay.

| Path in the worker directory and archive | Contents |
| --- | --- |
| `instruction.md`, `task.toml`, `environment/`, `tests/`, optional `solution/` | Harbor task inputs |
| `job.yaml` | `job.yaml` with relative paths for replay |
| `metadata.json` | `metadata.json` with provenance and rewards |
| `jobs/` | Original Harbor output under `jobs/` |

Each Ray worker returns two references, one for the trial tarball and one for its metadata. Planning and distillation run to completion with `harbor.execute()`. Only optimizers use `harbor.execute_race_trial()`. The driver watches their metadata for a winning score or deadline, then signals cancellation. Running optimizers send Harbor SIGINT and wait for teardown. Verified results that arrive during shutdown still compete.

All five tasks use `archive.save_trials(harbor.collect_trials(trials))`. Harbor retrieves the results in submission order. The archive writes each tarball unchanged, registers its metadata in `trial_history` and appends the batch to `trials.jsonl`. Race tarballs remain in Ray until monitoring ends, so budget object storage for a full race. A driver crash during monitoring can lose results that have yet to reach disk.

The [Archive](src/adrevo/archive.py) lives on the driver. It holds the initial task, active task and global best as standalone `.tar.gz` snapshots. History contains metadata keyed by trial ID. The driver [builds the active snapshot](src/adrevo/tarball.py) once per change. Planners and optimizers receive the same snapshot, including any `AGENTS.md` in the workspace. Only the distiller receives a history tarball. It contains optimizer knowledge and annotations. The complete implementations, logs, trajectories and raw metadata remain available in the trial archives.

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

`archive.best` contains the same runnable task snapshot as `best.tar.gz`. Its `metadata.json` records the winning Adrevo ID in `source_trial_id` alongside the score. Use `archive.load_trial(archive.best_id)` to retrieve the full winning trial with logs and artifacts.

## Benchmarks

Results use benchmark suites adapted from [skydiscover](https://github.com/skydiscover-ai/skydiscover). The OpenEvolve, GEPA, ShinkaEvolve, and AdaEvolve comparison rows are reported from the [AdaEvolve paper](https://arxiv.org/abs/2602.20133) with a GPT-5 backbone.
These historical Adrevo results used the earlier `config_cerebras.py` configurations and predate tiered Harbor search.

### Mathematical optimization

| Strategy | Circle Packing ↑ | Circle Packing (Rect) ↑ | Heilbronn (Convex) ↑ | Heilbronn (Triangles) ↑ | MinMax Distance ↑ | Signal Processing ↑ |
|----------|-----------------:|------------------------:|---------------------:|------------------------:|------------------:|--------------------:|
| Human / SOTA | 2.634 | 2.364 | 0.0306 | 0.0360 | 0.2399 | – |
| AlphaEvolve | 2.635 | **2.3658** | 0.0309 | **0.0365** | 0.2398 | – |
| OpenEvolve | 2.541 | 2.276 | 0.027 | 0.028 | 0.2243 | 0.622 |
| GEPA | 2.628 | 2.354 | 0.027 | 0.032 | 0.2392 | 0.705 |
| ShinkaEvolve | 2.541 | 2.358 | 0.026 | 0.034 | 0.2398 | 0.533 |
| AdaEvolve | 2.63598308 | 2.361 | 0.029 | 0.036 | **0.2404** | 0.718 |
| **adrevo** | **2.63598308499572** | 2.3621 | **0.03092** | **0.0365** | 0.2401 | **0.956** |
| Cost (adrevo) | $1.27 | $1.81 | $3.16 | $4.61 | $1.62 | $2.61 |

adrevo beats SOTA on 3/5 mathematical-optimization benchmarks.

### ADRS

| Strategy | Cloudcast ↓ | EPLB ↑ | Prism ↑ | LLM-SQL ↑ | TXN ↑ |
|----------|------------:|-------:|--------:|----------:|------:|
| Human / SOTA | 626.2 | 0.1265 | 21.89 | 0.692 | 2,725 |
| OpenEvolve | 729.8 | 0.1272 | 26.23 | 0.716 | 4,329 |
| GEPA | 645.7 | 0.1445 | 26.23 | 0.713 | 3,984 |
| Shinka | 812.7 | 0.1272 | 26.26 | 0.713 | 4,329 |
| AdaEvolve | 640.5 | 0.1453 | **26.37** | 0.775 | **4,348** |
| **adrevo** | **618.07** | **0.1516** | 25.26 | **0.9893** | 4,273.50 |
| Cost (adrevo) | $3.20 | $1.99 | $0.22 | $1.11 | $1.46 |

adrevo beats SOTA on 3/5 ADRS benchmarks.

## Related Work

[AlphaEvolve](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve), [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve), [LLM4AD](https://github.com/Optima-CityU/llm4ad), [LLaMEA](https://github.com/XAI-liacs/LLaMEA), [skydiscover / AdaEvolve](https://github.com/skydiscover-ai/skydiscover), [GigaEvo](https://github.com/AIRI-Institute/gigaevo-platform/tree/main), [station](https://github.com/dualverse-ai/station), [autoresearch](https://github.com/karpathy/autoresearch), [GEPA](https://github.com/gepa-ai/gepa), [CodeEvolve](https://github.com/inter-co/science-codeevolve), [ThetaEvolve](https://github.com/ypwang61/ThetaEvolve), [TTT-Discover](https://github.com/test-time-training/discover), [Guidance-TTT](https://github.com/Human-Agent-Society/reef/tree/guidance-ttt-support), [ScientistTwo](https://scientist-two.github.io), [autoresearch](https://github.com/karpathy/autoresearch), [RD-Agent](https://github.com/microsoft/RD-Agent), [Agent Laboratory](https://github.com/SamuelSchmidgall/AgentLaboratory), [AI-Scientist](https://github.com/SakanaAI/AI-Scientist), [AI-Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2), [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw), [ClawPhD](https://github.com/ZhihaoAIRobotic/ClawPhD), [Dr. Claw](https://github.com/OpenLAIR/dr-claw), [FARS](https://analemma.ai/fars), [EvoScientist](https://github.com/EvoScientist/EvoScientist), [ScienceClaw](https://github.com/beita6969/ScienceClaw), [claude-scholar](https://github.com/Galaxy-Dawn/claude-scholar), [Research-Claw](https://github.com/wentorai/Research-Claw), [DeepScientist](https://github.com/ResearAI/DeepScientist), [CycleResearcher](https://github.com/zhu-minjun/Researcher), [AutoSOTA](https://github.com/tsinghua-fib-lab/AutoSOTA), [Google /teamwork](https://research.google/blog/advancing-science-engineering-with-antigravitys-teamwork-feature/), [AutoReproduce](https://github.com/AI9Stars/AutoReproduce), [RECLAIM](https://github.com/mithils3/reclaim), [ICML 2026 Repro Challenge](https://huggingface.co/ICML-2026-agent-repro/challenge), [SIA](https://github.com/hexo-ai/sia), [AI-Scientist-v3/Agenetic Scientist](https://github.com/SakanaAI/AI-Scientist-v3), [CORAL](https://github.com/Human-Agent-Society/CORAL), [auto-optimize PRs](https://github.com/search?q=is%3Apr+author%3Ajmschrei+in%3Atitle+%22auto-optimize%22&type=pullrequests&query=is%3Apr+author%3Ajmschrei+in%3Atitle+%22auto-optimize%22), [auto-optimize](https://github.com/jmschrei/auto-optimize), [CodeEvolve](https://github.com/inter-co/science-codeevolve), [EAT](https://github.com/caoshiyi/EAT), [SwamEvolve](https://github.com/Qile-J/SwarmEvolve), [AgentDiscover](https://github.com/mhdfb/AgentDiscover), [AutoEvolver](https://github.com/tengxiaoliu/autoevolver), [Inventa](https://jprithwish.github.io/inventa), [CompoundingKernel](https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer), [GPU-MODE: LinKern Winners](https://www.gpumode.com/news/linear-algebra-kernels-age-of-research-winners), [DeltaEvolve](https://github.com/kongwanbianjinyu/DeltaEvolve), [DeepEvolve](https://github.com/liugangcode/deepevolve), [AlphaResearch](https://github.com/answers111/alpha-research), [SwarmResearch](https://github.com/SwarmResearch/SwarmResearch), [vibesys](https://github.com/uw-syfi/vibesys), [nanoevolve](https://github.com/nanocodexyz/nanoevolve)
