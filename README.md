# adrevo <a href="https://zia1138.github.io/adrevo"><img src="docs/adrevo.png" align="right" alt="adrevo" /></a>

Adrevo searches for better implementations of a Harbor task. Ray runs jobs in parallel. A Python driver chooses which workers run next, when to distill knowledge and when to restart. Harbor handles every agent call, including planning and distillation.

> Experimental software for research and algorithm development.

## Run circle packing

Install Python 3.13+, uv and Docker. Each Ray worker needs the same Adrevo environment, the Harbor CLI on its PATH, Docker access and credentials for its assigned agents. Only the driver needs the project and archive directories. Ray transports task inputs and results. Any external resources referenced by a job or benchmark still need to be accessible on the workers.

The [simple configuration](examples/circle_packing/config_simple.py) plans for one optimizer per race using the same Pi job. It requires `CEREBRAS_API_KEY` and skips distillation. Provider usage can incur charges. The example below limits the search to two races.

```bash
uv sync
uv run adrevo run examples/circle_packing --config config_simple.py --max-races 2 --verbose
```

The full [example configuration](examples/circle_packing/config.py) uses `job-pi-long.yaml` for planning and distillation and includes Codex and Claude Code in the `frontier` tier. Review the model names, worker counts and provider access before running the full search.

```bash
uv run adrevo run examples/circle_packing --config config.py --verbose
```

Loguru reports search progress at INFO by default. Follow a job ID from submission through Harbor execution and archival. During shutdown, the logs show cancellation, Harbor teardown, result collection and Ray disconnection. Use `--verbose` to also print the selected job files and tier budgets at startup.

## One Harbor task, three roles

Each job starts from the same kind of snapshot. The project supplies one Dockerfile, one `task.toml`, one benchmark verifier and an application under `environment/app/`. The worker writes the selected job YAML unchanged and generates a role-specific `instruction.md`. Harbor always collects `/app`.

| Role | Fixed instructions | What Adrevo uses from the collected application |
| --- | --- | --- |
| [Planner](src/adrevo/planner.py) | [PLANNER.md](examples/circle_packing/environment/app/PLANNER.md) | One nonblank `output/<worker_id>.md` per optimizer, starting at `0.md` |
| [Optimizer](src/adrevo/optimizer.py) | [OBJECTIVE.md](examples/circle_packing/environment/app/OBJECTIVE.md) | Winning implementation and updated research notes |
| [Distiller](src/adrevo/distiller.py) | [DISTILLER.md](examples/circle_packing/environment/app/DISTILLER.md) | A nonblank `output/KNOWLEDGE.md` |

The planner prepares one portfolio per race. Its prompt includes the starting score if known and each optimizer's slot, job filename, harness and model. It sees the previous race's annotated findings under `/app/history/`, empty on the first race. Only the assigned strategy goes into each optimizer's prompt. The distiller receives the history selected by the tier transition.

The first planner attempt and each distiller start with an empty `/app/output/`. Only their private copies of `tests/test.sh` are replaced by the [output verifier](src/adrevo/output_verifier.sh). A reward of 1 means it found a nonempty file. Adrevo checks the required filenames and contents after archiving the job. Only the benchmark verifier scores implementations.

Set `AdrevoConfig.planner_attempts` to limit planner jobs per race (default 3, including the initial attempt). If any or all strategies are missing or blank, the next job starts with accepted files in `environment/app/output/`. Its `instruction.md` lists the files to preserve and the files to write. The first nonblank strategy for each slot wins even if a later attempt changes or deletes its copy. If the limit is reached with an incomplete portfolio, the search stops before launching optimizers. Missing or unexpected rewards and missing artifacts count as attempts with no new strategies. Invalid UTF-8 leaves the affected slot open for retry. Ray worker exceptions and Ctrl-C still propagate.

Each attempt gets its own archive and a one-based `planner_attempt`. On retries, `retry_of` points to the previous planner job. The race and optimizers reference the job that completed the portfolio. Its inputs contain the earlier accepted strategies and its Harbor output contains the newly supplied ones.

Set `AdrevoConfig.distiller_attempts` to limit jobs per distillation (default 3, including the initial attempt). Missing or unexpected rewards, missing artifacts, and missing, blank or invalid UTF-8 knowledge files trigger a retry. Each retry receives the original incumbent, the same history, an empty output directory and the validation failure in `instruction.md`. Each archived job records `distiller_attempt` and retries link to the previous job through `retry_of`. If all attempts fail, the search stops with the previous knowledge intact.

Set `AdrevoConfig.optimizer_attempts` to limit Harbor attempts per optimizer slot (default 2, including the first attempt). Adrevo retries recorded worker errors, missing or malformed Harbor results, and unverified trials with recorded errors that Harbor classifies as retryable. A verified rejection, a disappointing score or a cancellation ends that attempt without a retry. Ray exceptions that prevent the worker from returning a job still propagate.

Each slot runs in one Ray task with one Adrevo job ID. Retries use fresh directories, the original starting code, job YAML and strategy, and the same race stop signal. Only the final attempt is archived. Its `optimizer_attempt` records the number of attempts. The archived cost and runtime cover only that final attempt. An exhausted slot contributes no score. Other slots continue, and the normal race policy applies even if no slot scores.

## Configure a search

Define `get_adrevo_config()` in the project’s `config.py`. Create and return an [AdrevoConfig](src/adrevo/config.py). You can set fields in the constructor or update them before returning the object. See the [circle packing config](examples/circle_packing/config.py) for a complete example. Each `Assignment(job_yaml_path, copies)` allocates that many worker slots. Use one agent per Harbor v2 YAML and absolute paths for external resources referenced inside the YAML. Each Harbor job runs one sample with zero Harbor retries in a private task and output directory.

`tier.job_yaml_paths()` returns one path per worker slot in assignment order. The driver reads the selected file and sends its bytes as `job_yaml` to each Ray worker. The job record stores the original filename as `job_yaml_name`. Only [harbor.py](src/adrevo/harbor.py) interprets the YAML and writes the job-specific `job.yaml`.

Set `task` to the shared Harbor directory, and `planner_job_yaml_path` and `distiller_job_yaml_path` to your chosen jobs. The two paths may be identical or reuse an optimizer job. Role-specific models and timeout overrides belong in those files. The shared task supplies the default timeout.

For every job set `tasks: [{path: ./}]` and omit datasets and `job_name`. Keep Harbor's defaults for `jobs_dir` (`jobs`), `n_samples` (1) and `retry.max_retries` (0). Adrevo validates these settings before launching workers.

CLI paths in the Python config resolve from the project directory. Use `--config` to select a different Python file, `--results-dir` to write under a new base directory grouped by project name, and `--ray-address` to connect to a cluster. `--max-races` applies across the entire search. Each race can involve many paid jobs.

To keep worker and Harbor temporary directories on disk for debugging, set `ADREVO_DEBUG_DIR` before running `adrevo`. When initializing Ray, `adrevo` forwards the resolved path to Ray workers so temporary directories are created and preserved there instead of being deleted on exit. This is independent of `--ray-debug` (which enables Ray's interactive and post-mortem debugger via `RAY_DEBUG` and `RAY_DEBUG_POST_MORTEM`), and can be combined with `--ray-debug` so generated task files remain inspectable after a worker pauses or exits.

```bash
ADREVO_DEBUG_DIR=./adrevo_debug uv run adrevo run examples/circle_packing --config config_simple.py --max-races 2 --verbose
```

## What evolves

Put the starter application in `environment/app/`. The [example Dockerfile](examples/circle_packing/environment/Dockerfile) copies it to `/app`. All three roles read the fixed objective and any accumulated knowledge.

| File in `environment/app/` | Contents | During search |
| --- | --- | --- |
| [OBJECTIVE.md](examples/circle_packing/environment/app/OBJECTIVE.md) | Goal, constraints, evaluation procedure, stopping criterion and submission requirements | Required, fixed |
| [PLANNER.md](examples/circle_packing/environment/app/PLANNER.md) | How to choose complementary strategies | Required, fixed |
| [DISTILLER.md](examples/circle_packing/environment/app/DISTILLER.md) | How to consolidate evidence | Required, fixed |
| [KNOWLEDGE.md](examples/circle_packing/environment/app/KNOWLEDGE.md) | Findings, hypotheses and unsuccessful approaches | Optional at startup, evolves |

Adrevo restores the three instruction files when promoting a winner. An optimizer can create `KNOWLEDGE.md` if it is missing or empty. For existing projects, move the benchmark requirements from `AGENTS.md` into `OBJECTIVE.md` and any research notes into `KNOWLEDGE.md`.

Agent-specific instructions such as `AGENTS.md` and external skills are optional. Adrevo treats them like ordinary application files when they live under `/app`. To keep external skills fixed across promotions, install them outside `/app` in a location your agent supports.

A project may include `instruction.md` for standalone Harbor runs. Adrevo excludes it from snapshots and generates a request for each job.

The names `/app/history/` and `/app/output/` are reserved. Adrevo removes them from reusable snapshots while keeping raw job archives intact. Ensure the Dockerfile copies the whole application, the agent can write to `output/`, and Harbor collects its contents.

Declare the application in the benchmark's `task.toml` so each job collects it at `artifacts/app/`.

```toml
[[artifacts]]
source = "/app"
```

`adrevo run` checks this declaration before starting Ray. A job YAML alone cannot supply it. The [example task](examples/circle_packing/task.toml) excludes generated results, virtual environments and caches. Archives keep regular files and directories only.

Each race starts all optimizers from the same application and gives each its assigned strategy. The verifier writes numeric metrics such as `{"valid": 1, "reward": 2.51}` to `/logs/verifier/reward.json`. Adrevo maximizes the finite `reward` only when `valid` equals 1 and Harbor collected a usable application. Circle packing maps the evaluator's `correct` flag to `valid` and `combined_score` to `reward`.

The first valid winner establishes the incumbent. Any strictly higher score replaces it and resets the consecutive failure count. Ties count as misses. When promoting a winner, the driver **replaces** `environment/app/` in the active task with the winner's collected application, so deleted implementation files stay deleted. The original task still supplies the Dockerfile and trusted tests. The global best tracks the highest verified score across all tiers.

The race deadline starts after planning and submission. Workers finish packaging before Ray makes their results available. The driver checks each score before fetching its tarball. On the first qualifying result, `first_win` requests immediate interruption, `grace` shortens the deadline to at most the grace interval, and `finish` keeps the original deadline. The driver waits for Harbor teardown and ranks verified submissions that finished during shutdown too.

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

- **Progress** means a strictly better incumbent or the first valid result after a fresh start. The driver promotes the winning implementation, resets the stagnation count and takes `on_progress`. A tier can return to cheaper workers when progress resumes.
- **Stagnation** advances one step in `on_stagnation` per miss. The final action repeats until progress or a tier change resets the count. To wait one race before intervening, put a transition to the same tier with no other actions first.
- **Distillation** follows selection. Set `distill="race"` for the latest race or `distill="history"` for all completed races across tiers and restarts. The default `"none"` skips distillation. It can run on either progress or stagnation.
- **Restart** restores the starter implementation and clears its score. It carries the current knowledge into the starter application. For example, `Transition("explore", distill="history", restart=True)` consolidates knowledge before restarting in `explore`.

The driver records the failure count and selected transition in `search.json`. The final race still executes any configured transition, including a paid distillation. `max_races` caps optimization races only.

## Snapshots and archived jobs

Each Harbor job runs one trial and produces one **.tar.gz** containing the exact task inputs, a replay job, metadata and Harbor's original output. A one-worker run with one race looks like this.

```text
circle_packing/
  initial.tar.gz
  best.tar.gz
  search.json
  jobs/
    000001-planner.tar.gz
    000002-optimizer.tar.gz
```

**Snapshots** supply inputs for future workers. Both `initial.tar.gz` and `best.tar.gz` contain only `task.toml`, `environment/`, `tests/` and optional `solution/`. The first freezes the starter. The second appears after the first valid submission and puts the best application in `environment/app/`.

**Archived jobs** preserve individual Harbor runs. To replay a run, extract its tarball under `jobs/`. For an optimization, the worker takes a snapshot, adds its own `instruction.md` and `job.yaml`, runs Harbor and archives the whole directory with `adrevo_metadata.json`. Promotion copies only the collected `/app` back into the next snapshot.

`search.json` reports the best job ID and score (`best` and `best_score`), race outcomes and the `distillation_id` of each race that triggered distillation. All three roles use the same numbering and archive format.

Use the Adrevo job ID (`metadata["id"]`, such as `000002-optimizer`) to look up a job in the archive. The Harbor trial UUID is stored separately in `metadata["harbor_trial_id"]` when available. `harbor_job_dir` and `harbor_trial_dir` locate the native Harbor directories within this archive. Each optimizer records its zero-based `worker_id` and `planner_id`. Each race links its `planner_id` to the ordered `optimizer_ids`. See [JobMetadata and RaceSummary](src/adrevo/records.py) for the fields and when they appear.

### From task inputs to trial artifacts

Paths in `adrevo_metadata.json` are relative to the archived job. The outer `jobs/` directory holds Adrevo tarballs. The inner `jobs/` is Harbor's own output.

| Metadata field | Path inside a job | Contents |
| --- | --- | --- |
| `task_environment` | `environment/` | Build inputs, including the starting files in `app/` |
| `harbor_job_dir` | `jobs/<job>/` | Harbor job results |
| `harbor_trial_dir` | `jobs/<job>/<trial>/` | Agent logs, verifier output and trial result |
| `trial_artifacts` | `jobs/<job>/<trial>/artifacts/` | Files collected after execution, including `app/` |

Output paths can be null when a job ends early. [files.copy()](src/adrevo/files.py) copies from a directory, an archive path or in-memory tar bytes. For example, the history builder copies only the optimizer's submitted knowledge into each job's history folder.

```python
files.copy(
    source=archive.job_path(job_id),
    source_dir=files.trial_artifacts(record) / "app",
    destination=history / job_id,
    include=KNOWLEDGE_PATHS,
)
```

Omit `include` to copy everything. Each selected name refers to a direct child of `source_dir`. Directories include all descendants. Missing names are skipped, so callers check required outputs.

From the run directory, inspect an optimization without starting Harbor.

```bash
mkdir review
tar -xzf jobs/000002-optimizer.tar.gz -C review
cd review
cat adrevo_metadata.json
ls environment/app/
ls jobs/*/*/artifacts/app/
```

The extracted directory is a Harbor task. `instruction.md` includes the assigned strategy. Compare `environment/app/` (before) with `jobs/*/*/artifacts/app/` (after). The metadata identifies the parent, planner, worker and rewards. Interrupted jobs may have partial output. For downstream training, keep archived results and metadata out of agent inputs.

From that directory, `harbor run -c job.yaml` replays the task under a fresh job name, preserving the original output under `jobs/`. Replay still requires the configured provider access and external resources and may incur charges. Keep archives private because settings, logs and trajectories can contain sensitive data.

## Automatic distillation

Optimization agents maintain `/app/KNOWLEDGE.md` while experimenting. They record discoveries, constraints, negative results and ideas for further work. If a winning worker omits or empties the file, promotion retains any previous knowledge in the new snapshot. This fallback leaves the score and archived submission unchanged.

The [distiller](src/adrevo/distiller.py) receives the current implementation and a temporary copy of each selected optimizer's knowledge.

```text
/app/
├── OBJECTIVE.md
├── KNOWLEDGE.md                  optional
├── PLANNER.md
├── DISTILLER.md
├── main.py
├── output/
└── history/
    ├── 000042-optimizer/KNOWLEDGE.md
    └── 000043-optimizer/KNOWLEDGE.md
```

Only these history copies receive an outcome summary from Adrevo. It includes the assigned strategy, starting score, job status and any verified result. If the worker supplied no knowledge file, the summary stands alone. Interrupted jobs without a verified result provide no verdict on the strategy. The driver always ranks implementations using verifier metadata.

The distiller reconciles findings, removes obsolete advice and writes concise findings for continuing or restarting. Harbor collects the full `/app` including `output/`. Only designated knowledge files (currently a required nonblank `output/KNOWLEDGE.md`) replace their counterparts in the incumbent. Its implementation and score stay in place. The archived jobs and `best.tar.gz` remain unchanged.

## Read the implementation

Start with [search](src/adrevo/search.py) for tier transitions. [race](src/adrevo/race.py) asks the [planner](src/adrevo/planner.py) for strategies, submits optimizers to Ray and decides when to stop. The driver allocates an Adrevo job ID before each submission. `race()` returns a summary. `search()` chooses the transition and records that summary before distillation. `Archive.promote()` adopts the winning job by ID and publishes it if it sets a global best.

Follow [run_optimizer](src/adrevo/optimizer.py) or [run_planner](src/adrevo/planner.py) for one job. Each worker builds the Harbor task directly in its temporary directory. The worker runs `harbor run -c job.yaml` from the task root. [harbor.package_job()](src/adrevo/harbor.py) adds the Adrevo record and [files.pack()](src/adrevo/files.py) archives the directory without rewriting the YAML.

| Path in the worker directory and archive | Contents |
| --- | --- |
| `instruction.md`, `task.toml`, `environment/`, `tests/`, optional `solution/` | Harbor task inputs |
| `job.yaml` | Original job YAML for the selected role |
| `adrevo_metadata.json` | Adrevo job ID, provenance and verifier results |
| `jobs/` | Original Harbor output under `jobs/` |

All workers call `harbor.execute(root, metadata, stop_signal)`. Each planner and distiller gets its own Ray `StopSignal` actor. All optimizers in a race share one actor. When `wait_for_race_end()` returns or Ctrl-C interrupts monitoring, `race()` calls `parallel.request_stop(stop_signal)` to set the shared flag. Workers check it before launching Harbor and poll it every 500 ms during execution. After observing a stop, each running worker waits three more seconds, sends SIGTERM to its Harbor process, waits for teardown and packages available results.

Each worker returns two Ray references, one for the job tarball and one for its metadata. During collection, `get_with_polling()` waits for these results in short intervals so the driver can handle Ctrl-C. On interruption, `collect_jobs()` requests a stop and continues collecting archives before propagating the interrupt.

Verified results that arrive during shutdown still compete. After collection, `select_winner()` chooses the highest valid score, breaking ties by submission order.

All three roles use `archive.save_jobs(parallel.collect_jobs(jobs, stop_signal))`. The [parallel module](src/adrevo/parallel.py) coordinates cancellation and retrieves Ray results in submission order. The archive writes each tarball unchanged and registers its metadata in memory in `job_history`. Race tarballs remain in Ray until monitoring ends, so budget object storage for a full race. A driver crash during monitoring can lose results that have yet to reach disk.

The [Archive](src/adrevo/archive.py) lives on the driver. It holds the initial and active task snapshots in memory and publishes the global best directly to `best.tar.gz`. History contains metadata keyed by job ID. The archive builds snapshots in `save_initial()`, `promote()`, `reset_implementation()` and `replace_knowledge()`. Planners and optimizers receive the same snapshot, including any current `KNOWLEDGE.md`. The planner and distiller also receive a [history tarball](src/adrevo/history.py). It contains optimizer knowledge and annotations. The complete implementations, logs, trajectories and raw metadata remain available in the job archives.

With Ray initialized, call the Python entry point using your project configuration.

```python
from pathlib import Path

from adrevo.cli import resolve_paths, validate_search
from adrevo.search import search

config = resolve_paths(config, Path.cwd())  # Use the project root for relative paths.
validate_search(config)
archive = search(config)
if archive.best_id is not None:
    print(archive.best_score, archive.job_path(archive.best_id))
```

When `archive.best_id` is set, read `(archive.root / "best.tar.gz").read_bytes()` for the best input snapshot. Use `archive.best_score` for its score and `archive.load_job(archive.best_id)` for the archived job that produced it.

## Related Work

[AlphaEvolve](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve), [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve), [LLM4AD](https://github.com/Optima-CityU/llm4ad), [LLaMEA](https://github.com/XAI-liacs/LLaMEA), [skydiscover / AdaEvolve](https://github.com/skydiscover-ai/skydiscover), [GigaEvo](https://github.com/AIRI-Institute/gigaevo-platform/tree/main), [station](https://github.com/dualverse-ai/station), [autoresearch](https://github.com/karpathy/autoresearch), [GEPA](https://github.com/gepa-ai/gepa), [CodeEvolve](https://github.com/inter-co/science-codeevolve), [ThetaEvolve](https://github.com/ypwang61/ThetaEvolve), [TTT-Discover](https://github.com/test-time-training/discover), [Guidance-TTT](https://github.com/Human-Agent-Society/reef/tree/guidance-ttt-support), [ScientistTwo](https://scientist-two.github.io), [autoresearch](https://github.com/karpathy/autoresearch), [RD-Agent](https://github.com/microsoft/RD-Agent), [Agent Laboratory](https://github.com/SamuelSchmidgall/AgentLaboratory), [AI-Scientist](https://github.com/SakanaAI/AI-Scientist), [AI-Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2), [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw), [ClawPhD](https://github.com/ZhihaoAIRobotic/ClawPhD), [Dr. Claw](https://github.com/OpenLAIR/dr-claw), [FARS](https://analemma.ai/fars), [EvoScientist](https://github.com/EvoScientist/EvoScientist), [ScienceClaw](https://github.com/beita6969/ScienceClaw), [claude-scholar](https://github.com/Galaxy-Dawn/claude-scholar), [Research-Claw](https://github.com/wentorai/Research-Claw), [DeepScientist](https://github.com/ResearAI/DeepScientist), [CycleResearcher](https://github.com/zhu-minjun/Researcher), [AutoSOTA](https://github.com/tsinghua-fib-lab/AutoSOTA), [Google /teamwork](https://research.google/blog/advancing-science-engineering-with-antigravitys-teamwork-feature/), [AutoReproduce](https://github.com/AI9Stars/AutoReproduce), [RECLAIM](https://github.com/mithils3/reclaim), [ICML 2026 Repro Challenge](https://huggingface.co/ICML-2026-agent-repro/challenge), [SIA](https://github.com/hexo-ai/sia), [AI-Scientist-v3/Agenetic Scientist](https://github.com/SakanaAI/AI-Scientist-v3), [CORAL](https://github.com/Human-Agent-Society/CORAL), [auto-optimize PRs](https://github.com/search?q=is%3Apr+author%3Ajmschrei+in%3Atitle+%22auto-optimize%22&type=pullrequests&query=is%3Apr+author%3Ajmschrei+in%3Atitle+%22auto-optimize%22), [auto-optimize](https://github.com/jmschrei/auto-optimize), [CodeEvolve](https://github.com/inter-co/science-codeevolve), [EAT](https://github.com/caoshiyi/EAT), [SwamEvolve](https://github.com/Qile-J/SwarmEvolve), [AgentDiscover](https://github.com/mhdfb/AgentDiscover), [AutoEvolver](https://github.com/tengxiaoliu/autoevolver), [Inventa](https://jprithwish.github.io/inventa), [CompoundingKernel](https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer), [GPU-MODE: LinKern Winners](https://www.gpumode.com/news/linear-algebra-kernels-age-of-research-winners), [DeltaEvolve](https://github.com/kongwanbianjinyu/DeltaEvolve), [DeepEvolve](https://github.com/liugangcode/deepevolve), [AlphaResearch](https://github.com/answers111/alpha-research), [SwarmResearch](https://github.com/SwarmResearch/SwarmResearch), [vibesys](https://github.com/uw-syfi/vibesys), [nanoevolve](https://github.com/nanocodexyz/nanoevolve)
