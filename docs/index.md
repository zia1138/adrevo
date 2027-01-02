# adrevo guide

![adrevo](adrevo.png){align=right}

Start with the [circle-packing quickstart](https://github.com/zia1138/adrevo/blob/adrevo-harbor/README.md#try-circle-packing). This guide explains how to adapt your own task, control the search and inspect the results.

## How a race works

A race is one round of optimization. The **incumbent** is the implementation the next race starts from. The **global best** is the highest-scoring valid implementation across the entire run.

Planning starts immediately, even if there is no implementation yet. The first valid winner establishes the incumbent score. Without a verified starting score, that result tells you what the solution achieved, not how much it improved.

1. The planner reads the incumbent, the objective and recent findings. It proposes one strategy per optimizer.
2. Ray runs the optimizers in parallel. Each gets its own copy of the same starting application and one strategy.
3. Harbor runs the task verifier and collects each application. adrevo ranks the valid submissions and adopts a winner that beats the incumbent.
4. The search policy selects the next group of workers. It can also distill knowledge or restore the original code while keeping what the agents learned.

The circle-packing example starts without `main.py`. Each of the four optimizers creates one and checks its output with the supplied `evaluate.py`. The simple configuration distills findings after every race. The [full configuration](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/config.py) adds transitions between models.

## Set up a Harbor task

Follow the [Harbor task overview](https://docs.harborframework.com/tasks/overview). The same task serves all three roles. Keep the files you want to evolve together under `environment/app/`. The Dockerfile, tests and configuration live outside that directory.

```text
my_task/
├── task.toml
├── instruction.md          # For standalone Harbor runs
├── environment/
│   ├── Dockerfile
│   ├── benchmark/
│   │   ├── evaluate.py     # Optional local evaluator
│   │   └── pyproject.toml  # Local evaluator dependencies
│   └── app/
│       ├── OBJECTIVE.md
│       ├── PLANNER.md
│       ├── DISTILLER.md
│       ├── KNOWLEDGE.md    # Optional starting notes
│       ├── main.py         # Optional starting implementation
│       └── pyproject.toml  # Example dependencies
├── tests/
│   ├── test.sh
│   └── evaluate.py         # Independent scoring code in this example
├── job.yaml                # Harbor agent and model
└── config.py               # adrevo search settings
```

### Write the instructions

Put the task instructions and any starting implementation in `environment/app/`. The [example Dockerfile](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/environment/Dockerfile) copies it to `/app`. All three roles read the fixed objective and any accumulated knowledge.

| File in `environment/app/` | Contents | During search |
| --- | --- | --- |
| [OBJECTIVE.md](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/environment/app/OBJECTIVE.md) | Goal, constraints, evaluation procedure, stopping criterion and submission requirements | Required, fixed |
| [PLANNER.md](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/environment/app/PLANNER.md) | How to choose complementary strategies | Required, fixed |
| [DISTILLER.md](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/environment/app/DISTILLER.md) | How to consolidate evidence | Required, fixed |
| [KNOWLEDGE.md](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/environment/app/KNOWLEDGE.md) | Findings, hypotheses and unsuccessful approaches | Optional at startup, evolves |

adrevo restores the three instruction files when promoting a winner. Only the distiller updates accumulated knowledge. It can create `KNOWLEDGE.md` if absent. For existing projects, move the benchmark requirements from `AGENTS.md` into `OBJECTIVE.md` and any research notes into `KNOWLEDGE.md`.

Agent-specific instructions such as `AGENTS.md` and external skills are optional. adrevo treats them like ordinary application files when they live under `/app`. To keep external skills fixed across promotions, install them outside `/app` in a location your agent supports.

A project may include `instruction.md` for standalone Harbor runs. adrevo excludes it from snapshots and generates a request for each job.

The names `/app/OBSERVATIONS.md`, `/app/history/` and `/app/output/` are reserved. adrevo removes them from reusable snapshots while keeping raw job archives intact. Ensure the Dockerfile copies the whole application, the agent can write to `output/`, and Harbor collects its contents.

For circle packing, the objective defines a legal arrangement of circles and the score. The planner can assign one worker to try new starting positions and another to refine the radii. Optimizers can record measurements in `OBSERVATIONS.md`. The distiller can then explain which initial arrangements were worth refining.

### Keep rebuilds fast

Harbor builds from `environment/`. In the [circle-packing Dockerfile](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/environment/Dockerfile), the agent, Python interpreter and dependency cache live outside `/app`. Put expensive installation steps before the files that change each race. The following excerpt assumes the image already has uv, Python and an `agent` user with write access to `/app` and `/benchmark`.

```dockerfile
WORKDIR /app
USER agent
COPY --chown=agent:agent benchmark/pyproject.toml /benchmark/
RUN uv sync --project /benchmark --link-mode copy
COPY --chown=agent:agent app/pyproject.toml /app/
RUN uv sync --project /app
USER root
RUN chown -R root:root /benchmark
COPY benchmark/ /benchmark/
COPY --chown=agent:agent app/ /app/
```

The image contains two environments. From `/app`, run the solution with `/app/.venv` and the evaluator with `/benchmark/.venv`:

```bash
uv run main.py && uv run --project /benchmark --no-sync /benchmark/evaluate.py && cat results.json
```

`--project` selects the evaluator's dependencies while keeping `/app` as the working directory for both JSON files. `--no-sync` uses the preinstalled environment without updating the root-owned benchmark. The verifier skips the application's `.venv` when copying the submission to scratch space.

Copy a lockfile with the dependency manifest if your project uses one. An edit to `main.py` or `KNOWLEDGE.md` then leaves the dependency layer reusable on the same builder. A change to the manifest causes Docker to repeat the install. See [Docker's build cache guide](https://docs.docker.com/build/cache/optimize/).

The example also installs Pi in the image and sets `skip_install: true` in [job.yaml](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/job.yaml). Use that setting only with an agent that supports it and an image containing the agent. The example prepares a separate cache for the verifier. If you adapt it, keep the working directory writable by the agent and make sure the verifier can run with its own dependencies.

### Collect and score the implementation

Declare the application in `task.toml` so Harbor collects it at `artifacts/app/`.

```toml
[[artifacts]]
source = "/app"
```

`adrevo run` checks this declaration before starting Ray. A job YAML alone cannot supply it. The [example task](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/task.toml) excludes generated results, virtual environments and caches. Archives keep regular files and directories only.

Each race starts all optimizers from the same application and gives each its assigned strategy. The verifier writes numeric metrics such as `{"valid": 1, "reward": 2.51}` to `/logs/verifier/reward.json`. adrevo maximizes the finite `reward` only when `valid` equals 1 and Harbor collected a usable application. Circle packing maps the evaluator's `correct` flag to `valid` and `combined_score` to `reward`.

In [tests/test.sh](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/tests/test.sh), the verifier reruns the submitted code as the agent in a scratch directory. It checks the resulting JSON with its own evaluator. Keep your scoring logic in `tests/` even if you provide a local evaluator for the optimizer.

### Try the task directly

With provider credentials set, run the example from its task directory to check the Docker build, agent and verifier together. This runs a paid agent job using the project's [instruction.md](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/instruction.md).

```bash
cd examples/circle_packing
uv run harbor run -c job.yaml
```

Check the trial's `result.json` and `artifacts/app/` under `jobs/<job>/<trial>/`. If you change the agent or the Dockerfile, this is a quick way to check the integration before launching multiple workers.

## Configure a search

For a first project, copy [config_simple.py](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/config_simple.py) into your task as `config.py` alongside [job.yaml](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/job.yaml). Edit the provider and model settings as needed. From the repository root, run `uv run adrevo run my_task --config config.py --max-races 1`.

Define `get_adrevo_config()` in the project’s `config.py`. Create and return an [AdrevoConfig](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/config.py). You can set fields in the constructor or update them before returning the object. See the [circle packing config](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/config.py) for a complete example. Each `Assignment(job_yaml_path, copies)` allocates that many worker slots. Use one agent per Harbor v2 YAML and absolute paths for external resources referenced inside the YAML. Each Harbor job runs one sample with zero Harbor retries in a private task and output directory.

`tier.job_yaml_paths()` returns one path per worker slot in assignment order. The driver reads the selected file and sends its bytes as `job_yaml` to each Ray worker. The job record stores the original filename as `job_yaml_name`. [harbor.py](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/harbor.py) validates the YAML at startup. Workers write those bytes unchanged to `job.yaml` for planning, optimization and distillation.

Set `task` to the shared Harbor directory, and `planner_job_yaml_path` and `distiller_job_yaml_path` to your chosen jobs. The two paths may be identical or reuse an optimizer job. Role-specific models and timeout overrides belong in those files. The shared task supplies the default timeout.

For every job set `tasks: [{path: ./}]` and omit datasets and `job_name`. Keep Harbor's defaults for `jobs_dir` (`jobs`), `n_samples` (1) and `retry.max_retries` (0). adrevo validates these settings before launching workers.

CLI paths in the Python config resolve from the project directory. Use `--config` to select a different Python file, `--results-dir` to write under a new base directory grouped by project name, and `--ray-address` to connect to a cluster. `--max-races` applies across the entire search. Each race can involve many paid jobs.

### Run locally or on Ray

Run these commands from the repository root. Install Python 3.13+, uv and Docker, start Docker and set `OPENAI_API_KEY` for the simple example.

```bash
uv sync
uv run adrevo run examples/circle_packing --config config_simple.py --max-races 2 --verbose
```

The full [example configuration](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/config.py) uses `job-pi-long.yaml` for planning and distillation and includes Codex and Claude Code in the `frontier` tier. Review the model names, worker counts and provider access before running the full search.

```bash
uv run adrevo run examples/circle_packing --config config.py --verbose
```

Loguru reports search progress at INFO by default. Follow a job ID from submission through Harbor execution and archival. During shutdown, the logs show cancellation, Harbor teardown, result collection and Ray disconnection. Use `--verbose` to also print the selected job files and tier budgets at startup.

Each Ray worker needs the same adrevo environment, the Harbor CLI on its PATH, Docker access and credentials for its assigned agents. Only the driver needs the project and archive directories. Ray transports the snapshots and results. External resources referenced by a job must be accessible on the workers.

### Select a winner

Once the incumbent has a score, any strictly higher score replaces it and resets the consecutive failure count. Ties count as misses. When promoting a winner, the driver **replaces** `environment/app/` in the active task with the winner's collected application, so deleted implementation files stay deleted. The original task still supplies the Dockerfile and trusted tests. The global best tracks the highest verified score across all tiers.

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

- **Progress** means a strictly better incumbent or the first valid result after a start or restart. The driver promotes the winning implementation, resets the stagnation count and takes `on_progress`. A tier can return to cheaper workers when progress resumes.
- **Stagnation** advances one step in `on_stagnation` per miss. The final action repeats until progress, a restart or a tier change resets the count. To wait one race before intervening, use a transition to the same tier with `distill="none"` first.
- **Distillation** follows selection. Use `distill="race"` to append findings from the latest race or `distill="history"` to rewrite the notes using all completed races across tiers and restarts. The default is `"race"`. Use `"none"` to skip distillation. It can run on either progress or stagnation.
- **Restart** restores the starter files and clears the incumbent score. It retains the latest knowledge and the global best. In circle packing, this removes the evolved `main.py` while restoring the original evaluator and dependencies. For example, `Transition("explore", distill="history", restart=True)` consolidates knowledge before restarting in `explore`.

The driver records the failure count and selected transition in `search.json`. The final race still executes any configured transition, including a paid distillation. `max_races` caps optimization races only.

## Role outputs and retries

Each job starts from the same kind of snapshot. The project supplies one Dockerfile, one `task.toml`, one benchmark verifier and an application under `environment/app/`. For each of the three agent roles, the worker writes the selected job YAML unchanged and generates a role-specific `instruction.md`. Harbor always collects `/app`.

| Role | Fixed instructions | What adrevo uses from the collected application |
| --- | --- | --- |
| [Planner](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/planner.py) | [PLANNER.md](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/environment/app/PLANNER.md) | One nonblank `output/<worker_id>.md` per optimizer, starting at `0.md` |
| [Optimizer](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/optimizer.py) | [OBJECTIVE.md](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/environment/app/OBJECTIVE.md) | Winning implementation and optional per-job observations |
| [Distiller](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/distiller.py) | [DISTILLER.md](https://github.com/zia1138/adrevo/blob/adrevo-harbor/examples/circle_packing/environment/app/DISTILLER.md) | A nonblank `output/KNOWLEDGE.md` |

The planner prepares one portfolio per race. Its prompt lists each optimizer’s slot and job filename. Both the planner and optimizers receive the incumbent and global best scores when available. After a restart, the global best remains a reference. The first valid winner can become the new incumbent even if its score is lower. If the planner needs to know what a model does well, describe that in `PLANNER.md`. It sees the previous race's annotated findings under `/app/history/`, empty on the first race. Each optimizer sees only its assigned strategy. The distiller receives the history selected by the tier transition.

The first planner attempt and each distiller start with an empty `/app/output/`. Only their private copies of `tests/test.sh` are replaced by the [output verifier](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/output_verifier.sh). A reward of 1 means it found a nonempty file. adrevo checks the required filenames and contents after archiving the job. Only the benchmark verifier scores implementations.

### Retry limits

These [configuration fields](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/config.py) count the first attempt. Set a limit to 1 to disable retries for that role. A race can involve several paid Harbor jobs even with retries disabled.

| Setting | Default | When adrevo retries | When attempts run out |
| --- | --- | --- | --- |
| `planner_attempts` | 3 | One or more workers lack a usable strategy | Stop before launching optimizers |
| `optimizer_attempts` | 2 | A recorded execution error, missing or malformed trial result, or an unverified trial with retryable Harbor errors | Leave this slot unscored and keep the other results |
| `distiller_attempts` | 3 | The distiller output is missing, blank or invalid | Stop with the previous knowledge intact |

**Planning and distillation.** Missing rewards, unexpected rewards or missing artifacts also trigger retries. The driver archives every attempt and updates the next `instruction.md` with feedback. It preserves the first nonblank UTF-8 strategy for each slot and asks the planner to fill the gaps. A distiller retry starts with empty `output/`, the original incumbent and the same evidence. A recorded worker execution error stops these roles immediately.

**Optimization.** One Ray task owns each slot. Every attempt uses a fresh directory, the same starting files, strategy and job YAML, and the same race stop signal. A verified rejection, disappointing score or cancellation ends the attempt without a retry. The archive retains only the final attempt, so its cost and time exclude discarded attempts.

All three roles record the one-based `attempt` in `adrevo_metadata.json`. For planner and distiller retries, `retry_of` identifies the previous archived job. The race references the planner that completed the portfolio. Ray failures that prevent a worker from returning a job still propagate.

## Automatic distillation

Optimizers read `/app/KNOWLEDGE.md` and can append findings to `/app/OBSERVATIONS.md` during an experiment. Each optimizer starts without an observations file. Promotion preserves the incumbent’s knowledge, even if the optimizer edited it. Observations stay in the job archive and never enter the promoted application.

The planner sees the previous race. The [distiller](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/distiller.py) sees the races selected by the transition. Both receive the current application and one history folder per selected optimizer.

```text
/app/
├── OBJECTIVE.md
├── KNOWLEDGE.md                  optional
├── PLANNER.md
├── DISTILLER.md
├── main.py
├── output/
└── history/
    ├── 000042-optimizer/
    │   ├── EXPERIMENTS.md
    │   └── CHANGES.diff
    └── 000043-optimizer/EXPERIMENTS.md
```

`EXPERIMENTS.md` contains the assigned strategy, any observations and the independent outcome. The driver omits the observations section when no notes were collected. An interruption without a verified score leaves the strategy unproven.

Both the planner and distiller receive available `CHANGES.diff` files. The planner compares edits with reported findings and verified outcomes to avoid repeating experiments and identify promising follow-ups. The driver uses `git diff --no-index` to compare the archived `environment/app/` with that job’s collected `artifacts/app/`, skipping fixed instructions, knowledge, temporary folders and artifact exclusions. The diff also skips lockfiles, virtual environments, dependency directories such as `node_modules` and common caches at any depth. These filters apply only to the comparison. Patches are limited to 32 KiB per job and 256 KiB total, newest races first. Missing patches mean no comparison was available. An unchanged submission can still reflect experiments the worker reverted.

Both modes write `/app/output/KNOWLEDGE.md`. The driver validates the file before applying it to the active snapshot.

- **Race** appends new findings to the existing notes, creating the file if needed. If the distiller writes exactly `NO_NEW_FINDINGS`, the driver leaves the notes unchanged.
- **History** replaces the entire document so the distiller can merge duplicates and correct obsolete advice. A blank file or `NO_NEW_FINDINGS` triggers a retry.

Neither mode changes the implementation, its score, earlier job archives or `global_best.tar.gz`.

## Snapshots and archived jobs

Each archived `.tar.gz` includes the task inputs, job YAML, metadata and Harbor output for one trial. A one-worker run with one race and default distillation looks like this.

```text
circle_packing/
  initial.tar.gz
  global_best.tar.gz
  search.json
  jobs/
    000001-planner.tar.gz
    000002-optimizer.tar.gz
    000003-distiller.tar.gz
```

**Snapshots** supply inputs for future workers. Both `initial.tar.gz` and `global_best.tar.gz` contain only `task.toml`, `environment/`, `tests/` and optional `solution/`. The first freezes the starter. The second appears after the first valid optimizer score and puts the global best implementation in `environment/app/`.

**Archived jobs** preserve individual Harbor runs. To replay a run, extract its tarball under `jobs/`. For an optimization, the worker takes a snapshot, adds its own `instruction.md` and `job.yaml`, runs Harbor and archives the whole directory with `adrevo_metadata.json`. Promotion takes the winning implementation from the collected `/app` and retains the current instructions and knowledge.

`search.json` records the current job ID and score (`incumbent`, `incumbent_score`) and the run-wide job ID and score (`global_best`, `global_best_score`). The incumbent fields are null at startup and immediately after a restart. Each race records its starting `incumbent_score`, outcome and any `distillation_id`. All three roles use the same numbering and archive format.

Use the adrevo job ID (`metadata["id"]`, such as `000002-optimizer`) to look up a job in the archive. The Harbor trial UUID is stored separately in `metadata["harbor_trial_id"]` when available. `harbor_job_dir` and `harbor_trial_dir` locate the native Harbor directories within this archive. Each optimizer records its zero-based `worker_id` and `planner_id`. Each race links its `planner_id` to the ordered `optimizer_ids`. See [JobMetadata and RaceSummary](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/records.py) for the fields and when they appear.

### From task inputs to trial artifacts

Paths in `adrevo_metadata.json` are relative to the archived job. The outer `jobs/` directory holds adrevo tarballs. The inner `jobs/` is Harbor's own output.

| Metadata field | Path inside a job | Contents |
| --- | --- | --- |
| `harbor_job_dir` | `jobs/<job>/` | Harbor job results |
| `harbor_trial_dir` | `jobs/<job>/<trial>/` | Agent logs, verifier output and trial result |
| `trial_artifacts` | `jobs/<job>/<trial>/artifacts/` | Files collected after execution, including `app/` |

Output paths can be null when a job ends early. [files.copy()](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/files.py) copies from a directory, an archive path or in-memory tar bytes. For example, you can copy just the optimizer's observations for inspection.

```python
files.copy(
    source=archive.job_path(job_id),
    source_dir=files.trial_artifacts(record) / "app",
    destination=history / job_id,
    include=("OBSERVATIONS.md",),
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

## Debug a run

To keep worker and Harbor temporary directories on disk for debugging, set `ADREVO_DEBUG_DIR` before running `adrevo`. adrevo keeps intermediate snapshots, history, role outputs and temporary Harbor tasks there. The driver forwards the resolved path to Ray workers. This is independent of `--ray-debug` (which enables Ray's interactive and post-mortem debugger via `RAY_DEBUG` and `RAY_DEBUG_POST_MORTEM`), and can be combined with `--ray-debug` so generated task files remain inspectable after a worker pauses or exits.

```bash
ADREVO_DEBUG_DIR=./adrevo_debug uv run adrevo run examples/circle_packing --config config_simple.py --max-races 2 --verbose
```

## Read the implementation

Start with [search](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/search.py) for tier transitions. [race](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/race.py) asks the [planner](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/planner.py) for strategies, submits optimizers to Ray and decides when to stop. The driver allocates an adrevo job ID before each submission. `race()` returns a summary. `search()` chooses the transition and records that summary before distillation. `Archive.promote()` adopts the winning job by ID and publishes it if it sets a global best.

Follow [run_optimizer](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/optimizer.py) or [run_planner](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/planner.py) for one job. Each worker builds the Harbor task directly in its temporary directory. The worker runs `harbor run -c job.yaml` from the task root. [harbor.package_job()](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/harbor.py) adds the adrevo record and [files.pack()](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/files.py) archives the directory without rewriting the YAML.

| Path in the worker directory and archive | Contents |
| --- | --- |
| `instruction.md`, `task.toml`, `environment/`, `tests/`, optional `solution/` | Harbor task inputs |
| `job.yaml` | Original job YAML for the selected role |
| `adrevo_metadata.json` | adrevo job ID, provenance and verifier results |
| `jobs/` | Original Harbor output under `jobs/` |

All workers call `harbor.execute(root, metadata, stop_signal)`. Each planner and distiller gets its own Ray `StopSignal` actor. All optimizers in a race share one actor. When `wait_for_race_end()` returns or Ctrl-C interrupts monitoring, `race()` calls `parallel.request_stop(stop_signal)` to set the shared flag. Workers check it before launching Harbor and poll it every 500 ms during execution. After observing a stop, each running worker waits three more seconds, sends SIGTERM to its Harbor process, waits for teardown and packages available results.

Each worker returns two Ray references, one for the job tarball and one for its metadata. During collection, `get_with_polling()` waits for these results in short intervals so the driver can handle Ctrl-C. On interruption, `collect_jobs()` requests a stop and continues collecting archives before propagating the interrupt.

Verified results that arrive during shutdown still compete. After collection, `select_winner()` chooses the highest valid score, breaking ties by submission order.

The [parallel module](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/parallel.py) coordinates cancellation and retrieves Ray results in submission order. The archive writes each tarball unchanged and registers its metadata in memory in `job_history`. Race tarballs remain in Ray until monitoring ends, so budget object storage for a full race. A driver crash during monitoring can lose results that have yet to reach disk.

The [Archive](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/archive.py) lives on the driver. It holds the initial and active task snapshots in memory and publishes the global best directly to `global_best.tar.gz`. History contains metadata keyed by job ID. The archive builds snapshots in `save_initial()`, `promote()`, `reset_implementation()`, `append_knowledge()` and `replace_knowledge()`. Planners and optimizers receive the same snapshot, including any current `KNOWLEDGE.md`. The planner and distiller also receive a [history tarball](https://github.com/zia1138/adrevo/blob/adrevo-harbor/src/adrevo/history.py). It contains optional observations, assignments, outcomes and available implementation diffs. The complete implementations, logs, trajectories and raw metadata remain available in the job archives.

### Python entry point

With Ray initialized, call the Python entry point from your task directory.

```python
from pathlib import Path

from adrevo.cli import resolve_paths, validate_search
from adrevo.search import search
from config import get_adrevo_config

config = resolve_paths(get_adrevo_config(), Path.cwd())
validate_search(config)
archive = search(config)
if archive.global_best_id is not None:
    print(archive.global_best_score, archive.job_path(archive.global_best_id))
```

When `archive.global_best_id` is set, read `(archive.root / "global_best.tar.gz").read_bytes()` for the global best input snapshot. Use `archive.global_best_score` for its score and `archive.job_path(archive.global_best_id).read_bytes()` for the archived job that produced it.
