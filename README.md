# adrevo <a href="https://zia1138.github.io/adrevo"><img src="docs/adrevo.png" align="right" alt="adrevo" /></a>

Adrevo searches for better implementations of a Harbor task. Ray runs trials in parallel. A Python driver chooses when to keep racing, move to another tier or start a new campaign. Harbor handles every agent call, including planning and distillation.

> Experimental software for research and algorithm development.

## Run circle packing

Install Python 3.13+, uv and Docker. Each Ray worker needs the same Adrevo environment, the Harbor CLI on its PATH, Docker access and credentials for its assigned agents. Only the driver needs the project and archive directories. Ray transports task inputs and results. Any external resources referenced by a job or benchmark still need to be accessible on the workers.

The following small run uses the Fireworks Pi template and requires `FIREWORKS_API_KEY`. It schedules one proposal and one optimization. Provider usage can incur charges.

```bash
uv sync
uv run adrevo run examples/circle_packing --workers 1 --max-races 1 --verbose
```

The full [example configuration](examples/circle_packing/config.py) includes Codex and Claude Code in its last tier. Review the model names, worker counts and provider access before running the full campaign.

```bash
uv run adrevo run examples/circle_packing --coordination peer --verbose
```

## Harbor tasks

The [five builders and inline prompts](src/adrevo/tasks.py) define what the agent receives. Auxiliary tasks copy `task/environment/input/` to `/app/input/`. Each includes `objective.md` and `app/`. Planning tasks also include `recent-race/` when evidence is available.

| Task | Additional inputs | Collected output |
| --- | --- | --- |
| `optimization` | Original benchmark, strategy and optional starting score | `/app` |
| `proposal` | Common planning inputs | `/app/output/strategy.md` |
| `negotiation` | `proposals.json` keyed by worker ID | `/app/output/strategy.md` |
| `portfolio` | `workers.json` in assignment order | `/app/output/strategies.json` |
| `distillation` | `history/` with race outcomes and evidence | `/app/output/AGENTS.md` |

## Configure a search

Define `get_adrevo_config()` in the project’s `config.py`. Create and return an [AdrevoConfig](src/adrevo/config.py). You can set fields in the constructor or update them before returning the object. See the [circle packing config](examples/circle_packing/config.py) for a complete example. Each `Assignment(job_yaml, copies)` allocates that many worker slots. Use one agent per Harbor v2 YAML and absolute paths for external resources referenced inside the YAML. Workers bind each template to a private task and output directory with one sample and zero retries.

CLI paths in the Python config resolve from the project directory. Use `--config` to select a different Python file, `--results-dir` to write under a new base directory grouped by project name, and `--ray-address` to connect to a cluster. `--workers N` limits each tier to the first N slots in assignment order. `--max-races` applies across all campaigns. Each race can involve many paid trials.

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

Each race starts all optimizers from the same workspace and gives each its assigned strategy. The verifier writes numeric rewards to `/logs/verifier/reward.json`. Adrevo requires `valid_key` equal to 1 and maximizes the finite value at `score_key`. Circle packing uses `valid` and `combined_score`.

The first valid winner establishes the tier incumbent. Any strictly higher score replaces it and resets the consecutive failure count. Ties count as misses. The next race **replaces** `environment/app/` with the incumbent's collected workspace, so deleted files stay deleted. The original task still supplies the Dockerfile, objective and trusted tests. The global best tracks the highest verified score across all tiers.

The race deadline starts after coordination and submission. Workers finish packaging before Ray makes their results available. The driver checks each score before fetching its tarball. On the first qualifying result, `first_win` requests immediate interruption, `grace` shortens the deadline to at most the grace interval, and `finish` keeps the original deadline. The driver waits for Harbor teardown and ranks verified submissions that finished during shutdown too.

After `failed_races` consecutive misses, the distiller writes a new `AGENTS.md` using evidence from all completed races. Each new tier starts with the original workspace and that single guidance file. The next campaign returns to the first tier.

## Inspect one experiment

Each Harbor invocation produces one **.tar.gz** containing the exact task inputs, a replay job, metadata and Harbor's original output. A one-worker run with one race looks like this.

```text
circle_packing/
  initial.tar.gz
  best.tar.gz
  search.json
  experiments.jsonl
  experiments/
    000001-propose.tar.gz
    000002-optimize.tar.gz
```

`initial.tar.gz` and `best.tar.gz` are runnable task snapshots with a `nop` job. The latter appears after the first valid submission. `search.json` reports the best experiment, race outcomes and latest distillation. `experiments.jsonl` indexes the metadata already inside each experiment. Negotiations, portfolios and distillations use the same numbering and archive format.

From the run directory, inspect an optimization without starting Harbor.

```bash
mkdir review
tar -xzf experiments/000002-optimize.tar.gz -C review
cd review
cat metadata.json
ls environment/app/
ls jobs/trial/*/artifacts/app/
```

The extracted directory is a Harbor task. `instruction.md` includes the assigned strategy. Compare `environment/app/` (before) with `jobs/trial/*/artifacts/app/` (after). The metadata identifies the parent, strategy experiment, worker and rewards. Interrupted jobs may have partial output. For downstream training, keep archived results and metadata out of agent inputs.

From that directory, `harbor run -c job.yaml` replays the task under a fresh job name, preserving `jobs/trial/`. Replay still requires the configured provider access and external resources and may incur charges. Keep archives private because settings, logs and trajectories can contain sensitive data.

## Automatic distillation

Set `distiller_yaml` and `distillation_seconds` in `AdrevoConfig`. The [distiller](src/adrevo/distillation.py) reads the original objective, starter code, latest guidance and selected evidence from completed races. It must produce a nonempty `/app/output/AGENTS.md` before the search advances.

Each distillation experiment includes the new guidance under `jobs/trial/*/artifacts/app/output/AGENTS.md`.

## Read the implementation

Start with [search](src/adrevo/search.py) for campaigns and tier transitions. [race](src/adrevo/race.py) asks the [coordinator](src/adrevo/coordination.py) for strategies, submits optimizers to Ray and decides when to stop. The driver reads the YAML templates and allocates an experiment ID before each submission.

Follow [run_optimization](src/adrevo/optimization.py) or [run_auxiliary](src/adrevo/auxiliary.py) for one trial. Each worker owns a temporary directory on its machine. The [experiment lifecycle](src/adrevo/experiment.py) packages those files into one in-memory `.tar.gz`.

| Worker-local path | Path inside the experiment tarball |
| --- | --- |
| `task/` | Task files at the archive root |
| `job.yaml` | `job.yaml` with relative paths for replay |
| `metadata.json` | `metadata.json` with provenance and rewards |
| `jobs/` | Original Harbor output under `jobs/` |

Both workers take compressed inputs as top-level `bytes` arguments and return two Ray references from one invocation. The driver waits on the metadata reference first. With `first_win`, it signals cancellation before fetching the qualifying tarball. Running workers send [Harbor](src/adrevo/harbor.py) SIGINT and wait for teardown. The driver saves each tarball unchanged and indexes the results in worker order, including verified submissions completed during shutdown.

The [Archive](src/adrevo/archive.py) lives on the driver. It holds the initial task, incumbent, global best and latest distillation as bytes. History contains metadata keyed by experiment ID. [Task restoration](src/adrevo/tasks.py) reconstructs the next workspace from the initial task and one optional tarball. For planning and distillation, the driver packages [selected evidence](src/adrevo/evidence.py) separately. Budget memory for active tarballs, concurrent results and the growing evidence bundle. Passing bytes directly can duplicate large inputs across submissions.

With Ray initialized, call the Python entry point using your project configuration.

```python
from pathlib import Path

from adrevo.cli import resolve_paths, validate_search
from adrevo.search import search

config = resolve_paths(config, Path.cwd())  # Use the project root for relative paths.
validate_search(config)
archive = search(config)
if archive.best_id is not None:
    print(archive.best_score, archive.path(archive.best_id))
```

`archive.best` contains the original winning experiment bytes. The separate `best.tar.gz` snapshot makes its output the starting code of a runnable task with a nop agent.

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

[AlphaEvolve](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve), [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve), [LLM4AD](https://github.com/Optima-CityU/llm4ad), [LLaMEA](https://github.com/XAI-liacs/LLaMEA), [skydiscover / AdaEvolve](https://github.com/skydiscover-ai/skydiscover), [GigaEvo](https://github.com/AIRI-Institute/gigaevo-platform/tree/main), [station](https://github.com/dualverse-ai/station), [autoresearch](https://github.com/karpathy/autoresearch), [GEPA](https://github.com/gepa-ai/gepa), [CodeEvolve](https://github.com/inter-co/science-codeevolve), [ThetaEvolve](https://github.com/ypwang61/ThetaEvolve), [TTT-Discover](https://github.com/test-time-training/discover), [Guidance-TTT](https://github.com/Human-Agent-Society/reef/tree/guidance-ttt-support), [ScientistTwo](https://scientist-two.github.io), [autoresearch](https://github.com/karpathy/autoresearch), [RD-Agent](https://github.com/microsoft/RD-Agent), [Agent Laboratory](https://github.com/SamuelSchmidgall/AgentLaboratory), [AI-Scientist](https://github.com/SakanaAI/AI-Scientist), [AI-Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2), [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw), [ClawPhD](https://github.com/ZhihaoAIRobotic/ClawPhD), [Dr. Claw](https://github.com/OpenLAIR/dr-claw), [FARS](https://analemma.ai/fars), [EvoScientist](https://github.com/EvoScientist/EvoScientist), [ScienceClaw](https://github.com/beita6969/ScienceClaw), [claude-scholar](https://github.com/Galaxy-Dawn/claude-scholar), [Research-Claw](https://github.com/wentorai/Research-Claw), [DeepScientist](https://github.com/ResearAI/DeepScientist), [CycleResearcher](https://github.com/zhu-minjun/Researcher), [AutoSOTA](https://github.com/tsinghua-fib-lab/AutoSOTA), [Google /teamwork](https://research.google/blog/advancing-science-engineering-with-antigravitys-teamwork-feature/), [AutoReproduce](https://github.com/AI9Stars/AutoReproduce), [RECLAIM](https://github.com/mithils3/reclaim), [ICML 2026 Repro Challenge](https://huggingface.co/ICML-2026-agent-repro/challenge), [SIA](https://github.com/hexo-ai/sia), [AI-Scientist-v3/Agenetic Scientist](https://github.com/SakanaAI/AI-Scientist-v3), [CORAL](https://github.com/Human-Agent-Society/CORAL), [auto-optimize PRs](https://github.com/search?q=is%3Apr+author%3Ajmschrei+in%3Atitle+%22auto-optimize%22&type=pullrequests&query=is%3Apr+author%3Ajmschrei+in%3Atitle+%22auto-optimize%22), [auto-optimize](https://github.com/jmschrei/auto-optimize), [CodeEvolve](https://github.com/inter-co/science-codeevolve), [EAT](https://github.com/caoshiyi/EAT), [SwamEvolve](https://github.com/Qile-J/SwarmEvolve), [AgentDiscover](https://github.com/mhdfb/AgentDiscover), [AutoEvolver](https://github.com/tengxiaoliu/autoevolver), [Inventa](https://jprithwish.github.io/inventa), [CompoundingKernel](https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer), [GPU-MODE: LinKern Winners](https://www.gpumode.com/news/linear-algebra-kernels-age-of-research-winners), [DeltaEvolve](https://github.com/kongwanbianjinyu/DeltaEvolve), [DeepEvolve](https://github.com/liugangcode/deepevolve), [AlphaResearch](https://github.com/answers111/alpha-research), [SwarmResearch](https://github.com/SwarmResearch/SwarmResearch), [vibesys](https://github.com/uw-syfi/vibesys)
