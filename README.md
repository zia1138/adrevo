# adrevo <a href="https://zia1138.github.io/adrevo"><img src="docs/adrevo.png" align="right" alt="adrevo" /></a>

**Use coding agents to discover new algorithms, improve implementations, generate reinforcement learning curricula, or [optimize anything](https://gepa.dev/blog/2026/02/18/introducing-optimize-anything/) you can verify and score.**

Give adrevo a [Harbor task](https://docs.harborframework.com/tasks/overview) with optional starting code, a **validator** that checks correctness, and a **scorer** that measures success. Coding agents explore competing ideas in parallel, learn from past experiments, and build on verified improvements.

[Harbor](https://www.harborframework.com) sets up environments, runs agents and verifiers, and records trajectories. You can compare [agents and models](https://docs.harborframework.com/agents/pre-integrated-agents) across compute providers and use skills to share discoveries across campaigns.

Each archived experiment is a **replayable task** with its own inputs, instructions, and verifier. Replay tasks to evaluate agents or use them for reinforcement learning.

## Try circle packing

Fit 26 circles inside a unit square. The validator rejects overlaps and circles that cross the boundary. The scorer adds up the radii. How high can an agent push that total?

Run one round (a *race*) with [one planner, four optimizers and one distiller](examples/circle_packing/config_simple.py).

Install Python 3.13+, [uv](https://docs.astral.sh/uv/) and Docker. Start Docker, then run from the repository root with an OpenAI API key for the [Pi agent](examples/circle_packing/job.yaml). Model usage may incur charges.

```bash
uv sync
export OPENAI_API_KEY="your-key-here"
uv run adrevo run examples/circle_packing --config config_simple.py --max-races 1
```

The optimizers create `main.py` from scratch. Open `results_<timestamp>/circle_packing/search.json` to see the incumbent and global best scores. If the submission was valid, unpack `global_best.tar.gz` beside it and look at `environment/app/main.py`. Your original files stay untouched. Use `--max-races 3` to watch the global best evolve across rounds.

## Bring your own Harbor task

One Harbor task serves all three roles. Copy [circle packing](examples/circle_packing/) or follow the [Harbor task layout](https://docs.harborframework.com/tasks/overview). Put any starting code in `environment/app/` alongside these files.

| File | What to put in it |
| --- | --- |
| [OBJECTIVE.md](examples/circle_packing/environment/app/OBJECTIVE.md) | What to improve, how to measure it, constraints and when to stop. |
| [PLANNER.md](examples/circle_packing/environment/app/PLANNER.md) | How the planner should choose a different approach for each optimizer. |
| [DISTILLER.md](examples/circle_packing/environment/app/DISTILLER.md) | How to turn results from several experiments into useful advice. |
| [KNOWLEDGE.md](examples/circle_packing/environment/app/KNOWLEDGE.md) | Notes that evolve as agents work. Start empty or omit this file. |

The first three files stay fixed. Each optimizer tries its strategy on a private copy and can record findings in `OBSERVATIONS.md`. By default, the distiller reviews the results after each race and appends new findings to `KNOWLEDGE.md`.

1. In [`environment/Dockerfile`](examples/circle_packing/environment/Dockerfile), install tools and dependencies first, then copy `app/` to `/app/`. Docker can reuse expensive layers when only the code changes.
2. Configure [`task.toml`](examples/circle_packing/task.toml) to collect `/app`. In [`tests/test.sh`](examples/circle_packing/tests/test.sh), write a score like `{"valid": 1, "reward": 2.51}` to `/logs/verifier/reward.json`. Higher rewards win when `valid` is 1.
3. Copy [`job.yaml`](examples/circle_packing/job.yaml) and save [`config_simple.py`](examples/circle_packing/config_simple.py) as `config.py` in your task. Choose the agent in the YAML and set the search budget in Python.

See the [setup and search guide](docs/index.md) for a Dockerfile walkthrough, parallel workers, model selection and replaying a job.

## Related Work

<details>
<summary>Projects and papers</summary>

[AlphaEvolve](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve), [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve), [LLM4AD](https://github.com/Optima-CityU/llm4ad), [LLaMEA](https://github.com/XAI-liacs/LLaMEA), [skydiscover / AdaEvolve](https://github.com/skydiscover-ai/skydiscover), [GigaEvo](https://github.com/AIRI-Institute/gigaevo-platform/tree/main), [station](https://github.com/dualverse-ai/station), [autoresearch](https://github.com/karpathy/autoresearch), [GEPA](https://github.com/gepa-ai/gepa), [CodeEvolve](https://github.com/inter-co/science-codeevolve), [ThetaEvolve](https://github.com/ypwang61/ThetaEvolve), [TTT-Discover](https://github.com/test-time-training/discover), [Guidance-TTT](https://github.com/Human-Agent-Society/reef/tree/guidance-ttt-support), [ScientistTwo](https://scientist-two.github.io), [autoresearch](https://github.com/karpathy/autoresearch), [RD-Agent](https://github.com/microsoft/RD-Agent), [Agent Laboratory](https://github.com/SamuelSchmidgall/AgentLaboratory), [AI-Scientist](https://github.com/SakanaAI/AI-Scientist), [AI-Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2), [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw), [ClawPhD](https://github.com/ZhihaoAIRobotic/ClawPhD), [Dr. Claw](https://github.com/OpenLAIR/dr-claw), [FARS](https://analemma.ai/fars), [EvoScientist](https://github.com/EvoScientist/EvoScientist), [ScienceClaw](https://github.com/beita6969/ScienceClaw), [claude-scholar](https://github.com/Galaxy-Dawn/claude-scholar), [Research-Claw](https://github.com/wentorai/Research-Claw), [DeepScientist](https://github.com/ResearAI/DeepScientist), [CycleResearcher](https://github.com/zhu-minjun/Researcher), [AutoSOTA](https://github.com/tsinghua-fib-lab/AutoSOTA), [Google /teamwork](https://research.google/blog/advancing-science-engineering-with-antigravitys-teamwork-feature/), [AutoReproduce](https://github.com/AI9Stars/AutoReproduce), [RECLAIM](https://github.com/mithils3/reclaim), [ICML 2026 Repro Challenge](https://huggingface.co/ICML-2026-agent-repro/challenge), [SIA](https://github.com/hexo-ai/sia), [AI-Scientist-v3/Agenetic Scientist](https://github.com/SakanaAI/AI-Scientist-v3), [CORAL](https://github.com/Human-Agent-Society/CORAL), [auto-optimize PRs](https://github.com/search?q=is%3Apr+author%3Ajmschrei+in%3Atitle+%22auto-optimize%22&type=pullrequests&query=is%3Apr+author%3Ajmschrei+in%3Atitle+%22auto-optimize%22), [auto-optimize](https://github.com/jmschrei/auto-optimize), [CodeEvolve](https://github.com/inter-co/science-codeevolve), [EAT](https://github.com/caoshiyi/EAT), [SwamEvolve](https://github.com/Qile-J/SwarmEvolve), [AgentDiscover](https://github.com/mhdfb/AgentDiscover), [AutoEvolver](https://github.com/tengxiaoliu/autoevolver), [Inventa](https://jprithwish.github.io/inventa), [CompoundingKernel](https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer), [GPU-MODE: LinKern Winners](https://www.gpumode.com/news/linear-algebra-kernels-age-of-research-winners), [DeltaEvolve](https://github.com/kongwanbianjinyu/DeltaEvolve), [DeepEvolve](https://github.com/liugangcode/deepevolve), [AlphaResearch](https://github.com/answers111/alpha-research), [SwarmResearch](https://github.com/SwarmResearch/SwarmResearch), [vibesys](https://github.com/uw-syfi/vibesys), [nanoevolve](https://github.com/nanocodexyz/nanoevolve)

</details>
