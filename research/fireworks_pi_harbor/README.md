# fireworks_pi_harbor

These are some, hopefully functional, minimal examples for performing RL experiments on [Fireworks](https://docs.fireworks.ai/)
using the [harbor framework](https://www.harborframework.com/) and [pi agent](https://pi.dev/).
It was created using the [Fireworks AI Cookbook](https://github.com/fw-ai-external/cookbook) skill in codex.

Note that in `pyproject.toml` pins a number of library versions. There are a number
of compatibility issues that I've asked the fireworks team to try to fix. See for example:
https://github.com/fw-ai-external/cookbook/issues/783

To run
```
tar -xf tasks.tar.zst
uv sync
uv run python pi_rl_serverless_multi_inkling.py
```

Note: the above requires defining in your ~/.bashrc

```bash
export FIREWORKS_API_KEY=<your_api_key>
export FIREWORKS_ACCOUNT_ID=<your_account_id>
export HF_TOKEN=<your_hf_token>
```

NOTE: The code requires x86_64 architecture because the TITO package used for capturing rollouts in fireworks
only works on x86_64. It does not work on MacOS. The code also requires `docker` to be installed. 
I recommend using a machine on https://platform.lightning.ai which has what you need pre-installed.

# Alternative: Tinker API

An alternative is: [Thinking Machines: Tinker API](https://tinker-docs.thinkingmachines.ai/cookbook/recipes/harbor-rl/), but
I haven't had time to investigate it deeply.
The Tinker API does support the pi agent in their [train.py](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/recipes/harbor_rl/train.py).

Both fireworks and tinker manage GPU infrastructure for you. 

