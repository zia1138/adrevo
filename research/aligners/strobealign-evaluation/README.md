# strobealign-evaluator

Code for running https://github.com/NBISweden/strobealign-evaluation on modal.

Model is installed in the uv environment. Make sure you've run `modal setup` to make
sure modal is setup.

```bash
uv sync
source .venv/bin/activate
git clone git@github.com:NBISweden/strobealign-evaluation.git
python modal_strobealign_build.py  # build docker image with pixi environment pre-installed
python modal_strobealign_dl.py # run snakemake script to download and simulate reads on modal
```

You can access a running snakemake process. Find the ta-... container ID for the running strobealign-datasets app. Then attach to it:

```bash
modal container list
modal container exec --pty ta-YOUR-CONTAINER-ID /bin/bash
```


