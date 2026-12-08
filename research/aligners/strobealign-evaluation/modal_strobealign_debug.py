"""Explore the baked image with `modal shell modal_strobealign_debug.py::debug`."""

import modal

from modal_strobealign_dl import DATA_ROOT, image, volume


app = modal.App("strobealign-debug")


@app.function(image=image, volumes={str(DATA_ROOT): volume}, include_source=False)
def debug() -> None:
    """Provide the image and Volume for the interactive shell."""
