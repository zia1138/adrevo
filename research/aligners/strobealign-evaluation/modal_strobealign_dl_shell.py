"""Inspect the download image and Volume with a default-sized shell.

    modal shell modal_strobealign_dl_shell.py::dl

The shell uses Modal's default CPU and memory requests.
"""

import modal

from modal_strobealign_dl import DATA_ROOT, image, volume


app = modal.App("strobealign-download-shell")


@app.function(image=image, volumes={str(DATA_ROOT): volume}, include_source=False)
def dl() -> None:
    """Provide the image and Volume for the interactive shell."""
