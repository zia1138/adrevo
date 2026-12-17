"""The driver selects trial evidence and sends one compressed snapshot via Ray."""

import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from adrevo.archive import Archive
from adrevo.experiment import pack, write_json


def package_evidence(archive: Archive, outcomes: list[dict]) -> bytes:
    """Package only the requested race outputs. Never recursively include old tasks."""
    numbers = {race["number"] for race in outcomes}
    with TemporaryDirectory(prefix="adrevo-evidence-") as directory:
        dest = Path(directory)
        write_json(dest / "outcomes.json", {"races": outcomes})
        for name, metadata in archive.experiments.items():
            if metadata.get("race") not in numbers:
                continue
            trial = metadata.get("directory")
            with tarfile.open(archive.path(name)) as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    relative = member.name
                    if trial and relative.startswith(f"{trial}/"):
                        relative = relative.removeprefix(f"{trial}/")
                        if not (relative.startswith("artifacts/") or relative in (
                            "agent/trajectory.json", "verifier/test-stdout.txt"
                        )):
                            continue
                    elif relative not in ("metadata.json", "instruction.md"):
                        continue
                    tar.extract(member.replace(name=relative), dest / name, filter="data")
        return pack(dest)


def extract_evidence(data: bytes, destination: Path) -> None:
    """Unpack planning inputs inside the worker's generated task."""
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as tar:
        tar.extractall(destination, filter="data")
