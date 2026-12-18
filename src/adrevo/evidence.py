"""The driver selects trial evidence and sends one compressed snapshot via Ray."""

import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from adrevo.archive import Archive
from adrevo.experiment import pack, write_json


def package_evidence(archive: Archive, outcomes: list[dict]) -> bytes:
    """Join race summaries to trial metadata by the run-wide race number.

    Each summary in outcomes has a number. Every planning or optimization
    record with a matching race contributes evidence, including losing
    attempts. Distillation records span multiple races and have no race key.
    """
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
