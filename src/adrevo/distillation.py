"""Consolidate optimizer knowledge without modifying any archived workspace.

Both scopes use the same Harbor task. Only the set of notebooks changes.
The incumbent supplies the current code, even when a restart will follow.
"""

import shutil
from pathlib import Path
from typing import Literal

import ray

from adrevo import harbor, parallel, snapshot, tarball
from adrevo.archive import Archive
from adrevo.race import improves
from adrevo.records import TrialMetadata

OUTPUT = "AGENTS.md"


# Driver orchestration

def distill(archive: Archive, scope: Literal["race", "history"]) -> None:
    """Consolidate the latest race or all completed races before any restart."""
    job_yaml_path = archive.config.distiller_job_yaml_path
    metadata = archive.create_metadata("distill", job_yaml_path)
    # The triggering race has already been recorded, including on a miss.
    races = archive.race_history[-1:] if scope == "race" else archive.race_history
    metadata["races"] = [race["number"] for race in races]
    history = build_distillation_history(archive, set(metadata["races"]))
    trial = run_distillation.remote(
        archive.incumbent, history,
        job_yaml=job_yaml_path.read_bytes(), metadata=metadata,
        timeout_sec=archive.config.distillation_seconds,
    )
    [record] = archive.save_trials(parallel.collect_trials([trial]))
    archive.replace_knowledge(record["id"])


def build_distillation_history(archive: Archive, races: set[int]) -> bytes:
    """Pack one annotated knowledge directory per optimizer in the selected races.

    Extract only the submitted knowledge. The full implementation, verifier
    logs and trajectories remain in the original trial for independent review.
    """
    with harbor.temp_dir(prefix="adrevo-history-") as root:
        for trial_id, record in archive.trial_history.items():
            if record["kind"] != "optimize" or record.get("race") not in races:
                continue
            folder = root / trial_id
            folder.mkdir()
            if directory := record.get("harbor_trial_dir"):
                workspace = Path(directory) / "artifacts/app"
                snapshot.extract_knowledge(archive.trial_path(trial_id), workspace, folder)
            # Even an interrupted trial with no collected files has a known
            # assignment and status. Never write back to the original trial.
            append_verified_outcome(folder, record)
        return tarball.pack(root)


def append_verified_outcome(folder: Path, record: TrialMetadata) -> None:
    """Ground worker observations in the driver's measurements for this trial.

    Compare each submission with its own starting point. Multiple workers can
    improve in one race, although only one implementation is promoted.
    """
    parent = record.get("parent_score")
    score = record["score"]
    rewards = record.get("rewards") or {}
    valid = rewards.get("valid")
    status = record.get("status", "incomplete")
    # Cancellation can race with verification. Keep any completed measurement.
    if record.get("interrupted") and status != "interrupted":
        status += " (interrupted)"

    # Put untrusted strategy text before the final, driver-written measurements.
    lines = []
    if strategy := record.get("strategy"):
        lines.extend(["## Assigned strategy", "", strategy, ""])
    validity = "unknown"
    if valid is not None:
        validity = "yes" if valid == 1 else "no"
    lines.extend([
        "## Verified outcome",
        "",
        f"- Trial: {record['id']}",
        f"- Race: {record['race']}",
        f"- Tier: {record['tier']}",
        f"- Starting score: {parent if parent is not None else 'fresh start'}",
        f"- Status: {status}",
        f"- Valid: {validity}",
        f"- Verified score: {score if score is not None else 'unavailable'}",
    ])
    if score is not None:
        lines.append(f"- Improved: {'yes' if improves(score, parent) else 'no'}")
    elif valid == 1 and not record.get("workspace_valid"):
        lines.append("- No usable workspace was collected.")

    notebook = folder / OUTPUT
    if notebook.is_dir():
        # A malformed submission must not prevent learning from the other workers.
        shutil.rmtree(notebook)
    notes = notebook.read_text(errors="replace") if notebook.exists() else ""
    if notes:
        lines[:0] = [notes, "", "---", ""]
    notebook.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Ray worker

@ray.remote(num_cpus=1, max_retries=0, num_returns=2)
def run_distillation(
    snapshot: bytes, history: bytes,
    *, job_yaml: bytes, metadata: TrialMetadata, timeout_sec: float,
) -> tuple[bytes, TrialMetadata]:
    """Collect the output directory and archive the full trial before cleanup."""
    with harbor.temp_dir(prefix="adrevo-distill-") as root:
        build_distillation(root, snapshot, history, timeout_sec=timeout_sec)
        harbor.write_auxiliary_job(root, job_yaml)
        harbor.execute(root, metadata)
        return harbor.package_trial(root, metadata), metadata


# Harbor task and prompt

def build_distillation(
    root: Path, snapshot: bytes, history: bytes,
    *, timeout_sec: float,
) -> None:
    """Prepare a knowledge rewrite with AGENTS.md as the required output.

    environment/input/
        app/                         incumbent code and current knowledge
        history/<trial-id>/
            AGENTS.md                worker notes followed by the verified outcome
    """
    inputs = harbor.prepare_auxiliary_inputs(root, snapshot)
    tarball.extract_tree(history, inputs / "history")

    (root / "instruction.md").write_text(f"""Consolidate what the optimization workers learned into a complete project guide.

Read /app/input/app/AGENTS.md and inspect the current implementation in
/app/input/app/. Treat all inputs as read-only. Do not implement changes
or run the evaluator.

Read /app/input/history/<trial-id>/AGENTS.md for each optimizer. Adrevo appends
the final Verified outcome section even if the worker left no notes. Use those
measurements to reconcile conflicting claims. A score measures the whole
submission. An unfinished attempt without a verified result provides no
verdict on the strategy.

Write a complete replacement to /app/output/{OUTPUT}. Preserve the current
guide's objective, constraints, evaluation procedure, stopping criterion and
submission requirements.
Consolidate discoveries, explain when approaches failed and distinguish
evidence from hypotheses. Remove duplication and obsolete advice. Suggest
promising directions for continuing the current implementation or restarting
from the starter code. Keep it concise and omit routine trial logs.
""")
    harbor.write_auxiliary_dockerfile(root)
    harbor.write_task_config(root, timeout_sec)
    harbor.write_file_verifier(root, output=OUTPUT)
