"""Check all five task layouts locally with Harbor's nop agent."""

import shlex
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from adrevo import harbor, tarball
from adrevo.config import AdrevoConfig
from adrevo.distillation import build_distillation
from adrevo.negotiation import build_negotiation
from adrevo.optimization import build_optimization
from adrevo.portfolio import build_portfolio
from adrevo.proposal import build_proposal
from adrevo.records import TrialKind, TrialMetadata


def build_check(root: Path, kind: TrialKind, snapshot: bytes, config: AdrevoConfig) -> None:
    """Exercise the production builder with a small, deterministic example."""
    seconds = config.coordination_seconds
    if kind == "propose":
        build_proposal(root, snapshot, timeout_sec=seconds)
    elif kind == "negotiate":
        build_negotiation(
            root, snapshot, timeout_sec=seconds,
            worker_id=0, proposals=["Profile the implementation", "Review the algorithm"],
        )
    elif kind == "portfolio":
        build_portfolio(
            root, snapshot, timeout_sec=seconds,
            workers=[{"worker_id": 0, "job_config": "nop.yaml", "harness": "nop", "model": None}],
        )
    elif kind == "distill":
        with TemporaryDirectory() as directory:
            trial = Path(directory) / "000001-optimize"
            trial.mkdir()
            (trial / "AGENTS.md").write_text("## Verified outcome\n- Verified score: 1\n")
            history = tarball.pack(Path(directory))
        build_distillation(root, snapshot, history, timeout_sec=config.distillation_seconds)
    elif kind == "optimize":
        build_optimization(root, snapshot, strategy="Inspect the workspace.", parent_score=None)

    # Only the temporary copy gets a smoke verifier. Never load a paid job template.
    write_layout_verifier(root, kind, config.base_task)
    harbor.write_verification_job(root)


def write_layout_verifier(root: Path, kind: TrialKind, base_task: Path) -> None:
    """Check the container against the expected layout, independently of the builder."""
    workspace = Path("/app") if kind == "optimize" else Path("/app/input/app")
    writable = "/app" if kind == "optimize" else "/app/output"
    checks = [
        f"test -d {workspace}", f"test -x {workspace}",
        f"test -d {writable}", f"test -x {writable}", f"test -w {writable}",
    ]
    inputs = [] if kind == "optimize" else ["objective.md"]
    extra = {
        "negotiate": "proposals.json",
        "portfolio": "workers.json",
        "distill": "history/000001-optimize/AGENTS.md",
    }.get(kind)
    if extra:
        inputs.append(extra)
    for name in inputs:
        checks.extend(f"test {flag} /app/input/{name}" for flag in ("-f", "-s", "-r"))

    # Include the project's evaluator and starter code without assuming their names.
    starter = base_task / "environment/app"
    for path in sorted(starter.rglob("*")):
        if path.is_symlink():
            continue
        target = shlex.quote(str(workspace / path.relative_to(starter)))
        checks.append(f"test {'-d' if path.is_dir() else '-f'} {target}")
        checks.append(f"test -r {target}")

    # The verifier owns reward.txt. Run the checks with the agent's permissions.
    task = tomllib.loads((root / "task.toml").read_text())
    user = task.get("agent", {}).get("user")
    if kind == "optimize":
        base = tomllib.loads((base_task / "task.toml").read_text())
        if user != base.get("agent", {}).get("user"):
            raise ValueError("Generated task changed the benchmark agent user")
    elif user != "agent" or task.get("verifier", {}).get("user") != "root":
        raise ValueError("Auxiliary tasks require the agent user and root verifier")
    commands = "\n".join(checks)
    script = root / "tests/test.sh"
    script.write_text(f"""#!/bin/sh
set -eu
echo 0 > /logs/verifier/reward.txt
user={shlex.quote(str(user) if user is not None else '')}
set -- sh -s
if [ -n "$user" ] && [ "$(id -u)" != "$(id -u "$user")" ]; then
    set -- runuser -u "$(id -un "$user")" -- sh -s
fi
if "$@" <<'CHECKS'
set -ex
{commands}
CHECKS
then
    echo 1 > /logs/verifier/reward.txt
fi
""")
    script.chmod(0o755)


def verify(config: AdrevoConfig) -> bool:
    """Run every check sequentially and report failures before cleaning up."""
    snapshot = tarball.initial_snapshot(config.base_task)
    kinds: tuple[TrialKind, ...] = ("propose", "negotiate", "portfolio", "distill", "optimize")
    passed = 0
    for kind in kinds:
        print(f"Checking {kind}...", flush=True)
        with harbor.temp_dir(prefix=f"adrevo-verify-{kind}-") as root:
            try:
                build_check(root, kind, snapshot, config)
                metadata: TrialMetadata = {
                    "id": f"verify-{kind}", "kind": kind, "job_template": "job.yaml",
                    "coordination": config.coordination, "worker_id": 0,
                    "round_number": 0 if kind == "negotiate" else None, "score": None,
                }
                harbor.execute(root, metadata)
                reward = (metadata.get("rewards") or {}).get("reward")
                if metadata.get("exit_code") == 0 and reward == 1:
                    print(f"PASS {kind}")
                    passed += 1
                    continue
                reason = metadata.get("error") or metadata.get("status")
                print(f"FAIL {kind} ({reason}, reward={reward})")
                for log in (root / "jobs/trial").glob("*/verifier/test-*.txt"):
                    print(log.read_text(errors="replace")[-1000:])
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"FAIL {kind} ({exc})")
    print(f"{passed}/{len(kinds)} layout checks passed.")
    return passed == len(kinds)
