"""Search state references durable tarballs. Only a running race holds a staged task."""

from dataclasses import dataclass
from pathlib import Path

from adrevo.config import Tier


@dataclass(frozen=True)
class Candidate:
    """The optimization experiment containing the winning /app and its score."""

    experiment: Path
    score: float


@dataclass(frozen=True)
class RaceResult:
    number: int
    tier: str
    winner: Candidate | None
    improved: bool


@dataclass(frozen=True)
class RaceSpec:
    """Every competitor sees a private copy of the same staged starting task."""

    number: int
    campaign: int
    tier: Tier
    task: Path
    guidance: Path | None
    incumbent: Candidate | None = None
    recent: RaceResult | None = None

    def improves(self, candidate: Candidate | None) -> bool:
        """Use the same threshold for early stopping and incumbent promotion."""
        if candidate is None:
            return False
        if self.incumbent is None:
            return True
        gain = candidate.score - self.incumbent.score
        return gain > 0 and gain >= self.tier.min_gain * abs(self.incumbent.score)


@dataclass(frozen=True)
class SearchResult:
    best: Candidate | None
    guidance: Path | None
    archive: Path
    races: int


@dataclass(frozen=True)
class Stage:
    """Identify a parallel group of experiments or a single distillation."""

    kind: str
    race: RaceSpec | None = None
    round_no: int | None = None
    prior: Path | None = None


@dataclass(frozen=True)
class AuxiliaryRequest:
    job_yaml: Path
    prompt: str
    inputs: dict[str, Path]
    output: str
    timeout_sec: float


@dataclass(frozen=True)
class Response:
    text: str
    experiment: Path


@dataclass(frozen=True)
class OptimizationRequest:
    job_yaml: Path
    strategy: str
    race: RaceSpec


@dataclass(frozen=True)
class HarborJob:
    yaml: Path
    destination: Path
    metadata: dict


@dataclass(frozen=True)
class Trial:
    """Harbor's original directory is temporary. The experiment is permanent."""

    directory: Path | None
    rewards: dict[str, float | int] | None
    status: str
    elapsed_sec: float
    exit_code: int | None = None
    interrupted: bool = False
    trial_id: str | None = None
    agent: str | None = None
    model: str | None = None
    cost_usd: float | None = None
    experiment: Path | None = None
    workspace_valid: bool = False

    def artifact(self, source: str) -> Path:
        if self.directory is None:
            raise ValueError("Trial has no staging directory")
        return self.directory / "artifacts" / source.lstrip("/")
