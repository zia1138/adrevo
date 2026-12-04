"""Deterministically prepare reusable inputs for the local k-mer experiment."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

K = 21
FLANK = 20
REFERENCE_LENGTH = 4096
RATES = (0.01, 0.03, 0.05)
BASES = "ACGT"
REQUIRED = {
    "manifest.json", "sequences.txt", "pairs.json", "neighborhoods.txt",
    "neighborhood_index.json", "fixtures.txt", "fixtures.json",
}


def draw_base(rng: random.Random, probabilities: tuple[float, ...]) -> str:
    draw, cumulative = rng.random(), 0.0
    for base, probability in zip(BASES, probabilities, strict=True):
        cumulative += probability
        if draw < cumulative:
            return base
    raise AssertionError("random draw outside categorical distribution")


def generate_reference(c: int, r: int, length: int = REFERENCE_LENGTH) -> str:
    rng = random.Random(100000 + 1000 * c + r)
    if c < 2:
        probabilities = (0.25,) * 4 if c == 0 else (0.4, 0.1, 0.1, 0.4)
        return "".join(draw_base(rng, probabilities) for _ in range(length))
    sequence = [draw_base(rng, (0.25,) * 4)]
    for _ in range(1, length):
        if rng.random() < 0.7:
            sequence.append(sequence[-1])
        else:
            sequence.append(draw_base(rng, (0.25,) * 4))
    return "".join(sequence)


def mutate(reference: str, c: int, r: int, t: int) -> tuple[str, list[int]]:
    rng = random.Random(200000 + 10000 * c + 100 * r + t)
    rate = RATES[t]
    descendant: list[str] = []
    mapping: list[int] = []
    for original in reference:
        draw = rng.random()
        if draw < 1 - rate:  # copy
            mapping.append(len(descendant)); descendant.append(original)
        elif draw < 1 - 0.2 * rate:  # substitution
            choices = BASES.replace(original, "")
            replacement = choices[min(int(rng.random() * 3), 2)]
            mapping.append(len(descendant)); descendant.append(replacement)
        elif draw < 1 - 0.1 * rate:  # deletion
            mapping.append(-1)
        else:  # copy plus insertion
            mapping.append(len(descendant)); descendant.append(original)
            descendant.append(draw_base(rng, (0.25,) * 4))
    return "".join(descendant), mapping


def make_fixtures() -> tuple[list[str], list[dict]]:
    b = "ACGT" * 24
    fixtures: list[tuple[str, str, list[int], str]] = []
    fixtures.append((b, b, list(range(96)), "identical"))
    sub = b[:40] + "C" + b[41:]
    fixtures.append((b, sub, list(range(96)), "substitution"))
    ins = b[:41] + "G" + b[41:]
    fixtures.append((b, ins, [i if i <= 40 else i + 1 for i in range(96)], "insertion"))
    dele = b[:40] + b[41:]
    fixtures.append((b, dele, [i if i < 40 else -1 if i == 40 else i - 1 for i in range(96)], "deletion"))
    w = "ACGTTGCAACGTAGCTTACGA"
    repeat = w + "G" * 21 + w
    fixtures.append((repeat, repeat, list(range(len(repeat))), "repeat"))
    lines: list[str] = []
    records: list[dict] = []
    for name_index, (x, y, mapping, name) in enumerate(fixtures):
        x_line = len(lines); lines.extend((x, y))
        # Expected values are fixed for selecting every complete occurrence.
        from metrics import fixture_oracle
        sx, sy = set(range(len(x) - 20)), set(range(len(y) - 20))
        anchors, covered = fixture_oracle(x, y, mapping, sx, sy)
        records.append({"name": name, "x_line": x_line, "y_line": x_line + 1,
                        "map": mapping, "all_starts_expected_anchors": anchors,
                        "all_starts_expected_covered": covered})
    return lines, records


def _neighborhood(sequence: str, start: int) -> tuple[str, int]:
    padded = "#" * FLANK + sequence + "#" * FLANK
    raw = padded[start : start + K + 2 * FLANK]
    left_removed = len(raw) - len(raw.lstrip("#"))
    return raw.strip("#"), FLANK - left_removed


def validate_maps(sequences: list[str], pairs: list[dict]) -> None:
    if len(sequences) != 576 or len(pairs) != 288:
        raise ValueError("wrong sequence or pair count")
    cells: dict[tuple[int, int], int] = {}
    references: set[str] = set()
    for pair_index, pair in enumerate(pairs):
        x, y, mapping = sequences[pair["x_line"]], sequences[pair["y_line"]], pair["map"]
        expected_c, remainder = divmod(pair_index, 96)
        expected_r, expected_t = divmod(remainder, 3)
        if (pair["c"], pair["r"], pair["t"]) != (expected_c, expected_r, expected_t):
            raise ValueError("pair ordering is invalid")
        if pair["x_line"] != 2 * pair_index or pair["y_line"] != 2 * pair_index + 1:
            raise ValueError("sequence line indices are invalid")
        if set(x + y) - set(BASES):
            raise ValueError("sequence contains a non-DNA symbol")
        expected_x = generate_reference(pair["c"], pair["r"])
        expected_y, expected_map = mutate(expected_x, pair["c"], pair["r"], pair["t"])
        if x != expected_x or y != expected_y or mapping != expected_map:
            raise ValueError("sequence/map does not match the deterministic event generator")
        references.add(x); cells[(pair["c"], pair["t"])] = cells.get((pair["c"], pair["t"]), 0) + 1
        if len(x) != REFERENCE_LENGTH or len(mapping) != len(x) or pair["H"] != sum(v >= 0 for v in mapping):
            raise ValueError("invalid reference/map length or H")
        last = -1
        for i, value in enumerate(mapping):
            if value < 0:
                continue
            if value >= len(y) or value <= last:
                raise ValueError("map is not strictly increasing and in range")
            if i + 1 < len(mapping) and mapping[i + 1] >= 0 and mapping[i + 1] - value not in (1, 2):
                raise ValueError("map event step is inconsistent")
            last = value
    if len(references) != 96 or set(cells.values()) != {32} or len(cells) != 9:
        raise ValueError("reference identities or cell counts are invalid")


def validate_prepared(data_dir: Path, deep: bool = True) -> dict:
    missing = REQUIRED - {p.name for p in data_dir.iterdir()} if data_dir.is_dir() else REQUIRED
    if missing:
        raise ValueError(f"incomplete prepared data; remove {data_dir} and regenerate (missing {sorted(missing)})")
    manifest = json.loads((data_dir / "manifest.json").read_text())
    sequences = (data_dir / "sequences.txt").read_text().splitlines()
    pairs = json.loads((data_dir / "pairs.json").read_text())
    validate_maps(sequences, pairs)
    if manifest["sequence_count"] != 576 or manifest["pair_count"] != 288:
        raise ValueError("manifest counts disagree")
    if deep:
        index = json.loads((data_dir / "neighborhood_index.json").read_text())
        neighborhoods = (data_dir / "neighborhoods.txt").read_text().splitlines()
        if len(index["sequence_starts"]) != len(sequences):
            raise ValueError("neighborhood sequence count disagrees")
        for line, sequence in enumerate(sequences):
            if len(index["sequence_starts"][line]) != len(sequence) - 20:
                raise ValueError("neighborhood start count disagrees")
            for start, neighborhood_id in enumerate(index["sequence_starts"][line]):
                expected, center = _neighborhood(sequence, start)
                meta = index["neighborhoods"][neighborhood_id]
                if neighborhoods[neighborhood_id] != expected or meta["center"] != center:
                    raise ValueError("neighborhood reconstruction mismatch")
    return manifest


def generate(target: Path) -> None:
    sequences: list[str] = []
    pairs: list[dict] = []
    for c in range(3):
        for r in range(32):
            reference = generate_reference(c, r)
            for t in range(3):
                descendant, mapping = mutate(reference, c, r, t)
                x_line = len(sequences); sequences.extend((reference, descendant))
                pairs.append({"c": c, "r": r, "t": t, "x_line": x_line, "y_line": x_line + 1,
                              "x_length": len(reference), "y_length": len(descendant),
                              "H": sum(v >= 0 for v in mapping), "map": mapping})
    validate_maps(sequences, pairs)
    (target / "sequences.txt").write_text("".join(s + "\n" for s in sequences))
    (target / "pairs.json").write_text(json.dumps(pairs, separators=(",", ":")) + "\n")

    # The padded form is the semantic identity.  (probe, center) uniquely
    # preserves it after boundary '#' symbols are stripped for DNA-only input.
    seen: dict[tuple[str, int], int] = {}
    neighborhoods: list[str] = []
    neighborhood_meta: list[dict] = []
    sequence_starts: list[list[int]] = []
    for sequence in sequences:
        ids: list[int] = []
        for start in range(len(sequence) - 20):
            probe, center = _neighborhood(sequence, start)
            key = (probe, center)
            identifier = seen.get(key)
            if identifier is None:
                identifier = len(neighborhoods); seen[key] = identifier
                neighborhoods.append(probe); neighborhood_meta.append({"center": center})
            ids.append(identifier)
        sequence_starts.append(ids)
    (target / "neighborhoods.txt").write_text("".join(s + "\n" for s in neighborhoods))
    (target / "neighborhood_index.json").write_text(json.dumps(
        {"neighborhoods": neighborhood_meta, "sequence_starts": sequence_starts}, separators=(",", ":")) + "\n")

    fixture_lines, fixture_records = make_fixtures()
    (target / "fixtures.txt").write_text("".join(s + "\n" for s in fixture_lines))
    (target / "fixtures.json").write_text(json.dumps(fixture_records, separators=(",", ":")) + "\n")
    manifest = {
        "schema_version": 1, "k": K, "flank": FLANK, "reference_length": REFERENCE_LENGTH,
        "compositions": ["balanced", "at_rich", "locally_repetitive"], "rates": list(RATES),
        "replicates_per_composition": 32,
        "balanced_probabilities_acgt": [0.25, 0.25, 0.25, 0.25],
        "at_rich_probabilities_acgt": [0.4, 0.1, 0.1, 0.4],
        "repetitive_copy_probability": 0.7,
        "mutation_outcomes": ["copy", "substitution", "deletion", "copy_plus_insertion"],
        "mutation_probability_multipliers": ["1-e", "0.8*e", "0.1*e", "0.1*e"],
        "reference_seed": "100000 + 1000*c + r", "mutation_seed": "200000 + 10000*c + 100*r + t",
        "ordering": "(c,r,t), alternating reference/descendant", "base_order": BASES,
        "sequence_count": len(sequences), "pair_count": len(pairs), "context_count": len(neighborhoods),
        "fixture_pair_count": len(fixture_records),
        "files": sorted(REQUIRED), "generator_python": sys.version,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    validate_prepared(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args(); destination = args.data_dir.resolve()
    if destination.exists():
        validate_prepared(destination)
        print(f"validated and reused {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.prepare-", dir=destination.parent))
    try:
        generate(temporary)
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(f"prepared and validated {destination}")


if __name__ == "__main__":
    main()
