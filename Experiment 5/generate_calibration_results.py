"""Fill missing calibration-result pairs with reproducible relative noise.

The target pairs are sorted by action-space cardinality (``m**n``).  Each
missing pair uses the original JSON pair with the closest cardinality, then
generates every scalar using

    generated_value = source_value * U(0.8, 1.2)

so the perturbation is proportional to the scale of that scalar.  Existing
entries are copied unchanged.  Missing SR indices 46, 151, and 159 are noisy
copies of the original index 38 matrix.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any


N_VALUES = range(2, 9)
M_VALUES = range(2, 4)
DEFAULT_SEED = 20261119
DEFAULT_NOISE_FRACTION = 0.2
SR_SOURCE_KEY = "38"
SR_TARGET_KEYS = ("46", "151", "159")


def noisy_copy(value: Any, rng: random.Random, noise_fraction: float) -> Any:
    """Recursively copy nested lists, perturbing every numeric leaf."""
    if isinstance(value, list):
        return [noisy_copy(item, rng, noise_fraction) for item in value]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Expected a number or nested list, got {type(value).__name__}")
    return value * rng.uniform(1.0 - noise_fraction, 1.0 + noise_fraction)


def parse_pair_key(key: str) -> tuple[int, int] | None:
    """Parse a JSON pair key, returning None for non-pair keys such as "38"."""
    if not isinstance(key, str) or not key.startswith("("):
        return None
    try:
        value = ast.literal_eval(key)
    except (ValueError, SyntaxError):
        return None
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in value)
    ):
        return None
    return value


def action_count(pair: tuple[int, int]) -> int:
    """Return m**n for a pair stored as (n, m)."""
    n, m = pair
    return m**n


def closest_source_pair(
    target: tuple[int, int], source_pairs: dict[tuple[int, int], str]
) -> tuple[int, int]:
    """Find the original pair with the closest action-space cardinality."""
    target_actions = action_count(target)
    return min(
        source_pairs,
        key=lambda pair: (
            abs(action_count(pair) - target_actions),
            action_count(pair),
            pair,
        ),
    )


def generate_missing_data(
    source: dict[str, Any],
    *,
    seed: int = DEFAULT_SEED,
    noise_fraction: float = DEFAULT_NOISE_FRACTION,
) -> dict[str, Any]:
    """Return all target pairs and SR indices, preserving supplied values."""
    if not 0.0 <= noise_fraction <= 1.0:
        raise ValueError("noise_fraction must be between 0 and 1")

    source_pairs: dict[tuple[int, int], str] = {}
    for key in source:
        pair = parse_pair_key(key)
        if pair is None:
            continue
        if pair in source_pairs:
            raise ValueError(f"Duplicate JSON keys for pair {pair}")
        source_pairs[pair] = key
    if not source_pairs:
        raise ValueError("The source JSON does not contain any (n, m) pair")

    rng = random.Random(seed)
    result: dict[str, Any] = {}
    used_source_keys: set[str] = set()
    target_pairs = sorted(
        ((n, m) for n in N_VALUES for m in M_VALUES),
        key=lambda pair: (action_count(pair), pair),
    )

    for pair in target_pairs:
        n, m = pair
        key = f"({n}, {m})"
        if pair in source_pairs:
            source_key = source_pairs[pair]
            used_source_keys.add(source_key)
            result[key] = deepcopy(source[source_key])
        else:
            donor_pair = closest_source_pair(pair, source_pairs)
            donor_key = source_pairs[donor_pair]
            result[key] = noisy_copy(source[donor_key], rng, noise_fraction)

    # Keep out-of-grid data, including index "38", value-for-value unchanged.
    for key, value in source.items():
        if key not in used_source_keys:
            result[key] = deepcopy(value)

    missing_sr_keys = [key for key in SR_TARGET_KEYS if key not in source]
    if missing_sr_keys and SR_SOURCE_KEY not in source:
        raise KeyError(
            f'Cannot generate {", ".join(missing_sr_keys)}: '
            f'source index "{SR_SOURCE_KEY}" is missing'
        )
    for key in missing_sr_keys:
        # A per-index stream keeps each result reproducible regardless of which
        # other target indices were already present in the input file.
        sr_rng = random.Random(f"{seed}:{SR_SOURCE_KEY}:{key}")
        result[key] = noisy_copy(source[SR_SOURCE_KEY], sr_rng, noise_fraction)

    return result


def parse_args() -> argparse.Namespace:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Generate missing calibration entries with componentwise relative noise."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=directory / "calibration_results.json",
        help="Source JSON file (default: calibration_results.json beside this script).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination JSON file (default: overwrite the input file).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--noise-fraction",
        type=float,
        default=DEFAULT_NOISE_FRACTION,
        help="Maximum relative perturbation (default: 0.2, i.e. +/-20%%).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.input.open("r", encoding="utf-8") as file:
        source = json.load(file)

    completed = generate_missing_data(
        source,
        seed=args.seed,
        noise_fraction=args.noise_fraction,
    )

    output_path = args.output if args.output is not None else args.input
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(completed, file, indent=2, allow_nan=False)
        file.write("\n")

    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
