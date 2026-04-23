from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np

from common import Program2D, save_json


def generate_input_points(num_points: int, low: float, high: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, size=(num_points, 2))


def generate_random_programs(
    num_programs: int,
    guard_rows: int,
    low: float,
    high: float,
    seed: int,
) -> List[Program2D]:
    rng = np.random.default_rng(seed)
    programs = []
    for _ in range(num_programs):
        programs.append(
            Program2D(
                A1=rng.uniform(low, high, size=(2, 2)),
                b1=rng.uniform(low, high, size=(2,)),
                A2=rng.uniform(low, high, size=(2, 2)),
                b2=rng.uniform(low, high, size=(2,)),
                C1=rng.uniform(low, high, size=(guard_rows, 2)),
                d1=rng.uniform(low, high, size=(guard_rows,)),
                C2=rng.uniform(low, high, size=(guard_rows, 2)),
                d2=rng.uniform(low, high, size=(guard_rows,)),
            )
        )
    return programs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Module 1: generate 1000 input points and 100 random programs, then store them."
    )
    parser.add_argument("--seed", type=int, default=283, help="Random seed used for both points and programs.")
    parser.add_argument("--num-points", type=int, default=1000)
    parser.add_argument("--num-programs", type=int, default=100)
    parser.add_argument("--guard-rows", type=int, default=1, help="Number of inequalities in each guard.")
    parser.add_argument("--low", type=float, default=-10.0)
    parser.add_argument("--high", type=float, default=10.0)
    parser.add_argument("--out-dir", type=str, default="evaluation_outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    points = generate_input_points(args.num_points, args.low, args.high, args.seed)
    np.save(out_dir / "input_points.npy", points)

    programs = generate_random_programs(
        num_programs=args.num_programs,
        guard_rows=args.guard_rows,
        low=args.low,
        high=args.high,
        seed=args.seed,
    )
    save_json([p.to_serializable() for p in programs], out_dir / "programs.json")

    meta = {
        "seed": args.seed,
        "num_points": args.num_points,
        "num_programs": args.num_programs,
        "guard_rows": args.guard_rows,
        "range": [args.low, args.high],
    }
    save_json(meta, out_dir / "generation_meta.json")
    print(f"Saved points and programs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
