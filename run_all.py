from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd: Path) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Module 4: end-to-end runner for the full evaluation pipeline."
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-points", type=int, default=1000)
    parser.add_argument("--num-programs", type=int, default=100)
    parser.add_argument("--guard-rows", type=int, default=4)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--low", type=float, default=-10.0)
    parser.add_argument("--high", type=float, default=10.0)
    parser.add_argument("--out-dir", type=str, default="evaluation_outputs")
    args = parser.parse_args()

    cwd = Path(__file__).resolve().parent
    py = sys.executable

    run(
        [
            py,
            "generate_data.py",
            "--seed", str(args.seed),
            "--num-points", str(args.num_points),
            "--num-programs", str(args.num_programs),
            "--guard-rows", str(args.guard_rows),
            "--low", str(args.low),
            "--high", str(args.high),
            "--out-dir", args.out_dir,
        ],
        cwd,
    )

    run(
        [
            py,
            "select_points.py",
            "--seed", str(args.seed),
            "--k", str(args.k),
            "--beta", str(args.beta),
            "--sigma", str(args.sigma),
            "--data-dir", args.out_dir,
        ],
        cwd,
    )

    run(
        [
            py,
            "compute_area_gap.py",
            "--data-dir", args.out_dir,
        ],
        cwd,
    )

    print("Full pipeline finished.")


if __name__ == "__main__":
    main()
