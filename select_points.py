from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from common import (
    Program2D,
    backward_input_constraints,
    filter_input_feasible,
    load_programs,
    nearest_boundary_distance,
    save_json,
)


def boundary_biased_diverse_sampling(
    feasible_points: np.ndarray,
    M: np.ndarray,
    q: np.ndarray,
    k: int,
    beta: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(feasible_points) == 0:
        return np.empty((0, 2), dtype=float)

    base_d = nearest_boundary_distance(feasible_points, M, q)
    selected_indices = []
    available = np.arange(len(feasible_points))
    sigma2 = max(sigma * sigma, 1e-12)

    for _ in range(min(k, len(feasible_points))):
        candidates = feasible_points[available]
        d = base_d[available]
        weights = np.exp(-beta * d)

        if selected_indices:
            selected_pts = feasible_points[np.array(selected_indices)]
            diff = candidates[:, None, :] - selected_pts[None, :, :]
            sqdist = np.sum(diff * diff, axis=2)
            diversity = np.prod(1.0 - np.exp(-sqdist / sigma2), axis=1)
            weights *= diversity

        total = float(weights.sum())
        if total <= 0:
            break

        probs = weights / total
        local_idx = int(rng.choice(len(available), p=probs))
        global_idx = int(available[local_idx])
        selected_indices.append(global_idx)
        available = np.delete(available, local_idx)

    return feasible_points[np.array(selected_indices, dtype=int)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Module 2: select 10 points for each program using boundary-biased diverse sampling."
    )
    parser.add_argument("--seed", type=int, default=283, help="Random seed for the sampling stage.")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--data-dir", type=str, default="evaluation_outputs")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    points = np.load(data_dir / "input_points.npy")
    programs = load_programs(data_dir / "programs.json")
    rng = np.random.default_rng(args.seed)

    selections: List[Dict] = []

    for pid, program in enumerate(programs):
        constraints = backward_input_constraints(program)
        feasible_inputs = filter_input_feasible(points, constraints)

        selected = boundary_biased_diverse_sampling(
            feasible_points=feasible_inputs,
            M=constraints.M,
            q=constraints.q,
            k=args.k,
            beta=args.beta,
            sigma=args.sigma,
            rng=rng,
        )

        selections.append(
            {
                "program_id": pid,
                "num_input_feasible": int(len(feasible_inputs)),
                "selected_points": selected.tolist(),
                "constraints": constraints.to_serializable(),
            }
        )

    save_json(
        {
            "seed": args.seed,
            "k": args.k,
            "beta": args.beta,
            "sigma": args.sigma,
            "selections": selections,
        },
        data_dir / "selected_points.json",
    )
    print(f"Saved selected points to: {(data_dir / 'selected_points.json').resolve()}")


if __name__ == "__main__":
    main()
