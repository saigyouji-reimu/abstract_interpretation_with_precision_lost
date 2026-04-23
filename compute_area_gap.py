from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from common import convex_hull_area, load_programs, run_program, save_csv, save_json


def summarize_results(results: List[Dict]) -> Dict:
    if not results:
        return {}
    keys = [
        "num_input_feasible",
        "num_selected_inputs",
        "num_full_survivors",
        "num_selected_survivors",
        "full_output_hull_area",
        "selected_output_hull_area",
        "area_gap_signed",
        "area_gap_abs",
        "area_reduce_ratio",
    ]
    summary = {"num_programs": len(results)}
    for key in keys:
        vals = np.array([float(r[key]) for r in results], dtype=float)
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"] = float(np.std(vals))
        summary[f"{key}_min"] = float(np.min(vals))
        summary[f"{key}_max"] = float(np.max(vals))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Module 3: compute output convex-hull area gaps between 1000 points and selected 10 points."
    )
    parser.add_argument("--data-dir", type=str, default="evaluation_outputs")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    full_inputs = np.load(data_dir / "input_points.npy")
    programs = load_programs(data_dir / "programs.json")
    selected_payload = json.loads((data_dir / "selected_points.json").read_text(encoding="utf-8"))

    results: List[Dict] = []

    print("program_id\tfeasible_points\tarea_gap_signed")

    for item in selected_payload["selections"]:
        pid = int(item["program_id"])
        num_input_feasible = int(item["num_input_feasible"])

        # 关键修复：确保空列表也变成 shape (0, 2)
        selected_inputs = np.asarray(item["selected_points"], dtype=float).reshape(-1, 2)

        program = programs[pid]

        full_outputs = run_program(full_inputs, program)
        selected_outputs = run_program(selected_inputs, program)

        full_area = convex_hull_area(full_outputs)
        selected_area = convex_hull_area(selected_outputs)

        area_gap_signed = float(full_area - selected_area)
        area_gap_abs = float(abs(area_gap_signed))
        if full_area == 0.0:
            area_reduce_ratio = 0.0
        else:
            area_reduce_ratio = area_gap_abs / full_area

        result = {
            "program_id": pid,
            "num_input_feasible": num_input_feasible,
            "num_selected_inputs": int(len(selected_inputs)),
            "num_full_survivors": int(len(full_outputs)),
            "num_selected_survivors": int(len(selected_outputs)),
            "full_output_hull_area": float(full_area),
            "selected_output_hull_area": float(selected_area),
            "area_gap_signed": area_gap_signed,
            "area_gap_abs": area_gap_abs,
            "area_reduce_ratio": area_reduce_ratio,
        }
        results.append(result)

        # 直接打印：程序id feasible points数量 面积差
        print(f"{pid}\t{num_input_feasible}\t{area_gap_signed}\t{area_reduce_ratio}")

    save_csv(results, data_dir / "results.csv")
    summary = summarize_results(results)
    save_json(summary, data_dir / "summary.json")

    print(f"\nMean area_reduce_ratio: {summary['area_reduce_ratio_mean']}")
    print(f"\nSaved results to: {(data_dir / 'results.csv').resolve()}")
    print(f"Saved summary to: {(data_dir / 'summary.json').resolve()}")


if __name__ == "__main__":
    main()