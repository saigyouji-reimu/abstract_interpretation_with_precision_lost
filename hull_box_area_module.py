from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from common import Program2D, affine, convex_hull, load_programs, polygon_area, save_csv, save_json


@dataclass
class AreaComparisonResult:
    program_id: int
    method1_output_hull_area: float
    method2_output_hull_area: float
    output_abs_area_gap: float

    def to_dict(self) -> Dict:
        return {
            "program_id": self.program_id,
            "method1_output_hull_area": self.method1_output_hull_area,
            "method2_output_hull_area": self.method2_output_hull_area,
            "output_abs_area_gap": self.output_abs_area_gap,
        }


def hull_area(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    return float(polygon_area(convex_hull(pts)))


def box_polygon(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=float)
    xmin, ymin = np.min(pts, axis=0)
    xmax, ymax = np.max(pts, axis=0)
    return np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=float)


def _segment_halfspace_intersection(s: np.ndarray, e: np.ndarray, m: np.ndarray, q: float) -> np.ndarray:
    direction = e - s
    denom = float(np.dot(m, direction))
    if abs(denom) < 1e-12:
        return s.copy()
    t = (q - float(np.dot(m, s))) / denom
    t = min(1.0, max(0.0, t))
    return s + t * direction


def clip_polygon_with_halfspace(poly: np.ndarray, m: np.ndarray, q: float, eps: float = 1e-12) -> np.ndarray:
    poly = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(poly) == 0:
        return np.empty((0, 2), dtype=float)

    out: List[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        s = poly[i]
        e = poly[(i + 1) % n]
        s_in = float(np.dot(m, s)) >= (q - eps)
        e_in = float(np.dot(m, e)) >= (q - eps)

        if s_in and e_in:
            out.append(e)
        elif s_in and (not e_in):
            out.append(_segment_halfspace_intersection(s, e, m, q))
        elif (not s_in) and e_in:
            out.append(_segment_halfspace_intersection(s, e, m, q))
            out.append(e)

    if not out:
        return np.empty((0, 2), dtype=float)

    return convex_hull(np.asarray(out, dtype=float).reshape(-1, 2))


def apply_guard_convexify(poly: np.ndarray, C: np.ndarray, d: np.ndarray) -> np.ndarray:
    curr = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(curr) == 0:
        return curr

    for m, q in zip(C, d):
        curr = clip_polygon_with_halfspace(curr, np.asarray(m, dtype=float), float(q))
        if len(curr) == 0:
            return curr
        curr = convex_hull(curr)

    return curr


def forward_convex_pipeline(poly: np.ndarray, program: Program2D) -> np.ndarray:
    curr = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(curr) == 0:
        return curr

    curr = convex_hull(affine(curr, program.A1, program.b1))
    curr = apply_guard_convexify(curr, program.C1, program.d1)
    if len(curr) == 0:
        return curr

    curr = convex_hull(affine(curr, program.A2, program.b2))
    curr = apply_guard_convexify(curr, program.C2, program.d2)
    if len(curr) == 0:
        return curr

    return convex_hull(curr)


def build_input_context(input_points: np.ndarray) -> Dict:
    input_hull_poly = convex_hull(np.asarray(input_points, dtype=float).reshape(-1, 2))
    input_box_poly = box_polygon(input_points)
    input_hull_area = hull_area(input_hull_poly)
    input_box_area = hull_area(input_box_poly)
    input_abs_area_gap = float(abs(input_box_area - input_hull_area))

    return {
        "input_hull_poly": input_hull_poly,
        "input_box_poly": input_box_poly,
        "input_hull_area": float(input_hull_area),
        "input_box_area": float(input_box_area),
        "input_abs_area_gap": input_abs_area_gap,
    }


def compare_program(
    program_id: int,
    input_hull_poly: np.ndarray,
    input_box_poly: np.ndarray,
    program: Program2D,
) -> AreaComparisonResult:
    method1_output_poly = forward_convex_pipeline(input_hull_poly, program)
    method1_output_area = hull_area(method1_output_poly)

    method2_output_poly = forward_convex_pipeline(input_box_poly, program)
    method2_output_area = hull_area(method2_output_poly)
    output_abs_area_gap = float(abs(method2_output_area - method1_output_area))

    return AreaComparisonResult(
        program_id=program_id,
        method1_output_hull_area=float(method1_output_area),
        method2_output_hull_area=float(method2_output_area),
        output_abs_area_gap=output_abs_area_gap,
    )


def run_experiment(input_points: np.ndarray, programs: List[Program2D]) -> Dict:
    input_context = build_input_context(input_points)
    rows: List[Dict] = []
    for program_id, program in enumerate(programs):
        result = compare_program(
            program_id=program_id,
            input_hull_poly=input_context["input_hull_poly"],
            input_box_poly=input_context["input_box_poly"],
            program=program,
        )
        rows.append(result.to_dict())
    return {"input_context": input_context, "rows": rows}


def summarize(input_context: Dict, rows: List[Dict]) -> Dict:
    if not rows:
        return {}

    numeric_keys = [
        "method1_output_hull_area",
        "method2_output_hull_area",
        "output_abs_area_gap",
    ]

    summary: Dict = {
        "num_programs": len(rows),
        "input_hull_area": float(input_context["input_hull_area"]),
        "input_box_area": float(input_context["input_box_area"]),
        "input_abs_area_gap": float(input_context["input_abs_area_gap"]),
    }
    for key in numeric_keys:
        vals = np.asarray([float(r[key]) for r in rows], dtype=float)
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"] = float(np.std(vals))
        summary[f"{key}_min"] = float(np.min(vals))
        summary[f"{key}_max"] = float(np.max(vals))

    return summary


def run_experiment_from_files(
    data_dir: str = "evaluation_outputs",
    out_csv: str = "hull_box_area_results.csv",
    out_summary_json: str = "hull_box_area_summary.json",
) -> Dict:
    dir_path = Path(data_dir)
    points = np.load(dir_path / "input_points.npy")
    programs = load_programs(dir_path / "programs.json")

    experiment = run_experiment(points, programs)
    rows = experiment["rows"]
    summary = summarize(experiment["input_context"], rows)

    save_csv(rows, dir_path / out_csv)
    save_json(summary, dir_path / out_summary_json)

    return {
        "rows": len(rows),
        "csv_path": str((dir_path / out_csv).resolve()),
        "summary_path": str((dir_path / out_summary_json).resolve()),
    }