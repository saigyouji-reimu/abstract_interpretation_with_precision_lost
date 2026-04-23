from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np


@dataclass
class Program2D:
    A1: np.ndarray
    b1: np.ndarray
    A2: np.ndarray
    b2: np.ndarray
    C1: np.ndarray
    d1: np.ndarray
    C2: np.ndarray
    d2: np.ndarray

    def to_serializable(self) -> Dict:
        return {
            "A1": self.A1.tolist(),
            "b1": self.b1.tolist(),
            "A2": self.A2.tolist(),
            "b2": self.b2.tolist(),
            "C1": self.C1.tolist(),
            "d1": self.d1.tolist(),
            "C2": self.C2.tolist(),
            "d2": self.d2.tolist(),
        }

    @staticmethod
    def from_serializable(obj: Dict) -> "Program2D":
        return Program2D(
            A1=np.asarray(obj["A1"], dtype=float),
            b1=np.asarray(obj["b1"], dtype=float),
            A2=np.asarray(obj["A2"], dtype=float),
            b2=np.asarray(obj["b2"], dtype=float),
            C1=np.asarray(obj["C1"], dtype=float),
            d1=np.asarray(obj["d1"], dtype=float),
            C2=np.asarray(obj["C2"], dtype=float),
            d2=np.asarray(obj["d2"], dtype=float),
        )


@dataclass
class InputFeasibleConstraints:
    M: np.ndarray
    q: np.ndarray

    def to_serializable(self) -> Dict:
        return {"M": self.M.tolist(), "q": self.q.tolist()}


def affine(points: np.ndarray, A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Apply z -> A z + b to a batch of points.
    Robust to empty input: [] will become shape (0, 2).
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return points @ A.T + b


def guard_mask(points: np.ndarray, C: np.ndarray, d: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    lhs = points @ C.T
    return np.all(lhs >= (d - eps), axis=1)


def run_program(points: np.ndarray, program: Program2D) -> np.ndarray:
    """
    Execute P = G2 o T2 o G1 o T1.
    Return final surviving output points after the second guard.
    Robust to empty input.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return np.empty((0, 2), dtype=float)

    z1 = affine(points, program.A1, program.b1)
    m1 = guard_mask(z1, program.C1, program.d1)
    z1 = z1[m1]
    if len(z1) == 0:
        return np.empty((0, 2), dtype=float)

    z2 = affine(z1, program.A2, program.b2)
    m2 = guard_mask(z2, program.C2, program.d2)
    return z2[m2]


def backward_input_constraints(program: Program2D) -> InputFeasibleConstraints:
    M1 = program.C1 @ program.A1
    q1 = program.d1 - program.C1 @ program.b1

    M2 = program.C2 @ program.A2 @ program.A1
    q2 = program.d2 - program.C2 @ (program.A2 @ program.b1) - program.C2 @ program.b2

    return InputFeasibleConstraints(
        M=np.vstack([M1, M2]),
        q=np.concatenate([q1, q2]),
    )


def filter_input_feasible(points: np.ndarray, constraints: InputFeasibleConstraints, eps: float = 1e-12) -> np.ndarray:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    lhs = points @ constraints.M.T
    mask = np.all(lhs >= (constraints.q - eps), axis=1)
    return points[mask]


def nearest_boundary_distance(points: np.ndarray, M: np.ndarray, q: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    row_norms = np.linalg.norm(M, axis=1)
    row_norms = np.maximum(row_norms, 1e-12)
    slacks = (points @ M.T) - q
    dists = slacks / row_norms
    return np.min(dists, axis=1)


def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def convex_hull(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) <= 1:
        return pts.copy()

    pts = np.unique(pts, axis=0)
    if len(pts) <= 1:
        return pts.copy()

    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return np.array(lower[:-1] + upper[:-1], dtype=float)


def polygon_area(poly: np.ndarray) -> float:
    poly = np.asarray(poly, dtype=float).reshape(-1, 2)
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def convex_hull_area(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    return polygon_area(convex_hull(pts))


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_programs(path: Path) -> List[Program2D]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [Program2D.from_serializable(x) for x in raw]


def save_csv(rows: List[Dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)