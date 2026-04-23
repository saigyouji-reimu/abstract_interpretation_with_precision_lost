# Modular evaluation pipeline

## Files

* `generate\_data.py`

  * Module 1
  * Generate 1000 input points and 100 random programs, then save them.
  * The main tunable parameter at the beginning is `--seed`.
* `select\_points.py`

  * Module 2
  * For each program, compute the backward input feasible set and select 10 points
using the boundary-biased diverse sampling algorithm.
* `compute\_area\_gap.py`

  * Module 3
  * Run both the full 1000 points and the selected 10 points through each program,
then compute the convex-hull area gap in the 2D output plane.
* `run\_all.py`

  * Module 4
  * Run the full pipeline end-to-end.
* `common.py`

  * Shared data structures and geometry/program utilities.

## Typical usage

### 1\. Generate points and programs

python generate\_data.py --seed 2026

### 2\. Select 10 points for each program

python select\_points.py --seed 2026 --k 10 --beta 1.0 --sigma 1.0

### 3\. Compute area gaps

python compute\_area\_gap.py

### 4\. Run everything end-to-end

python run\_all.py --seed 2026 --k 10 --beta 1.0 --sigma 1.0

### 5\. Hull vs Box abstract-domain area comparison

python run\_hull\_box\_experiment.py --data-dir evaluation\_outputs

Outputs:
- `hull_box_area_results.csv`: per-program metrics for hull-input path (method 1) and box-input path (method 2)
- `hull_box_area_summary.json`:
  - deterministic input metrics (`input_hull_area`, `input_box_area`, `input_abs_area_gap`)
  - output statistics across programs (`method1_output_hull_area_*`, `method2_output_hull_area_*`, `output_abs_area_gap_*`)


