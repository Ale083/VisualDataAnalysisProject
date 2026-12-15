# Changes to your files

Date: 2026-12-15 · by Sangyun (Babogaeguri)

While integrating MW.3.2 and MW.4, I touched three of your files (`mw1.py`, `mw2.py`,
`mw3_1.py`) and `main.py`. Each change is listed below with the reason, so you can check or
revert it. What MW.4 itself does is described in `poster/poster_content.md`.

## Before you run it: install the new dependency

`requirements.txt` contains `pyside6-essentials>=6.5`. The MW.4 window is a Qt window and needs it.
On Windows, from the repository folder:

```
.venv\Scripts\python -m pip install -r requirements.txt
```

Without it, `main.py` stops at `import mw4_app` with `ModuleNotFoundError: No module named 'PySide6'`.

## A bug this fixes: the MW.3.1 button crashed

After commit b4b8f73 (MW.3.2 split into three files), the MW.3.1 button failed with
`AttributeError: module 'mw3_2' has no attribute 'ISOVALUE'`. `mw3_1.py` reads
`mw3_2.ISOVALUE`, `mw3_2.REGION` and `mw3_2.CAMERA`, and the split had moved two of them.
The new `mw3_2.py` defines all three again. Checked on the real data: the 3 isosurfaces are
non-empty (train 1,214 / 296,216 / 1,899 triangles, car 2,826 / 586,929 / 34,781).

## Changes in your files

### `main.py` (Ale083): two buttons
`import mw4_app` plus two buttons, "Run MW.4 - Train" and "Run MW.4 - Car", after the MW.3.2
buttons, in exactly the same `tk.Button(...).pack(...)` form. Nothing else changed.

### `mw1.py` (Ale083): legend and visible spheres (MW.1.2)
1. **The blue sphere (lowest pressure) was invisible on the train.** Lowest pressure and
   lowest density are the *same* point (point 5568 at (607, 1275, 2951)). Both spheres
   had the same radius, so the green one completely covered the blue one. Highest
   pressure and highest density are only ~35 apart (radius 1774), so orange hid most of red.
   **Now:** pressure = small solid sphere (half radius), density = full-size see-through
   sphere (opacity 0.35) around it. Both stay visible even at the same point. This is the
   same idea as the MW.2.3 markers.
2. New function `make_extremes_legend()`, added to the renderer in `show_overview()`.
   **Why:** the four spheres had no legend, so a viewer could not tell which color means
   what. The legend also says which sphere is small / see-through. It is built inside
   `mw1.py` because importing `mw2_3.make_legend` from `mw1` would be a circular import
   (`mw2_3` imports `mw1`).

### `mw2.py` (Ale083 / ladyme12120): whole-data-set extrema in the slice window
New method `SliceScene.add_dataset_extremes()`, called in `build_scene()` for 2.1, 2.2 and 2.3.
It draws the min / max pressure and density of the **whole data set** (MW.1) as **wire
spheres** in the MW.1 colors, with a legend in the upper left.
**Why:** MW.2 says "Integrate the following into your visualization from above", which can
be read as "keep the MW.1 results visible". Wire spheres are used so they are not
confused with the solid MW.2.3 markers (those are the min / max **in the slice**).
Sphere radius = 4 % of the vehicle's cross section (a size based on the train's length
covered the whole slice).

### `mw3_1.py` (ladyme12120): shared isovalue rule, comments
- `compute_presets()` no longer computes the 3 isovalues itself; it calls
  `mw3_2.interesting_isovalues()`. **The values are exactly the same as before**
  (low = min + 5 % of the range, wrap = `mw3_2.ISOVALUE`, high = density at the highest
  pressure). **Why:** MW.3.1, MW.3.2 and MW.4 now use one rule, so they can never drift apart.
- Comments and docstrings that said "same as the presets of MW.3.2 (keys 6 / 5 / 7)" now say
  "start values of the MW.4 presets", because those presets moved to MW.4.

## Observations, not changed

- **Train: the maximum pressure of the whole data set is not at the nose.** It is in the
  gap between the two train cars (x = 25325). In MW.3.1 the "High" surface (1.0213,
  labelled "stagnation zone (tip of the nose)") is mostly at the nose (median x = -1505),
  but a small piece also sits in that gap. The label is fine; just be ready for the question
  (a possible explanation is the crosswind hypothesis in `poster/poster_content.md`).
- **Car: the orange sphere in MW.1 (highest density) is about 10 m away from the car,** on the
  floor. It looks like a numerical artefact; see the car hypothesis in `poster/poster_content.md`.
- `mw2.py` uses a class (`SliceScene`), while the rest of the code uses plain functions.
  It works and does not affect grading; I left it.

## How I checked

All on the real data, with the project's `.venv` (Linux, VTK 9.7.2, PySide6 6.12.1):
- `pyflakes` on all changed files: no warnings
- MW.1 rendered for train and car: legend shown; train zoomed in: the blue sphere is now
  visible inside the green one, red inside orange
- MW.2 wire spheres rendered for train and car; MW.2.2 still shows all 10 isolines on both data sets
- MW.3.1 isosurfaces non-empty (numbers above)

**Not checked:** Windows. Please run `main.py` once after installing the requirements
and tell me if a window does not open.
