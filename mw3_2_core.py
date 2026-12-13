# MW.3.2 colored isosurface - layer 1 of 3: DATA AND ANALYSIS.
#
# The program is split into three files, each with one job:
#
#   mw3_2_core.py   data + analysis     read the two .vtu files into one grid, find the
#                                       pressure extremes, choose the preset isovalues,
#                                       check an isosurface against criteria A / B
#   mw3_2_scene.py  VTK visualization   the pipeline source -> filter -> mapper -> actor
#                                       -> renderer, the viridis colors, the camera
#   mw3_2.py        user interface      the Qt window and its controls; it only calls
#                                       functions of the two files above
#
# Imports go one way only: main.py -> mw3_2 -> mw3_2_scene, mw3_2 -> mw3_2_core.
# This file draws nothing. It does use VTK filters (vtkContourFilter, vtkThreshold,
# ...), but only to COMPUTE numbers, e.g. how many cells a surface cuts.
#
# Plain functions, no classes (team convention). Results that belong together are
# returned as a dict, e.g. analyze_dataset() -> "analysis".

from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

DATA_DIR = Path(__file__).resolve().parent / "VIS_2026_WS_Data"

DATASET = "train"   # "train" | "car"

FILES = {
    ("train", "pressure"): DATA_DIR / "Train_ICE" / "train_ICE_pressure.vtu",
    ("train", "density"): DATA_DIR / "Train_ICE" / "train_ICE_density.vtu",
    ("car", "pressure"): DATA_DIR / "Car_BMW" / "car_BMW_pressure.vtu",
    ("car", "density"): DATA_DIR / "Car_BMW" / "car_BMW_density.vtu",
}

# Start isovalues, chosen by contouring candidates and comparing the results:
#   train: 0.99 -> a tube that follows the whole train; the nose region is clearly
#                  low pressure. 0.98 gives only fragments, 1.005 a blob at the nose.
#   car:   1.29 -> shows the car body (roof, flanks, wheel arches) plus the wake;
#                  1.27 gives only small fragments, 1.285 mostly floor and wheels.
# Both pass the same check panel (criterion A below): train 95.3% one skin,
# x extent 1.06x the train; car 92.6% one skin, 1.35x the car.
ISOVALUE = {"train": 0.99, "car": 1.29}

# x extent of the vehicle (data units), used by the "wraps the vehicle" check.
# train: body occupies x = 0 .. 44000; car: active flow region x = -872 .. 3091.
VEHICLE_X = {"train": (0.0, 44000.0), "car": (-872.0, 3091.0)}

# Thresholds of the isovalue check panel (chosen for this program, derived from the
# persona questions - NOT given by the lecture). Two kinds of interesting value:
#  A "context": one skin that wraps the vehicle, so the pressure painted on it reads
#    as the pressure around the body / underbody, front to back.
MIN_LARGEST_SHARE = 0.90     # one connected skin: >= 90 % of triangles in the largest piece
MIN_COVERAGE = 0.80          # that piece covers >= 80 % of the vehicle length
MAX_EXTENT_RATIO = 2.0       # ... and is not longer than 2x the vehicle (no far-field sheets)
# The extent is measured between the 1st and 99th percentile of the piece's points,
# not with its bounding box: on the car a few thin strips along the floor (0.8% of
# the points) run to the end of the domain and would make the bounding box 16.7x the car.
EXTENT_PERCENT = 1.0
#  B "feature": the surface marks where the pressure extreme is (persona question
#    "where are the highest and lowest pressure regions?"). Low side when the
#    isovalue is below the ambient density, high side when above.
MAX_EXTREME_DISTANCE = 0.01  # surface passes within 1 % of the vehicle length of the extreme point
MAX_EXTREME_GAP = 0.03       # pressure on it reaches the global extreme within 3 % of the range
#    ... and the feature is resolved by the grid: the isosurface piece at the extreme
#    point cuts through at least this many cells (about 6 x 6 x 6). A piece of a few
#    cells shows one grid point, not a region of high / low pressure.
MIN_FEATURE_CELLS = 200

# Cell count for check B and the low / high presets: the cells around the extreme
# point of the current side that the isosurface cuts through. Only the cells within
# +-ZOOM_HALF x vehicle length of that point are handled, so recounting while the
# isovalue changes takes ~0.01-0.03 s (train and car). (Computed only, not drawn.)
ZOOM_HALF = 0.05


def read_grid(dataset, field):
    '''Read one .vtu file ("pressure" or "density") and return the unstructured grid.'''
    path = FILES[(dataset, field)]
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    grid = reader.GetOutput()
    # VTK does not raise on an unreadable file, it just returns an empty grid.
    if grid.GetNumberOfPoints() == 0:
        raise RuntimeError(f"VTK read 0 points from {path}")
    return grid


def load_density_grid_with_pressure(dataset):
    '''Return the density grid that also carries the pressure array (needed for MW.3.2).'''
    # A contour filter works on ONE grid: it finds the surface from the active
    # scalars (density) and interpolates every other point array onto the surface.
    # Pressure is in a separate file, so we copy its array into the density grid.
    # That is only valid when both grids have the same points in the same order.
    density_grid = read_grid(dataset, "density")
    pressure_grid = read_grid(dataset, "pressure")

    same_count = density_grid.GetNumberOfPoints() == pressure_grid.GetNumberOfPoints()
    density_points = vtk_to_numpy(density_grid.GetPoints().GetData())
    pressure_points = vtk_to_numpy(pressure_grid.GetPoints().GetData())
    if not same_count or not (density_points == pressure_points).all():
        raise RuntimeError("Pressure and density grids do not share the same points")

    density_grid.GetPointData().AddArray(pressure_grid.GetPointData().GetArray("pressure"))
    # The contour filter uses the ACTIVE scalars; make sure that is the density.
    density_grid.GetPointData().SetActiveScalars("density")
    return density_grid


def find_pressure_extremes(grid):
    '''Return location and value of the lowest and highest pressure in the volume (for check B).'''
    pressure = vtk_to_numpy(grid.GetPointData().GetArray("pressure"))
    points = vtk_to_numpy(grid.GetPoints().GetData())
    return {
        "low": (points[pressure.argmin()], float(pressure.min())),
        "high": (points[pressure.argmax()], float(pressure.max())),
        "range": float(pressure.max() - pressure.min()),
    }


def check_lines(checks):
    '''Turn (ok, text) pairs into "[ok] ..." / "[NO] ..." lines.'''
    return [("  [ok] " if ok else "  [NO] ") + text for ok, text in checks]


def measure_surface(surface, dataset, isovalue, density_range, ambient, extremes, piece_cells):
    '''Check an isosurface against criteria A (wraps the vehicle) and B (marks an extreme); return lines, verdict, passed.'''
    # Same rules for train and car; only the vehicle extent (VEHICLE_X) differs.
    inside_range = density_range[0] < isovalue < density_range[1]
    header = "CHECK  density %.4f, ambient %.4f (%+.4f)" % (isovalue, ambient, isovalue - ambient)
    if surface.GetNumberOfPoints() == 0:
        return [header, "empty surface (isovalue outside %.4f .. %.4f?)" % density_range], "FAIL", False

    vehicle_min, vehicle_max = VEHICLE_X[dataset]
    vehicle_length = vehicle_max - vehicle_min

    # --- A: one skin around the vehicle ---
    # Connectivity filter: splits the surface into connected pieces. With
    # ColorRegionsOn every point gets a "RegionId", and GetRegionSizes() returns the
    # number of triangles per piece, so ONE pass gives both the share of the largest
    # piece and its points.
    all_regions = vtk.vtkPolyDataConnectivityFilter()
    all_regions.SetInputData(surface)
    all_regions.SetExtractionModeToAllRegions()
    all_regions.ColorRegionsOn()
    all_regions.Update()
    region_sizes = vtk_to_numpy(all_regions.GetRegionSizes())
    largest_id = int(region_sizes.argmax())
    region_of_point = vtk_to_numpy(all_regions.GetOutput().GetPointData().GetArray("RegionId"))
    region_points = vtk_to_numpy(all_regions.GetOutput().GetPoints().GetData())

    share = region_sizes[largest_id] / surface.GetNumberOfCells()
    largest_x = region_points[region_of_point == largest_id, 0]
    x_min, x_max = np.percentile(largest_x, (EXTENT_PERCENT, 100.0 - EXTENT_PERCENT))
    overlap = max(0.0, min(x_max, vehicle_max) - max(x_min, vehicle_min))
    coverage = overlap / vehicle_length
    extent_ratio = (x_max - x_min) / vehicle_length
    # Lines are kept short (<= ~55 characters) so they fit the control panel.
    checks_a = [
        (inside_range, "in range %.4f .. %.4f" % density_range),
        (share >= MIN_LARGEST_SHARE, "one skin: %.1f%% in largest of %d (>= %.0f%%)"
         % (100 * share, all_regions.GetNumberOfExtractedRegions(), 100 * MIN_LARGEST_SHARE)),
        (coverage >= MIN_COVERAGE, "covers %.0f%% of vehicle length (>= %.0f%%)"
         % (100 * coverage, 100 * MIN_COVERAGE)),
        (extent_ratio <= MAX_EXTENT_RATIO, "x %.0f .. %.0f = %.2fx vehicle (<= %.0fx)"
         % (x_min, x_max, extent_ratio, MAX_EXTENT_RATIO)),
    ]
    passed_a = all(ok for ok, _ in checks_a)

    # --- B: marks the pressure extreme on its side of the ambient density ---
    side = "low" if isovalue < ambient else "high"
    extreme_point, extreme_value = extremes[side]
    surface_points = vtk_to_numpy(surface.GetPoints().GetData())
    surface_pressure = vtk_to_numpy(surface.GetPointData().GetArray("pressure"))
    distance = float(np.sqrt(((surface_points - extreme_point) ** 2).sum(axis=1)).min())
    reached = surface_pressure.min() if side == "low" else surface_pressure.max()
    gap = abs(float(reached) - extreme_value)
    checks_b = [
        (inside_range, "inside range"),
        (distance <= MAX_EXTREME_DISTANCE * vehicle_length,
         "%s-p point at %.1f = %.2f%% of vehicle (<= %.0f%%)"
         % ("min" if side == "low" else "max", distance, 100 * distance / vehicle_length,
            100 * MAX_EXTREME_DISTANCE)),
        (gap <= MAX_EXTREME_GAP * extremes["range"],
         "%s p on it %.6g, global %.6g" % ("min" if side == "low" else "max", reached, extreme_value)
         + "\n       gap %.2f%% of p range (<= %.0f%%)" % (100 * gap / extremes["range"], 100 * MAX_EXTREME_GAP)),
        # piece_cells comes from update_cell_zoom: cells of the piece at the extreme point
        (piece_cells >= MIN_FEATURE_CELLS,
         "resolved: piece at the point cuts %d cells (>= %d)" % (piece_cells, MIN_FEATURE_CELLS)),
    ]
    passed_b = all(ok for ok, _ in checks_b)

    if passed_a and passed_b:
        verdict = "PASS (A wraps vehicle + B %s extreme)" % side
    elif passed_a:
        verdict = "PASS (A wraps vehicle)"
    elif passed_b:
        verdict = "PASS (B marks %s-pressure extreme)" % side
    else:
        verdict = "FAIL"
    lines = [header, "verdict: " + verdict,
             "A wraps the vehicle: " + ("pass" if passed_a else "fail")] + check_lines(checks_a)
    lines += ["B marks the %s extreme: " % side + ("pass" if passed_b else "fail")] + check_lines(checks_b[1:])
    return lines, verdict, passed_a or passed_b


def make_cell_zoom(grid, focus, half):
    '''Cut the cells around `focus` out of the grid and wire the pipeline that finds the cells an isosurface cuts.'''
    # Which cells does the isosurface density == c pass through? Exactly those whose
    # corner densities lie on both sides of c (min < c < max): marching cubes puts
    # triangles only into such cells. min / max per cell are computed once with
    # numpy; per isovalue only one comparison per cell is needed.
    box = vtk.vtkBox()
    box.SetBounds(focus[0] - half, focus[0] + half, focus[1] - half, focus[1] + half,
                  focus[2] - half, focus[2] + half)
    extract = vtk.vtkExtractGeometry()          # cells inside the box (+ the ones on its border)
    extract.SetInputData(grid)
    extract.SetImplicitFunction(box)
    extract.ExtractInsideOn()
    extract.ExtractBoundaryCellsOn()
    extract.Update()
    sub_grid = vtk.vtkUnstructuredGrid()
    sub_grid.ShallowCopy(extract.GetOutput())

    density = vtk_to_numpy(sub_grid.GetPointData().GetArray("density"))
    # Cells are stored as one flat list of point ids (connectivity) plus the start of
    # each cell in it (offsets); reduceat takes min / max over each cell's slice.
    connectivity = vtk_to_numpy(sub_grid.GetCells().GetConnectivityArray())
    offsets = vtk_to_numpy(sub_grid.GetCells().GetOffsetsArray())
    cell_min = np.minimum.reduceat(density[connectivity], offsets[:-1])
    cell_max = np.maximum.reduceat(density[connectivity], offsets[:-1])

    # Cell array "cut" (1 = cut by the isosurface); vtkThreshold keeps those cells.
    cut = np.zeros(sub_grid.GetNumberOfCells(), dtype=np.uint8)
    cut_array = numpy_to_vtk(cut, deep=0)       # shares memory with `cut`
    cut_array.SetName("cut")
    sub_grid.GetCellData().AddArray(cut_array)
    threshold = vtk.vtkThreshold()
    threshold.SetInputData(sub_grid)
    threshold.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_CELLS, "cut")
    threshold.SetLowerThreshold(0.5)
    threshold.SetUpperThreshold(1.5)
    # The piece at the extreme point: the connected cut cells closest to it.
    piece = vtk.vtkConnectivityFilter()
    piece.SetInputConnection(threshold.GetOutputPort())
    piece.SetExtractionModeToClosestPointRegion()
    piece.SetClosestPoint(*focus)
    # The isosurface inside the box, colored like the main one.
    contour = vtk.vtkContourFilter()
    contour.SetInputData(sub_grid)
    return {"focus": focus, "half": half, "sub_grid": sub_grid, "cell_min": cell_min,
            "cell_max": cell_max, "cut": cut, "cut_array": cut_array, "threshold": threshold,
            "piece": piece, "contour": contour}


def update_cell_zoom(zoom, isovalue):
    '''Mark the cells cut by the isosurface at `isovalue`; return (cut cells in the box, cells of the piece).'''
    zoom["cut"][:] = (zoom["cell_min"] < isovalue) & (zoom["cell_max"] > isovalue)
    zoom["cut_array"].Modified()                 # numpy changed the memory; tell VTK
    zoom["contour"].SetValue(0, float(isovalue))
    zoom["piece"].Update()
    zoom["contour"].Update()
    return int(zoom["cut"].sum()), zoom["piece"].GetOutput().GetNumberOfCells()


def resolve_feature_isovalue(zoom, start, direction, step, extreme_value, pressure_range):
    '''Move a low / high preset toward the ambient density until its piece spans MIN_FEATURE_CELLS cells.'''
    # The density AT the extreme point gives a surface through that point, but there
    # it may be a blob of only a few cells (train, max pressure: 38 cells). Stepping
    # toward the ambient density makes the blob larger; the pressure on it drifts away
    # from the extreme, so stop before check B's gap limit is exceeded.
    best = start
    isovalue = start
    for _ in range(200):
        _, piece_cells = update_cell_zoom(zoom, isovalue)
        surface_pressure = zoom["contour"].GetOutput().GetPointData().GetArray("pressure")
        if surface_pressure is None or surface_pressure.GetNumberOfTuples() == 0:
            break
        values = vtk_to_numpy(surface_pressure)
        reached = values.max() if direction < 0 else values.min()
        if abs(reached - extreme_value) > MAX_EXTREME_GAP * pressure_range:
            break
        best = isovalue
        if piece_cells >= MIN_FEATURE_CELLS:
            break
        isovalue += direction * step
    return float(best)


def analyze_dataset(grid, dataset):
    '''Everything the program needs to know about one dataset: ambient density, extremes, presets (MW.3.2).'''
    density = vtk_to_numpy(grid.GetPointData().GetArray("density"))
    pressure = vtk_to_numpy(grid.GetPointData().GetArray("pressure"))
    ambient = float(np.median(density))                   # density of the undisturbed air
    density_range = (float(density.min()), float(density.max()))
    extremes = find_pressure_extremes(grid)
    vehicle_length = VEHICLE_X[dataset][1] - VEHICLE_X[dataset][0]

    # One cell zoom per side: around the min-pressure point (isovalues below the
    # ambient density) and around the max-pressure point (above it).
    zooms = {side: make_cell_zoom(grid, extremes[side][0], ZOOM_HALF * vehicle_length)
             for side in ("low", "high")}

    # Three preset isovalues:
    #  wrap : the "interesting value" - one skin that wraps the vehicle (check A)
    #  low  : starts 5% of the density range above the minimum - a blob around the
    #         lowest pressure (check B)
    #  high : starts at the density AT the point of maximum pressure - the surface
    #         passes through that point, so the top of the color bar occurs on it
    # low / high are then moved toward the ambient density until the blob spans
    # MIN_FEATURE_CELLS cells (same rule for train and car, see resolve_feature_isovalue).
    density_span = density_range[1] - density_range[0]
    presets = {
        "wrap": float(ISOVALUE[dataset]),
        "low": resolve_feature_isovalue(
            zooms["low"], density_range[0] + 0.05 * density_span, +1, 0.001 * density_span,
            extremes["low"][1], extremes["range"]),
        "high": resolve_feature_isovalue(
            zooms["high"], float(density[pressure.argmax()]), -1, 0.001 * density_span,
            extremes["high"][1], extremes["range"]),
    }

    # Sensible isovalues (the range of the density slider): 0.1%..99.9% quantile of
    # the density (the extremes occur in a handful of points = empty surfaces),
    # widened so that all three presets fit in.
    low_end = min(float(np.quantile(density, 0.001)), min(presets.values()))
    high_end = max(float(np.quantile(density, 0.999)), max(presets.values()))
    margin = 0.02 * (high_end - low_end)

    return {"dataset": dataset, "ambient": ambient, "density_range": density_range,
            "extremes": extremes, "vehicle_length": vehicle_length, "zooms": zooms,
            "presets": presets, "isovalue_range": (low_end - margin, high_end + margin)}


def check_isovalue(analysis, surface, isovalue):
    '''Check one uncropped isosurface against criteria A and B; return (text lines, passed).'''
    # Criterion B needs the size of the surface piece at the extreme point of the
    # surface's side (below / above the ambient density).
    side = "low" if isovalue < analysis["ambient"] else "high"
    _, piece_cells = update_cell_zoom(analysis["zooms"][side], isovalue)
    lines, _, passed = measure_surface(surface, analysis["dataset"], isovalue,
                                       analysis["density_range"], analysis["ambient"],
                                       analysis["extremes"], piece_cells)
    return lines, passed


def current_preset(analysis, isovalue):
    '''Name of the preset `isovalue` equals ("wrap" / "low" / "high"), or None for a custom value.'''
    for name, preset_value in analysis["presets"].items():
        if abs(isovalue - preset_value) <= 1e-9 * max(1.0, abs(preset_value)):
            return name
    return None


def preset_bounds(analysis, name):
    '''Bounds of the cells the "low" / "high" preset surface passes through (to zoom the camera), or None.'''
    # Valid after that preset's isovalue went through update_cell_zoom
    # (resolve_feature_isovalue at start, check_isovalue afterwards).
    piece_output = analysis["zooms"][name]["piece"].GetOutput()
    if piece_output.GetNumberOfCells() == 0:
        return None
    return piece_output.GetBounds()
