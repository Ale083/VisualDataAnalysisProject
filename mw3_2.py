from pathlib import Path

import numpy as np
import vtk
from matplotlib import colormaps
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

# Marker colors of the team: blue = min pressure, red = max pressure.
from mw2_3 import PRESSURE_MAX_COLOR, PRESSURE_MIN_COLOR

# MW.3.2 Colored isosurface, explorable like slide 5.31:
# three orthogonal slices + one density isosurface, all colored by PRESSURE with
# viridis, one color bar. Sliders move the isovalue and the three slices.
#
# Pipeline (nothing is recomputed by hand: moving a slider changes ONE parameter
# and VTK re-executes only the filters downstream of it):
#
#   density file  ─┐
#                  ├─ pressure array added to density grid = `grid`
#   pressure file ─┘
#
#   grid -> vtkContourFilter(isovalue) -> vtkPolyDataNormals ─┐
#   grid -> vtkCutter(plane x) ────────────────────────────────┤
#   grid -> vtkCutter(plane y) ────────────────────────────────┼-> vtkClipPolyData(box)
#   grid -> vtkCutter(plane z) ────────────────────────────────┘      -> mapper(viridis)
#                                                                     -> actor -> renderer
#
# Window layout: ONE render window, TWO renderers side by side (viewports):
#   left  = the data only: isosurface, slices, color bar (camera can be rotated)
#   right = control panel: state, isovalue check, all controls, the sliders
# Start state = the MW.3.2 requirement: ONE opaque isosurface, pressure in viridis,
# color range taken from the surface itself. Everything else is for exploring.
# Controls (all listed in the panel, see CONTROLS_TEXT):
#           mouse on the left view: drag = rotate, wheel / right drag = zoom, ...
#           keys 1/2/3 = toggle slice x/y/z (hidden at start), 4 = toggle isosurface,
#           o / p = isosurface more transparent / more opaque,
#           c = toggle cropping to the area around the vehicle,
#           z = toggle the cell view (cells the isosurface cuts near the extreme point),
#           v = type an isovalue with the keyboard (Enter applies, Esc cancels),
#           5 / 6 / 7 = jump to the presets wrap / low / high,
#           r = color mapping: 2-98% window -> equalized -> min-max -> back,
#           f = color range taken from the surface / from the cropped volume.
# Every finished change (slider released, key) prints the check panel and the
# color usage to the console as well.
# (VTK's own default keys such as 3 = stereo, w = wireframe, q = quit are disabled.)
# Run from the repository root:  .venv/bin/python main.py  (buttons "Run MW.3.2 - ...")
#                           or  .venv/bin/python mw3_2.py   (dataset = DATASET below)

DATA_DIR = Path(__file__).resolve().parent / "VIS_2026_WS_Data"

DATASET = "train"   # "train" | "car"

# Window size in pixels and where the control panel starts (fraction of the width).
WINDOW_SIZE = (1600, 950)
PANEL_START = 0.66
SLIDER_LENGTH = 0.28         # in fractions of the window width

# Everything the user can do, shown in the panel (keep in sync with on_key).
# The mouse bindings are those of vtkInteractorStyleTrackballCamera.
CONTROLS_TEXT = "\n".join([
    "CONTROLS",
    "mouse on the data:  left drag rotate     wheel / right drag zoom",
    "                    middle / shift+left pan     ctrl+left roll",
    "sliders (below):    drag or click; pink ticks = presets 5 6 7",
    "keys",
    "  5 6 7    isovalue preset wrap / low / high",
    "  v        type an isovalue (digits . Backspace, Enter, Esc)",
    "  1 2 3    slice x / y / z on / off",
    "  4        isosurface on / off",
    "  o  p     isosurface opacity - / +",
    "  c        crop to the vehicle area on / off",
    "  z        cell view (lower left) on / off",
    "           (drag inside it to rotate it)",
    "  r        colors: window > equalized > min-max",
    "  f        color range from: surface / volume (fixed)",
    "close the window to quit (q / e are disabled)",
])

# Start isovalues, chosen by contouring candidates and comparing the results:
#   train: 0.99 -> a tube that follows the whole train; the nose region is clearly
#                  low pressure. 0.98 gives only fragments, 1.005 a blob at the nose.
#   car:   1.29 -> shows the car body (roof, flanks, wheel arches) plus the wake;
#                  1.27 gives only small fragments, 1.285 mostly floor and wheels.
# Both pass the same check panel (criterion A below): train 95.3% one skin,
# x extent 1.06x the train; car 92.6% one skin, 1.35x the car.
ISOVALUE = {"train": 0.99, "car": 1.29}

# Start positions of the three slice planes (x = driving direction).
SLICE_START = {
    "train": {"x": 22000.0, "y": 0.0, "z": 2000.0},
    "car": {"x": 1110.0, "y": 600.0, "z": 600.0},
}

# Area around the vehicle (xmin, xmax, ymin, ymax, zmin, zmax). The CFD domain is
# huge (train: 100000 wide) and the vehicle small, so by default the slices and
# the surface are cropped to this box; key 'c' shows everything.
REGION = {
    "train": (-3000.0, 47000.0, -6000.0, 6000.0, 0.0, 9000.0),
    "car": (-1500.0, 5000.0, 0.0, 3500.0, -337.0, 2500.0),
}

# x extent of the vehicle (data units), used by the "wraps the vehicle" check.
# train: body occupies x = 0 .. 44000; car: active flow region x = -872 .. 3091.
VEHICLE_X = {"train": (0.0, 44000.0), "car": (-872.0, 3091.0)}

# Color mapping modes, switched with key 'r' (start = first one):
#  window    : slides 5.16-5.17 "windowing". Only the 2..98 % percentiles of the
#              pressure on the visible parts get the whole viridis map, values
#              outside are clamped to the end colors. Linear: equal pressure
#              steps = equal color steps.
#  equalized : histogram equalization (NOT from the lecture). The pressure on a
#              density isosurface is squeezed into a narrow band, because pressure
#              and density are strongly correlated (r = 0.87 train, 0.89 car):
#              where density is constant, pressure hardly changes. Measured on the
#              train start surface, the window mode puts 50% of the points into two
#              of ten color steps (teal/green), purple and yellow get ~5% each.
#              Equalized puts the color nodes at the pressure QUANTILES, so every
#              tenth of viridis covers ~10% of the surface. Order is kept (higher
#              pressure = brighter), distances are not: the color bar keeps its
#              linear value axis, so its unevenly spread colors show this.
#  minmax    : the plain full range.
COLOR_MODES = ("window", "equalized", "minmax")
COLOR_WINDOW_PERCENT = (2.0, 98.0)
# Why the window cuts 2 % at each end (measured on the start surfaces): the extreme
# values form very thin tails. On the train the top 2 % of the surface points span
# 35 % of the min-max range; on the car the outer 0.5 % at each end span 54 %.
# With min-max, 0 % of the train surface gets the two yellow tenths of viridis.
# The cut-off points are not hidden: they get the end colors (yellow / purple), so
# "where is the pressure highest / lowest" is still answered - only the gradation
# INSIDE those 2 % is lost. The panel shows the true min / max and the clamped share.

# Which values the color range is taken from, switched with key 'f':
#  surface : the isosurface (MW.3.2: "color range taken from the surface"). The
#            slices use the same mapping, except that slice values that do not
#            occur on the surface at all are drawn grey (OUTSIDE_COLOR).
#  volume  : all grid points inside the crop box - fixed while exploring, good for
#            the slices, but the surface then uses only a few colors.
# Neither depends on the slices, so turning a slice on / off or moving it never
# changes any color. A range taken from all visible parts would shift with every
# slice: on the car 51 % of slice x lies below the surface's pressure range.
COLOR_SOURCES = ("surface", "volume")
# Slice color for pressure outside the source's min..max. Clamping those values
# to purple / yellow would be misleading: a high-pressure isosurface spans only a
# narrow band, and a slice through the surrounding air would turn completely
# purple (car, preset 7: 100 % of slice x), as if all of it had the lowest
# pressure on the surface. Grey says "this pressure is not on the surface";
# key 'f' (volume) colors the whole slice. Grey is not part of viridis, so it
# cannot be read as a pressure value.
OUTSIDE_COLOR = (0.6, 0.6, 0.6)
COLOR_NODES = 33             # viridis is sampled at this many nodes (piecewise linear between)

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

# Cell view (inset, lower left of the data view): the cells around the extreme point
# of the current side that the isosurface cuts through. Only the cells within
# +-ZOOM_HALF x vehicle length of that point are handled, so updating it while the
# slider is dragged takes ~0.01-0.03 s (train and car).
ZOOM_HALF = 0.05
CELL_VIEWPORT = (0.0, 0.0, 0.30, 0.42)   # in window fractions, inside the data view

FILES = {
    ("train", "pressure"): DATA_DIR / "Train_ICE" / "train_ICE_pressure.vtu",
    ("train", "density"): DATA_DIR / "Train_ICE" / "train_ICE_density.vtu",
    ("car", "pressure"): DATA_DIR / "Car_BMW" / "car_BMW_pressure.vtu",
    ("car", "density"): DATA_DIR / "Car_BMW" / "car_BMW_density.vtu",
}

# Color bar label format: train values are normalized (~1.0), car values are in Pa.
LABEL_FORMAT = {"train": "%.4f", "car": "%.0f"}

# Camera: (focal point, direction from focal point to camera, distance).
# We look at the vehicle from its left side, slightly from above and the front.
CAMERA = {
    "train": {"focal": (22000.0, 0.0, 2000.0), "direction": (-0.6, -1.0, 0.4), "distance": 100000.0},
    "car": {"focal": (1400.0, 500.0, 500.0), "direction": (-0.6, -1.0, 0.5), "distance": 9000.0},
}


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


def set_viridis_nodes(color_function, node_values):
    '''Put viridis on a color transfer function: node_values[k] gets viridis(k / (n-1)) (MW.3.2).'''
    # A vtkLookupTable can only spread its colors LINEARLY over its range. A
    # vtkColorTransferFunction takes (value, color) nodes at any values and
    # interpolates between them, so the same object serves the linear modes
    # (evenly spaced nodes) and the equalized mode (nodes at quantiles).
    positions = np.linspace(0.0, 1.0, len(node_values))
    # Nodes need strictly increasing values; equal quantiles are dropped.
    node_values, keep = np.unique(np.asarray(node_values, dtype=float), return_index=True)
    positions = positions[keep]
    if len(node_values) < 2:
        return None
    viridis = colormaps["viridis"]
    color_function.RemoveAllPoints()
    for value, position in zip(node_values, positions):
        red, green, blue, _ = viridis(position)
        color_function.AddRGBPoint(float(value), red, green, blue)
    return node_values, positions


def viridis_rgb(position):
    '''Viridis color (red, green, blue) at position 0 (purple) .. 1 (yellow) (MW.3.2).'''
    red, green, blue, _ = colormaps["viridis"](position)
    return red, green, blue


def make_viridis_function():
    '''Create the (still empty) color transfer function used for the pressure colors.'''
    color_function = vtk.vtkColorTransferFunction()
    color_function.SetColorSpaceToRGB()   # interpolate between viridis samples in RGB
    color_function.ClampingOn()           # values outside the nodes get the end colors
    return color_function


def make_scalar_bar(lookup_table, label_format):
    '''Create the color bar legend for the pressure.'''
    scalar_bar = vtk.vtkScalarBarActor()
    scalar_bar.SetLookupTable(lookup_table)
    # The bar samples the color function evenly along its value axis; enough samples
    # so the narrow color steps of the equalized mode stay visible.
    scalar_bar.SetMaximumNumberOfColors(256)
    scalar_bar.SetTitle("Pressure")
    scalar_bar.SetNumberOfLabels(6)
    scalar_bar.SetLabelFormat(label_format)
    scalar_bar.SetOrientationToVertical()
    scalar_bar.SetPosition(0.86, 0.06)
    scalar_bar.SetWidth(0.12)
    scalar_bar.SetHeight(0.86)
    # Fixed font sizes: scaled with the bar, the title would overlap the top label
    # in the narrow data viewport.
    scalar_bar.UnconstrainedFontSizeOn()
    scalar_bar.GetTitleTextProperty().SetFontSize(15)
    scalar_bar.GetLabelTextProperty().SetFontSize(14)
    scalar_bar.SetVerticalTitleSeparation(8)   # pixels between title and bar
    scalar_bar.SetBarRatio(0.3)        # bar = 30% of the actor width, the rest for labels
    scalar_bar.GetTitleTextProperty().SetColor(1.0, 1.0, 1.0)
    scalar_bar.GetLabelTextProperty().SetColor(1.0, 1.0, 1.0)
    return scalar_bar


def make_colored_actor(input_port, lookup_table, shaded):
    '''Wire filter output -> mapper (colored by pressure) -> actor; return the actor.'''
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(input_port)
    mapper.SetLookupTable(lookup_table)
    # Use the range stored in the color function, so changing it once recolors everything.
    mapper.UseLookupTableScalarRangeOn()
    # Color by the pressure array. On the isosurface density is constant (that is
    # what an isosurface is), so coloring by density would give one flat color.
    mapper.SelectColorArray("pressure")
    mapper.SetScalarModeToUsePointFieldData()
    mapper.ScalarVisibilityOn()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    # Lighting changes the color the viewer sees: with the default light a plane
    # seen at a grazing angle looks up to ~40% darker than its color bar entry. So
    #  - slices (flat) are drawn UNLIT: the shown color is exactly the viridis color;
    #  - the isosurface keeps a little shading (ambient 0.55 + diffuse 0.45) because
    #    the shading is what shows its 3D shape.
    if shaded:
        actor.GetProperty().SetAmbient(0.55)
        actor.GetProperty().SetDiffuse(0.45)
    else:
        actor.GetProperty().SetAmbient(1.0)
        actor.GetProperty().SetDiffuse(0.0)
    return actor


def add_slider(interactor, renderer, title, value_range, value, position, label_format,
               on_change, on_release=None):
    '''Add a 2D slider widget drawn in `renderer`; on_change(value) is called while it is dragged.'''
    # position = (x, y) of the left end in normalized window coordinates (0..1),
    # i.e. relative to the WHOLE window, not to the renderer's viewport.
    representation = vtk.vtkSliderRepresentation2D()
    representation.SetMinimumValue(value_range[0])
    representation.SetMaximumValue(value_range[1])
    representation.SetValue(value)
    representation.SetTitleText(title)
    representation.SetLabelFormat(label_format)
    representation.GetPoint1Coordinate().SetCoordinateSystemToNormalizedDisplay()
    representation.GetPoint1Coordinate().SetValue(position[0], position[1])
    representation.GetPoint2Coordinate().SetCoordinateSystemToNormalizedDisplay()
    representation.GetPoint2Coordinate().SetValue(position[0] + SLIDER_LENGTH, position[1])
    representation.SetSliderLength(0.02)
    representation.SetSliderWidth(0.025)
    representation.SetEndCapLength(0.01)
    representation.SetTubeWidth(0.006)
    # Text heights are fractions of the window height; small enough that the value
    # label of one slider does not run into the title of the slider above it.
    representation.SetTitleHeight(0.016)
    representation.SetLabelHeight(0.016)
    for text_property in (representation.GetTitleProperty(), representation.GetLabelProperty()):
        text_property.SetColor(1.0, 1.0, 1.0)

    widget = vtk.vtkSliderWidget()
    widget.SetInteractor(interactor)
    # A widget draws into the renderer under the mouse by default; with two
    # viewports we pin it to the panel renderer.
    widget.SetDefaultRenderer(renderer)
    widget.SetCurrentRenderer(renderer)
    widget.SetRepresentation(representation)
    widget.SetAnimationModeToJump()
    widget.AddObserver(
        "InteractionEvent",
        lambda caller, event: on_change(caller.GetRepresentation().GetValue()),
    )
    if on_release is not None:
        widget.AddObserver("EndInteractionEvent", lambda caller, event: on_release())
    widget.EnabledOn()
    return widget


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
        # piece_cells comes from the cell view: cells of the piece at the extreme point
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


def add_slider_tick(renderer, value, value_range, position, label=None, color=(1.0, 0.2, 0.7)):
    '''Draw a vertical tick on a slider at `value` (marks the interesting isovalue).'''
    # The slider knob does not travel the whole tube: it keeps the end cap (0.01)
    # plus half a knob (0.01) away from each end. Measured on screen, in normalized
    # window coordinates:  knob_x = x0 + 0.02 + t * (length - 2 * 0.02),  t in 0..1.
    fraction = (value - value_range[0]) / (value_range[1] - value_range[0])
    tick_x = position[0] + 0.02 + fraction * (SLIDER_LENGTH - 2 * 0.02)

    points = vtk.vtkPoints()
    points.InsertNextPoint(tick_x, position[1] - 0.03, 0.0)
    points.InsertNextPoint(tick_x, position[1] + 0.03, 0.0)
    line = vtk.vtkCellArray()
    line.InsertNextCell(2)
    line.InsertCellPoint(0)
    line.InsertCellPoint(1)
    tick = vtk.vtkPolyData()
    tick.SetPoints(points)
    tick.SetLines(line)

    # Same coordinate system as the slider (whole window), so the tick sits on the
    # slider in whichever viewport it is drawn.
    coordinate = vtk.vtkCoordinate()
    coordinate.SetCoordinateSystemToNormalizedDisplay()
    mapper = vtk.vtkPolyDataMapper2D()
    mapper.SetInputData(tick)
    mapper.SetTransformCoordinate(coordinate)
    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetLineWidth(3.0)
    renderer.AddViewProp(actor)

    if label:
        # Small text above the tick.
        text = vtk.vtkTextActor()
        text.SetInput(label)
        text.GetPositionCoordinate().SetCoordinateSystemToNormalizedDisplay()
        # above the knob's value label, so the two never overlap
        text.SetPosition(tick_x, position[1] + 0.058)
        text.GetTextProperty().SetJustificationToCentered()
        text.GetTextProperty().SetFontSize(12)
        text.GetTextProperty().SetColor(*color)
        renderer.AddViewProp(text)


def build_scene(dataset, isovalue=None):
    '''Build window, interactor and widgets; nothing is shown until interactor.Start().'''
    if isovalue is None:
        isovalue = ISOVALUE[dataset]

    grid = load_density_grid_with_pressure(dataset)

    # Color range: from the isosurface or from the cropped volume (COLOR_SOURCES),
    # never from the slices. The slices share the lookup table.
    lookup_table = make_viridis_function()
    # The slices get their own copy of the same viridis nodes, plus grey outside
    # the source's min..max (OUTSIDE_COLOR); the surface and the color bar use
    # lookup_table.
    slice_lookup_table = make_viridis_function()
    # mode / source = current color mode and range source; nodes / values = last
    # node placement and the values it was computed from (for printout / panel);
    # volume_cache = (crop bounds, pressure of the grid points inside them).
    color_state = {"mode": COLOR_MODES[0], "source": COLOR_SOURCES[0],
                   "nodes": None, "values": None, "used_source": None, "volume_cache": None}
    grid_points = vtk_to_numpy(grid.GetPoints().GetData())
    grid_pressure = vtk_to_numpy(grid.GetPointData().GetArray("pressure"))
    scalar_bar = make_scalar_bar(lookup_table, LABEL_FORMAT[dataset])

    # Crop box shared by all clip filters: change the box once, all re-clip.
    crop_box = vtk.vtkBox()
    crop_box.SetBounds(*REGION[dataset])
    domain_bounds = grid.GetBounds()

    # Left viewport: the data. A viewport is (xmin, ymin, xmax, ymax) in fractions
    # of the window; each renderer has its own camera and its own props.
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.1, 0.1, 0.1)
    renderer.SetViewport(0.0, 0.0, PANEL_START, 1.0)
    # Right viewport: only the background of the control panel, slightly lighter so
    # the border between data and controls is visible.
    panel_background = vtk.vtkRenderer()
    panel_background.SetBackground(0.17, 0.17, 0.19)
    panel_background.SetViewport(PANEL_START, 0.0, 1.0, 1.0)
    panel_background.InteractiveOff()
    # The panel's text, sliders and ticks are drawn by a second, transparent renderer
    # on top (layer 1, layers > 0 are not cleared) that covers the WHOLE window.
    # They are not put into panel_background itself: in VTK 9.7 a slider widget in a
    # viewport that does not start at the left window edge ignores clicks, while in
    # a full-window renderer it works.
    # InteractiveOff: mouse drags over the data still rotate the left camera.
    panel = vtk.vtkRenderer()
    panel.SetLayer(1)
    panel.InteractiveOff()
    # Cell view: a third renderer in the lower left corner of the data view, with its
    # own camera (drag inside it to rotate it). Added to the window right after the
    # data renderer, so it is drawn on top of that corner.
    cell_view = vtk.vtkRenderer()
    cell_view.SetViewport(*CELL_VIEWPORT)
    cell_view.SetBackground(0.04, 0.04, 0.06)
    cell_view.SetUseDepthPeeling(1)

    # --- isosurface: density == isovalue, pressure interpolated onto it ---
    # 3D marching cubes (slides 5.30 ff.). vtkMarchingCubes only accepts regular
    # image data, so for an unstructured grid we use vtkContourFilter.
    contour = vtk.vtkContourFilter()
    contour.SetInputData(grid)
    contour.SetValue(0, float(isovalue))
    # Normals make the shading smooth; without them the surface looks faceted.
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(contour.GetOutputPort())
    surface_clip = vtk.vtkClipPolyData()
    surface_clip.SetInputConnection(normals.GetOutputPort())
    surface_clip.SetClipFunction(crop_box)
    surface_clip.InsideOutOn()   # keep what is INSIDE the box
    surface_actor = make_colored_actor(surface_clip.GetOutputPort(), lookup_table, shaded=True)
    renderer.AddActor(surface_actor)

    slice_actors = {}
    slice_clips = {}

    def pressure_of(clip):
        '''Pressure values of one clipped part (surface or slice), or None if empty.'''
        clip.Update()
        pressure_array = clip.GetOutput().GetPointData().GetArray("pressure")
        if pressure_array is None or pressure_array.GetNumberOfTuples() == 0:
            return None
        return vtk_to_numpy(pressure_array)

    def volume_pressure():
        '''Pressure of all grid points inside the current crop box (cached per box).'''
        bounds = tuple(crop_box.GetBounds())
        cache = color_state["volume_cache"]
        if cache is None or cache[0] != bounds:
            inside = np.ones(len(grid_points), dtype=bool)
            for axis in range(3):
                inside &= (grid_points[:, axis] >= bounds[2 * axis]) & (grid_points[:, axis] <= bounds[2 * axis + 1])
            color_state["volume_cache"] = (bounds, grid_pressure[inside])
        return color_state["volume_cache"][1]

    def update_color_range():
        '''Set the color mapping from the range source (surface or cropped volume), never from the slices.'''
        # Depends only on: isovalue, crop box, color mode, range source. Turning a
        # slice on / off or moving it therefore never changes any color.
        values, used_source = None, color_state["source"]
        if used_source == "surface":
            # Even when the surface is hidden (key 4) its values define the range,
            # so hiding it does not recolor the slices either.
            values = pressure_of(surface_clip)
            if values is None:
                used_source = "volume"      # empty surface: fall back to the volume
        if values is None:
            values = volume_pressure()
        mode = color_state["mode"]
        if mode == "equalized":
            # Histogram equalization: node k at the k-th quantile of the source values.
            node_values = np.percentile(values, np.linspace(0.0, 100.0, COLOR_NODES))
            title = "Pressure\nfrom %s\nequalized" % used_source
        else:
            if mode == "window":
                low, high = np.percentile(values, COLOR_WINDOW_PERCENT)
                title = "Pressure\nfrom %s\n%g-%g%%, ends clamped" % ((used_source,) + COLOR_WINDOW_PERCENT)
            else:
                low, high = values.min(), values.max()
                title = "Pressure\nfrom %s\nmin - max" % used_source
            node_values = np.linspace(low, high, COLOR_NODES)
        nodes = set_viridis_nodes(lookup_table, node_values)
        if nodes is not None:
            set_slice_nodes(node_values, values)
            color_state["nodes"], color_state["values"] = nodes, values
            color_state["used_source"] = used_source
            scalar_bar.SetTitle(title)

    def set_slice_nodes(node_values, values):
        '''Copy the viridis nodes to the slice colors and add grey outside the source's min..max.'''
        set_viridis_nodes(slice_lookup_table, node_values)
        data_min, data_max = float(values.min()), float(values.max())
        # A tiny step past each data end: a color transfer function interpolates
        # between nodes, so end color at the data end + grey right after it gives a
        # sharp edge instead of a purple-to-grey blend. Between the data end and a
        # window end the end color stays (clamped, as on the surface).
        step = 1e-6 * max(data_max - data_min, abs(data_max), 1e-12)
        first = viridis_rgb(0.0)
        last = viridis_rgb(1.0)
        slice_lookup_table.AddRGBPoint(data_min, *first)
        slice_lookup_table.AddRGBPoint(data_min - step, *OUTSIDE_COLOR)
        slice_lookup_table.AddRGBPoint(data_max, *last)
        slice_lookup_table.AddRGBPoint(data_max + step, *OUTSIDE_COLOR)

    def outside_share(values):
        '''Percent of slice values outside the source's min..max (drawn grey).'''
        source_values = color_state["values"]
        return 100.0 * np.mean((values < source_values.min()) | (values > source_values.max()))

    def clamped_share(values):
        '''Percent of values outside the current color range (drawn in the end colors).'''
        node_values = color_state["nodes"][0]
        return 100.0 * np.mean((values < node_values[0]) | (values > node_values[-1]))

    def color_range_line():
        '''One panel line: mapped range, true data range of the source, clamped share.'''
        if color_state["nodes"] is None:
            return "range     -"
        node_values = color_state["nodes"][0]
        values = color_state["values"]
        line = "range     %.6g .. %.6g   (data %.6g .. %.6g)" % (
            node_values[0], node_values[-1], values.min(), values.max())
        line += "\nclamped   %s %.1f%%" % (color_state["used_source"], clamped_share(values))
        # Slices use the same mapping; say how much of each visible slice is clamped.
        slice_notes = []
        for axis in "xyz":
            if slice_actors[axis].GetVisibility():
                slice_values = pressure_of(slice_clips[axis])
                if slice_values is not None:
                    slice_notes.append("%s %.0f%%" % (axis, outside_share(slice_values)))
        if slice_notes:
            # Grey = slice pressure outside the source's min..max (OUTSIDE_COLOR);
            # key f (volume range) colors the whole slice.
            line += "   grey: slice " + "  ".join(slice_notes)
        return line

    def color_usage_line():
        '''Share of the source values per tenth of viridis (0 = purple .. 9 = yellow).'''
        if color_state["nodes"] is None:
            return "colors: nothing to map"
        node_values, positions = color_state["nodes"]
        # np.interp does what the color function does: piecewise linear, clamped.
        color_position = np.interp(color_state["values"], node_values, positions)
        counts, _ = np.histogram(color_position, bins=10, range=(0.0, 1.0))
        shares = 100.0 * counts / len(color_position)
        return ("colors (%s from %s): %% of points per tenth purple->yellow: %s"
                % (color_state["mode"], color_state["used_source"],
                   " ".join("%.0f" % share for share in shares)))

    # --- three orthogonal slices (slide 5.31) ---
    slice_planes = {}
    for axis, normal in (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, 1))):
        plane = vtk.vtkPlane()
        plane.SetNormal(*normal)
        start = SLICE_START[dataset]
        plane.SetOrigin(start["x"] if axis == "x" else 0.0,
                        start["y"] if axis == "y" else 0.0,
                        start["z"] if axis == "z" else 0.0)
        cutter = vtk.vtkCutter()
        cutter.SetInputData(grid)
        cutter.SetCutFunction(plane)
        slice_clip = vtk.vtkClipPolyData()
        slice_clip.SetInputConnection(cutter.GetOutputPort())
        slice_clip.SetClipFunction(crop_box)
        slice_clip.InsideOutOn()
        actor = make_colored_actor(slice_clip.GetOutputPort(), slice_lookup_table, shaded=False)
        actor.SetVisibility(False)   # off at start; keys 1/2/3 show them
        renderer.AddActor(actor)
        slice_planes[axis] = plane
        slice_actors[axis] = actor
        slice_clips[axis] = slice_clip

    update_color_range()
    renderer.AddViewProp(scalar_bar)

    # Camera
    setup = CAMERA[dataset]
    focal = setup["focal"]
    direction = setup["direction"]
    length = sum(component ** 2 for component in direction) ** 0.5
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(*focal)
    camera.SetPosition(*[focal[i] + setup["distance"] * direction[i] / length for i in range(3)])
    camera.SetViewUp(0.0, 0.0, 1.0)
    renderer.ResetCameraClippingRange()

    # Depth peeling draws translucent surfaces in the correct order (needed for the
    # opacity keys); it requires alpha bit planes and no multisampling.
    window = vtk.vtkRenderWindow()
    window.SetAlphaBitPlanes(1)
    window.SetMultiSamples(0)
    renderer.SetUseDepthPeeling(1)
    renderer.SetMaximumNumberOfPeels(10)
    renderer.SetOcclusionRatio(0.1)
    window.SetNumberOfLayers(2)
    window.AddRenderer(renderer)
    window.AddRenderer(cell_view)
    window.AddRenderer(panel_background)
    window.AddRenderer(panel)
    window.SetSize(*WINDOW_SIZE)
    window.SetWindowName(f"MW.3.2 colored isosurface - {dataset}")

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

    # --- sliders ---
    def set_isovalue(value):
        '''Slider callback: only the contour value changes; VTK re-runs the rest.'''
        contour.SetValue(0, float(value))
        update_color_range()
        state["message"] = ""
        refresh_help_text()
        refresh_check_panel()
        window.Render()

    def make_slice_callback(axis):
        '''Return a slider callback that moves the slice plane of one axis.'''
        def move_slice(value):
            origin = list(slice_planes[axis].GetOrigin())
            origin["xyz".index(axis)] = float(value)
            slice_planes[axis].SetOrigin(*origin)
            # The colors do not depend on the slices; only the panel line that shows
            # the clamped share of each slice changes.
            refresh_help_text()
            window.Render()
        return move_slice

    density = vtk_to_numpy(grid.GetPointData().GetArray("density"))
    pressure_all = vtk_to_numpy(grid.GetPointData().GetArray("pressure"))
    ambient = float(np.median(density))                       # density of the undisturbed air
    extremes = find_pressure_extremes(grid)
    vehicle_length = VEHICLE_X[dataset][1] - VEHICLE_X[dataset][0]
    # One cell zoom per side: around the min-pressure point (isovalues below the
    # ambient density) and around the max-pressure point (above it).
    zooms = {side: make_cell_zoom(grid, extremes[side][0], ZOOM_HALF * vehicle_length)
             for side in ("low", "high")}

    # Three preset isovalues (keys 5 / 6 / 7, pink ticks on the isovalue slider):
    #  wrap : the "interesting value" - one skin that wraps the vehicle (check A)
    #  low  : starts 5% of the density range above the minimum - a blob around the
    #         lowest pressure (check B)
    #  high : starts at the density AT the point of maximum pressure - the surface
    #         passes through that point, so the top of the color bar occurs on it
    # low / high are then moved toward the ambient density until the blob spans
    # MIN_FEATURE_CELLS cells (same rule for train and car, see resolve_feature_isovalue).
    density_span = float(density.max() - density.min())
    presets = {
        "wrap": float(ISOVALUE[dataset]),
        "low": resolve_feature_isovalue(
            zooms["low"], float(density.min() + 0.05 * density_span), +1, 0.001 * density_span,
            extremes["low"][1], extremes["range"]),
        "high": resolve_feature_isovalue(
            zooms["high"], float(density[pressure_all.argmax()]), -1, 0.001 * density_span,
            extremes["high"][1], extremes["range"]),
    }

    # Slider range: 0.1%..99.9% quantile of the density (the extremes occur in a handful
    # of points = empty surfaces), widened so that all three preset ticks fit on it.
    low_end = min(float(np.quantile(density, 0.001)), min(presets.values()))
    high_end = max(float(np.quantile(density, 0.999)), max(presets.values()))
    margin = 0.02 * (high_end - low_end)
    isovalue_range = (low_end - margin, high_end + margin)

    # Sliders sit at the bottom of the control panel (window coordinates).
    slider_x = PANEL_START + (1.0 - PANEL_START - SLIDER_LENGTH) / 2
    isovalue_slider_y = 0.375
    widgets = [
        add_slider(interactor, panel, "density isovalue  (pink ticks = presets 5 / 6 / 7)",
                   isovalue_range, isovalue, (slider_x, isovalue_slider_y), "%.4f", set_isovalue,
                   on_release=lambda: release_isovalue_slider()),
    ]
    for name, preset_value in presets.items():
        add_slider_tick(panel, preset_value, isovalue_range, (slider_x, isovalue_slider_y), label=name)
    for row, axis in enumerate(("x", "y", "z")):
        axis_index = "xyz".index(axis)
        widgets.append(add_slider(
            interactor, panel, f"slice {axis}  (key {row + 1} shows it)",
            (REGION[dataset][2 * axis_index], REGION[dataset][2 * axis_index + 1]),
            SLICE_START[dataset][axis], (slider_x, 0.265 - 0.1 * row), "%.0f",
            make_slice_callback(axis),
            on_release=lambda axis=axis: print_status("slice %s moved" % axis),
        ))

    # --- interaction state (keys, typing, messages) ---
    state = {"cropped": True, "opacity": 1.0, "typing": False, "buffer": "", "message": "",
             "cells": True}

    # --- control panel text: three blocks stacked from the top of the panel ---
    #  state    (white)          what is shown now, presets, messages / typing
    #  check    (green / salmon) the isovalue check, colored by its verdict
    #  controls (grey)           every mouse / key / slider binding
    # Courier (fixed width) so the columns line up.
    # Note: no "|" in VTK text - it is read as a column separator and splits the line.
    def make_panel_text(color, size=13):
        '''Create a top-left anchored text block in the control panel.'''
        text = vtk.vtkTextActor()
        text.GetTextProperty().SetFontFamilyToCourier()
        text.GetTextProperty().SetFontSize(size)
        text.GetTextProperty().SetVerticalJustificationToTop()   # text grows downwards
        text.GetTextProperty().SetColor(*color)
        panel.AddViewProp(text)
        return text

    state_text = make_panel_text((1.0, 1.0, 1.0))
    check_text = make_panel_text((0.55, 1.0, 0.6))
    controls_text = make_panel_text((0.75, 0.75, 0.78), size=12)
    controls_text.SetInput(CONTROLS_TEXT)

    def layout_panel(caller=None, event=None):
        '''Stack the three text blocks from the top; heights are measured, not guessed.'''
        # Called before every render of the panel (StartEvent), so the blocks follow
        # when a block gets longer (typing line, empty surface) or the window is resized.
        # Positions are in pixels of the window (the panel renderer covers all of it).
        width, height = panel.GetSize()
        left = PANEL_START * width + 14
        top = height - 12
        bounding_box = [0.0] * 4
        for text in (state_text, check_text, controls_text):
            text.SetPosition(left, top)
            text.GetBoundingBox(panel, bounding_box)   # (xmin, xmax, ymin, ymax) in pixels
            top -= (bounding_box[3] - bounding_box[2]) + 18

    panel.AddObserver("StartEvent", layout_panel)

    def refresh_help_text():
        '''Show the current isovalue, presets, what is visible, color mode and typing state.'''
        shown = "surface %s  slice x %s  y %s  z %s" % tuple(
            "on" if actor.GetVisibility() else "off"
            for actor in (surface_actor, slice_actors["x"], slice_actors["y"], slice_actors["z"]))
        lines = [
            "MW.3.2 colored isosurface - %s" % dataset,
            "",
            "isovalue  %.4f   (interesting: 5 wrap %.4f)" % (contour.GetValue(0), presets["wrap"]),
            "presets   5 wrap %.4f  6 low %.4f  7 high %.4f" % (presets["wrap"], presets["low"], presets["high"]),
            "shown     " + shown,
            "colors    %s from %s   crop %s   opacity %.1f"
            % (color_state["mode"], color_state["used_source"], "on" if state["cropped"] else "off",
               state["opacity"]),
            color_range_line(),
        ]
        if state["typing"]:
            lines.append("> type isovalue: %s_   (Enter apply, Esc cancel)" % state["buffer"])
        elif state["message"]:
            lines.append("> " + state["message"])
        state_text.SetInput("\n".join(lines))

    refresh_help_text()

    # --- cell view (lower left): the cells the isosurface cuts around the extreme point ---
    # Per side: all cut cells in the box (grey wireframe), the piece at the extreme
    # point (white wireframe), the isosurface in the box (pressure colors, see-through)
    # and the extreme point itself (sphere, team colors).
    cell_actors = {}
    cell_spheres = {}
    for side, zoom in zooms.items():
        cut_mapper = vtk.vtkDataSetMapper()
        cut_mapper.SetInputConnection(zoom["threshold"].GetOutputPort())
        cut_mapper.ScalarVisibilityOff()
        cut_actor = vtk.vtkActor()
        cut_actor.SetMapper(cut_mapper)
        cut_actor.GetProperty().SetRepresentationToWireframe()
        cut_actor.GetProperty().SetColor(0.45, 0.45, 0.5)

        piece_mapper = vtk.vtkDataSetMapper()
        piece_mapper.SetInputConnection(zoom["piece"].GetOutputPort())
        piece_mapper.ScalarVisibilityOff()
        piece_actor = vtk.vtkActor()
        piece_actor.SetMapper(piece_mapper)
        piece_actor.GetProperty().SetRepresentationToWireframe()
        piece_actor.GetProperty().SetColor(1.0, 1.0, 1.0)
        piece_actor.GetProperty().SetLineWidth(1.5)

        zoom_surface_actor = make_colored_actor(zoom["contour"].GetOutputPort(), lookup_table, shaded=True)
        zoom_surface_actor.GetProperty().SetOpacity(0.5)

        sphere = vtk.vtkSphereSource()
        sphere.SetCenter(*zoom["focus"])
        cell_spheres[side] = sphere        # radius set when the camera is framed
        sphere.SetThetaResolution(24)
        sphere.SetPhiResolution(24)
        sphere_mapper = vtk.vtkPolyDataMapper()
        sphere_mapper.SetInputConnection(sphere.GetOutputPort())
        sphere_actor = vtk.vtkActor()
        sphere_actor.SetMapper(sphere_mapper)
        sphere_actor.GetProperty().SetColor(*(PRESSURE_MIN_COLOR if side == "low" else PRESSURE_MAX_COLOR))

        cell_actors[side] = [cut_actor, piece_actor, zoom_surface_actor, sphere_actor]
        for actor in cell_actors[side]:
            cell_view.AddActor(actor)

    cell_text = vtk.vtkTextActor()
    cell_text.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    cell_text.SetPosition(0.03, 0.97)
    cell_text.GetTextProperty().SetVerticalJustificationToTop()
    cell_text.GetTextProperty().SetFontFamilyToCourier()
    cell_text.GetTextProperty().SetFontSize(12)
    cell_text.GetTextProperty().SetColor(1.0, 1.0, 1.0)
    # dark box behind the text, so it stays readable over the wireframe
    cell_text.GetTextProperty().SetBackgroundColor(0.0, 0.0, 0.0)
    cell_text.GetTextProperty().SetBackgroundOpacity(0.7)
    cell_view.AddViewProp(cell_text)

    # The cell view looks from the same direction as the data view at start.
    cell_view.GetActiveCamera().SetFocalPoint(camera.GetFocalPoint())
    cell_view.GetActiveCamera().SetPosition(camera.GetPosition())
    cell_view.GetActiveCamera().SetViewUp(camera.GetViewUp())
    cell_state = {"side": None, "cut": 0, "piece": 0}

    def refresh_cell_view(reframe=False):
        '''Recount the cut cells at the current isovalue; reframe the camera on the piece if asked.'''
        isovalue = contour.GetValue(0)
        side = "low" if isovalue < ambient else "high"
        cut_cells, piece_cells = update_cell_zoom(zooms[side], isovalue)
        for actor_side, actors in cell_actors.items():
            for actor in actors:
                actor.SetVisibility(actor_side == side)
        if reframe or side != cell_state["side"]:
            # Frame the piece (plus margin); not while dragging, so a rotated or zoomed
            # cell view stays as the user left it until the slider is released.
            piece_output = zooms[side]["piece"].GetOutput()
            if piece_output.GetNumberOfCells() > 0:
                bounds = list(piece_output.GetBounds())
            else:
                focus, half = zooms[side]["focus"], zooms[side]["half"]
                bounds = [focus[0] - half, focus[0] + half, focus[1] - half,
                          focus[1] + half, focus[2] - half, focus[2] + half]
            cell_view.ResetCamera(bounds)
            cell_view.GetActiveCamera().Zoom(1.2)
            # Marker size follows the piece: 3 % of its diagonal, so it never hides
            # a small piece.
            diagonal = sum((bounds[2 * i + 1] - bounds[2 * i]) ** 2 for i in range(3)) ** 0.5
            cell_spheres[side].SetRadius(0.03 * diagonal)
        cell_state.update(side=side, cut=cut_cells, piece=piece_cells)
        cell_text.SetInput("\n".join([
            "CELLS cut by the isosurface",
            "near the %s-pressure point (%s sphere)" % ("min" if side == "low" else "max",
                                                         "blue" if side == "low" else "red"),
            "in the box +-%.0f:  %d" % (zooms[side]["half"], cut_cells),
            "piece at the point: %d  (>= %d)" % (piece_cells, MIN_FEATURE_CELLS),
            "white = piece, grey = other cut cells",
        ]))
        return piece_cells

    def cell_line():
        '''One console line with the cell counts of the cell view.'''
        return "cells     %s side: %d cut in box, piece at the extreme point %d (>= %d)" % (
            cell_state["side"], cell_state["cut"], cell_state["piece"], MIN_FEATURE_CELLS)

    # --- isovalue check (panel): the persona-based criteria, measured live ---
    density_range = (float(density.min()), float(density.max()))

    def refresh_check_panel(reframe=False):
        '''Measure the current isosurface (uncropped) and show the result, colored by verdict.'''
        contour.Update()
        piece_cells = refresh_cell_view(reframe)
        lines, _, passed = measure_surface(contour.GetOutput(), dataset, contour.GetValue(0),
                                           density_range, ambient, extremes, piece_cells)
        check_state["lines"] = lines
        check_text.SetInput("\n".join(lines))
        # light green = A or B passed, salmon = neither
        check_text.GetTextProperty().SetColor(*((0.55, 1.0, 0.6) if passed else (1.0, 0.6, 0.5)))

    check_state = {"lines": []}

    def print_status(reason):
        '''Print the check panel and the color usage to the console (after every finished change).'''
        print("--- %s: %s ---" % (dataset, reason))
        for line in check_state["lines"]:
            print(line)
        print(color_range_line())
        print(color_usage_line())
        print(cell_line())

    refresh_check_panel(reframe=True)
    print_status("start")

    def release_isovalue_slider():
        '''Isovalue slider released: reframe the cell view on the new piece, print the status.'''
        refresh_cell_view(reframe=True)
        window.Render()
        print_status("slider released")

    def apply_typed_isovalue(text, reason="typed isovalue"):
        '''Use a typed isovalue: move the slider knob, contour, recolor, print the check.'''
        try:
            value = float(text)
        except ValueError:
            state["message"] = "not a number: '%s'" % text
            return
        low, high = isovalue_range
        # The slider cannot leave its range, but the contour can: values outside
        # still work (the surface may just be empty), the knob stops at the end.
        widgets[0].GetRepresentation().SetValue(value)
        contour.SetValue(0, value)
        update_color_range()
        surface_clip.Update()
        triangles = surface_clip.GetOutput().GetNumberOfCells()
        state["message"] = "applied %.6f -> %d triangles%s" % (
            value, triangles,
            "" if low <= value <= high else "  (outside slider range %.4f..%.4f)" % (low, high))
        refresh_check_panel(reframe=True)
        print_status("%s, %s" % (reason, state["message"]))

    def on_key(caller, event):
        '''Handle all keys: typing (v), presets (5/6/7), color range (f) and mode (r), toggles (1-4), opacity (o/p), crop (c), cell view (z).'''
        key = caller.GetKeySym()

        # Typing mode: keys are collected into a number instead of triggering actions
        # (otherwise the digits 1-4 would toggle slices while typing).
        if state["typing"]:
            if key in "0123456789" and len(key) == 1:
                state["buffer"] += key
            elif key.startswith("KP_") and key[3:].isdigit():
                state["buffer"] += key[3:]
            elif key in ("period", "KP_Decimal") and "." not in state["buffer"]:
                state["buffer"] += "."
            elif key == "BackSpace":
                state["buffer"] = state["buffer"][:-1]
            elif key == "Escape":
                state["typing"] = False
            elif key in ("Return", "KP_Enter"):
                state["typing"] = False
                apply_typed_isovalue(state["buffer"])
            refresh_help_text()
            window.Render()
            return

        if key in ("5", "6", "7"):
            name = {"5": "wrap", "6": "low", "7": "high"}[key]
            # repr keeps every digit: the 'high' preset is the density AT a grid point,
            # and a rounded value (e.g. "%.9f") moves the surface off that point.
            apply_typed_isovalue(repr(presets[name]), reason="preset %s" % name)
            state["message"] = "preset %s: " % name + state["message"]
            refresh_help_text()
            window.Render()
            return

        if key == "f":
            # range source: surface <-> volume (fixed while exploring the slices)
            next_index = (COLOR_SOURCES.index(color_state["source"]) + 1) % len(COLOR_SOURCES)
            color_state["source"] = COLOR_SOURCES[next_index]
            update_color_range()
            print_status("color range from %s" % color_state["source"])
            refresh_help_text()
            window.Render()
            return

        if key == "r":
            # cycle window -> equalized -> minmax -> window
            next_index = (COLOR_MODES.index(color_state["mode"]) + 1) % len(COLOR_MODES)
            color_state["mode"] = COLOR_MODES[next_index]
            update_color_range()
            print_status("color mode %s" % color_state["mode"])
            refresh_help_text()
            window.Render()
            return

        if key == "z":
            # cell view on / off (Draw off = not rendered, Interactive off = no mouse)
            state["cells"] = not state["cells"]
            cell_view.SetDraw(state["cells"])
            cell_view.SetInteractive(state["cells"])
            refresh_help_text()
            window.Render()
            return

        if key == "v":
            state["typing"], state["buffer"], state["message"] = True, "", ""
            refresh_help_text()
            window.Render()
            return

        toggles = {"1": slice_actors["x"], "2": slice_actors["y"],
                   "3": slice_actors["z"], "4": surface_actor}
        if key in toggles:
            toggles[key].SetVisibility(not toggles[key].GetVisibility())
            update_color_range()
            print_status("key %s (%s %s)" % (key, "slice " + "xyz"[int(key) - 1] if key != "4" else "isosurface",
                                             "on" if toggles[key].GetVisibility() else "off"))
        elif key in ("o", "p"):
            step = -0.1 if key == "o" else 0.1
            state["opacity"] = min(1.0, max(0.1, state["opacity"] + step))
            surface_actor.GetProperty().SetOpacity(state["opacity"])
        elif key == "c":
            state["cropped"] = not state["cropped"]
            crop_box.SetBounds(*(REGION[dataset] if state["cropped"] else domain_bounds))
            update_color_range()
            print_status("crop %s" % ("on" if state["cropped"] else "off"))
        else:
            return
        refresh_help_text()
        window.Render()

    interactor.AddObserver("KeyPressEvent", on_key)

    # VTK's default interactor style also reacts to typed characters (CharEvent):
    # '3' switches to red/blue stereo rendering,
    # 'p' picks, 'w' / 's' switch wireframe / surface, 'e' / 'q' quit, 'r' resets.
    # They collide with our keys, so we swallow CharEvent with a higher priority
    # than the style (priority 0) and abort it.
    def swallow_char_event(caller, event):
        '''Stop VTK's default key bindings from running.'''
        interactor.GetCommand(char_tag).SetAbortFlag(1)

    char_tag = interactor.AddObserver("CharEvent", swallow_char_event, 10.0)

    # The camera style always moves the camera of an interactive renderer - also when
    # the mouse is over the panel (it then falls back to the left renderer). So a
    # click next to a slider would rotate the data. Observer order by priority:
    # slider widgets (0.5) first, then this one (0.25), then the style (0.0).
    # A press on a knob is consumed by the widget; any other press or wheel over
    # the panel is aborted here before it reaches the camera style.
    mouse_tags = {}

    def block_mouse_on_panel(caller, event):
        '''Stop mouse presses / wheel over the control panel from moving the 3D camera.'''
        x = interactor.GetEventPosition()[0]
        if x >= PANEL_START * window.GetSize()[0]:
            interactor.GetCommand(mouse_tags[event]).SetAbortFlag(1)

    for event_name in ("LeftButtonPressEvent", "MiddleButtonPressEvent", "RightButtonPressEvent",
                       "MouseWheelForwardEvent", "MouseWheelBackwardEvent"):
        mouse_tags[event_name] = interactor.AddObserver(event_name, block_mouse_on_panel, 0.25)

    # Keep references: a widget that is garbage-collected stops working.
    interactor.widgets = widgets
    return window, interactor


def main(dataset=DATASET, isovalue=None):
    '''Show the explorable colored isosurface with slices (MW.3.2); blocks until closed.'''
    window, interactor = build_scene(dataset, isovalue)
    window.Render()
    interactor.Start()


if __name__ == "__main__":
    main()
