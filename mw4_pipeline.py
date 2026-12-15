# MW.3.2 colored isosurface - layer 2 of 3: VTK VISUALIZATION.
#
# The whole picture is built here, and only here (see mw3_2_core.py for the three
# layers). This file knows nothing about Qt: mw3_2.py calls its functions.
#
# Pipeline (slides 5.30 ff. and 5.31). Moving a slider changes ONE parameter (the
# contour value, a plane origin, the box bounds); VTK then re-executes only the
# filters downstream of it - nothing is recomputed by hand.
#
#   grid (density + pressure, from mw3_2_core.load_density_grid_with_pressure)
#    |
#    +-> vtkContourFilter(density = isovalue) -> vtkPolyDataNormals -> vtkClipPolyData(box)
#    |       = the ISOSURFACE (marching cubes for unstructured grids)          |
#    +-> vtkCutter(plane x) ---------------------------------------> vtkClipPolyData(box)
#    +-> vtkCutter(plane y) ---------------------------------------> vtkClipPolyData(box)
#    +-> vtkCutter(plane z) ---------------------------------------> vtkClipPolyData(box)
#                                                                              |
#        vtkPolyDataMapper (colors by the "pressure" array, viridis) <---------+
#         -> vtkActor -> vtkRenderer (+ vtkScalarBarActor = color bar)
#
# All state of the picture lives in ONE dict, the "scene", returned by
# build_scene(). The other functions take that dict and change one thing.

import numpy as np
import vtk
from matplotlib import colormaps
from vtk.util.numpy_support import vtk_to_numpy

# Start positions of the three slice planes (x = driving direction).
SLICE_START = {
    "train": {"x": 22000.0, "y": 0.0, "z": 2000.0},
    "car": {"x": 1110.0, "y": 600.0, "z": 600.0},
}

# Area around the vehicle (xmin, xmax, ymin, ymax, zmin, zmax). The CFD domain is
# huge (train: 100000 wide) and the vehicle small, so by default the slices and
# the surface are cropped to this box; set_cropped() switches that off.
REGION = {
    "train": (-3000.0, 47000.0, -6000.0, 6000.0, 0.0, 9000.0),
    "car": (-1500.0, 5000.0, 0.0, 3500.0, -337.0, 2500.0),
}

# Color mapping modes, chosen in the panel (start = first one):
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

# Which values the color range is taken from, chosen in the panel:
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
# the source "volume" colors the whole slice. Grey is not part of viridis, so it
# cannot be read as a pressure value.
OUTSIDE_COLOR = (0.6, 0.6, 0.6)
COLOR_NODES = 33             # viridis is sampled at this many nodes (piecewise linear between)

# Color bar label format: train values are normalized (~1.0), car values are in Pa.
LABEL_FORMAT = {"train": "%.4f", "car": "%.0f"}

# Camera: (focal point, direction from focal point to camera, distance).
# We look at the vehicle from its left side, slightly from above and the front.
CAMERA = {
    "train": {"focal": (22000.0, 0.0, 2000.0), "direction": (-0.6, -1.0, 0.4), "distance": 100000.0},
    "car": {"focal": (1400.0, 500.0, 500.0), "direction": (-0.6, -1.0, 0.5), "distance": 9000.0},
}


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


def make_crop_clip(input_port, crop_box):
    '''Clip a surface / slice to the crop box, cut exactly at its walls (MW.3.2).'''
    clip = vtk.vtkClipPolyData()
    clip.SetInputConnection(input_port)
    clip.SetClipFunction(crop_box)
    clip.InsideOutOn()   # keep what is INSIDE the box
    # Where a triangle crosses a box wall, the clip creates new points. By default
    # a point locator merges new points that coincide; it sorts points into a grid
    # of bins spread evenly over the data's bounding box. A slice spans the whole
    # CFD domain but its points crowd around the vehicle, so a few bins hold almost
    # all points and every lookup searches thousands of them (car: 2-3 s per slice).
    # A non-merging locator skips the search: a point on a wall may then be stored
    # twice (once per triangle), which changes nothing in the picture.
    # (vtkExtractPolyDataGeometry would be as fast, but it keeps the triangles that
    # cross a wall whole; far from the vehicle the cells are large, so the edge
    # stuck out of the box by up to 2351 units on the train - a jagged border.)
    clip.SetLocator(vtk.vtkNonMergingPointLocator())
    return clip


def build_scene(grid, dataset, isovalue):
    '''Wire the whole VTK pipeline of MW.3.2; return its parts as the "scene" dict (nothing drawn yet).'''
    # Two color transfer functions with the same viridis nodes: one for the surface
    # and the color bar, one for the cuts (which also draw grey outside the range).
    lookup_table = make_viridis_function()
    slice_lookup_table = make_viridis_function()
    scalar_bar = make_scalar_bar(lookup_table, LABEL_FORMAT[dataset])

    # Crop box shared by all clip filters: change the box once, all re-clip.
    crop_box = vtk.vtkBox()
    crop_box.SetBounds(*REGION[dataset])

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.1, 0.1, 0.1)
    renderer.UseFXAAOn()   # smooth edges; multisampling is off because of depth peeling

    # --- isosurface: density == isovalue, pressure interpolated onto it ---
    # 3D marching cubes (slides 5.30 ff.). vtkMarchingCubes only accepts regular
    # image data, so for an unstructured grid we use vtkContourFilter.
    contour = vtk.vtkContourFilter()
    contour.SetInputData(grid)
    contour.SetValue(0, float(isovalue))
    # Normals make the shading smooth; without them the surface looks faceted.
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(contour.GetOutputPort())
    surface_clip = make_crop_clip(normals.GetOutputPort(), crop_box)
    surface_actor = make_colored_actor(surface_clip.GetOutputPort(), lookup_table, shaded=True)
    renderer.AddActor(surface_actor)

    # --- three orthogonal cuts (slide 5.31), hidden at start ---
    slice_planes, slice_clips, slice_actors = {}, {}, {}
    for axis, normal in (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, 1))):
        plane = vtk.vtkPlane()
        plane.SetNormal(*normal)
        origin = [0.0, 0.0, 0.0]
        origin["xyz".index(axis)] = SLICE_START[dataset][axis]
        plane.SetOrigin(*origin)
        cutter = vtk.vtkCutter()
        cutter.SetInputData(grid)
        cutter.SetCutFunction(plane)
        slice_clip = make_crop_clip(cutter.GetOutputPort(), crop_box)
        actor = make_colored_actor(slice_clip.GetOutputPort(), slice_lookup_table, shaded=False)
        actor.SetVisibility(False)
        renderer.AddActor(actor)
        slice_planes[axis], slice_clips[axis], slice_actors[axis] = plane, slice_clip, actor

    renderer.AddViewProp(scalar_bar)

    # Start camera: CAMERA = focal point, direction from it to the camera, distance.
    setup = CAMERA[dataset]
    direction = np.asarray(setup["direction"], dtype=float)
    direction /= np.linalg.norm(direction)
    start_view = (setup["focal"], tuple(np.asarray(setup["focal"]) + setup["distance"] * direction),
                  (0.0, 0.0, 1.0))

    scene = {
        "dataset": dataset, "renderer": renderer, "crop_box": crop_box,
        "domain_bounds": grid.GetBounds(),
        # isosurface
        "contour": contour, "surface_clip": surface_clip, "surface_actor": surface_actor,
        # cuts, per axis "x" / "y" / "z"
        "slice_planes": slice_planes, "slice_clips": slice_clips, "slice_actors": slice_actors,
        # colors: current mode / source, and the result of update_color_range()
        "lookup_table": lookup_table, "slice_lookup_table": slice_lookup_table,
        "scalar_bar": scalar_bar,
        "color_state": {"mode": COLOR_MODES[0], "source": COLOR_SOURCES[0], "nodes": None,
                        "values": None, "used_source": None, "volume_cache": None},
        # all grid points, for the "volume" color source
        "grid_points": vtk_to_numpy(grid.GetPoints().GetData()),
        "grid_pressure": vtk_to_numpy(grid.GetPointData().GetArray("pressure")),
        "start_view": start_view,
    }
    set_view(scene, start_view)
    update_color_range(scene)
    return scene


def attach_to_render_window(scene, render_window):
    '''Put the scene's renderer into a render window (here: the one of the Qt widget).'''
    # Depth peeling draws see-through surfaces in the correct order (opacity
    # slider); it needs alpha bit planes and no multisampling.
    render_window.SetAlphaBitPlanes(1)
    render_window.SetMultiSamples(0)
    renderer = scene["renderer"]
    renderer.SetUseDepthPeeling(1)
    renderer.SetMaximumNumberOfPeels(10)
    renderer.SetOcclusionRatio(0.1)
    render_window.AddRenderer(renderer)


# ---------------------------------------------------------------- camera

def set_view(scene, view):
    '''Place the camera: view = (focal point, camera position, view-up direction).'''
    focal_point, position, view_up = view
    camera = scene["renderer"].GetActiveCamera()
    camera.SetFocalPoint(*focal_point)
    camera.SetPosition(*position)
    camera.SetViewUp(*view_up)
    scene["renderer"].ResetCameraClippingRange()


def frame_bounds(scene, bounds):
    '''Zoom the camera onto `bounds` (xmin, xmax, ymin, ymax, zmin, zmax), keeping its direction.'''
    scene["renderer"].ResetCamera(bounds)
    scene["renderer"].ResetCameraClippingRange()


# ---------------------------------------------------------------- isosurface

def get_isovalue(scene):
    '''The density value of the current isosurface.'''
    return scene["contour"].GetValue(0)


def set_isovalue(scene, value):
    '''Draw the isosurface for a new density value; return its number of (cropped) triangles.'''
    # Only the contour value changes; VTK re-runs contour -> normals -> clip.
    scene["contour"].SetValue(0, float(value))
    update_color_range(scene)          # colors come from the new surface
    scene["surface_clip"].Update()
    return scene["surface_clip"].GetOutput().GetNumberOfCells()


def uncropped_surface(scene):
    '''The whole isosurface, before cropping (what the check in mw3_2_core measures).'''
    scene["contour"].Update()
    return scene["contour"].GetOutput()


def set_surface_visible(scene, visible):
    '''Show or hide the isosurface.'''
    scene["surface_actor"].SetVisibility(visible)


def set_surface_opacity(scene, opacity):
    '''Opacity of the isosurface, 0.1 (see-through) .. 1.0 (solid).'''
    scene["surface_actor"].GetProperty().SetOpacity(opacity)


# ---------------------------------------------------------------- cuts

def set_cut_visible(scene, axis, visible):
    '''Show or hide the cut of one axis ("x" / "y" / "z").'''
    scene["slice_actors"][axis].SetVisibility(visible)
    if visible:
        scene["slice_clips"][axis].Update()


def set_cut_position(scene, axis, position):
    '''Move the cut of one axis to `position` (data units); a hidden cut is computed when shown.'''
    plane = scene["slice_planes"][axis]
    origin = list(plane.GetOrigin())
    origin["xyz".index(axis)] = float(position)
    plane.SetOrigin(*origin)
    if scene["slice_actors"][axis].GetVisibility():
        scene["slice_clips"][axis].Update()


def cut_visible(scene, axis):
    '''True if the cut of one axis is shown.'''
    return bool(scene["slice_actors"][axis].GetVisibility())


def set_cropped(scene, cropped):
    '''Crop surface and cuts to the area around the vehicle (True) or show the whole domain (False).'''
    dataset = scene["dataset"]
    scene["crop_box"].SetBounds(*(REGION[dataset] if cropped else scene["domain_bounds"]))
    update_color_range(scene)          # the color range may depend on the box


# ---------------------------------------------------------------- colors

def pressure_of(clip):
    '''Pressure values of one cropped part (surface or cut), or None if empty.'''
    clip.Update()
    pressure_array = clip.GetOutput().GetPointData().GetArray("pressure")
    if pressure_array is None or pressure_array.GetNumberOfTuples() == 0:
        return None
    return vtk_to_numpy(pressure_array)


def volume_pressure(scene):
    '''Pressure of all grid points inside the current crop box (cached per box).'''
    bounds = tuple(scene["crop_box"].GetBounds())
    color_state = scene["color_state"]
    cache = color_state["volume_cache"]
    if cache is None or cache[0] != bounds:
        points = scene["grid_points"]
        inside = np.ones(len(points), dtype=bool)
        for axis in range(3):
            inside &= (points[:, axis] >= bounds[2 * axis]) & (points[:, axis] <= bounds[2 * axis + 1])
        color_state["volume_cache"] = (bounds, scene["grid_pressure"][inside])
    return color_state["volume_cache"][1]


def update_color_range(scene):
    '''Set the viridis mapping from the surface or the cropped volume, never from the cuts.'''
    # Depends only on: isovalue, crop box, color mode, color source. Showing,
    # hiding or moving a cut therefore never changes any color.
    color_state = scene["color_state"]
    values, used_source = None, color_state["source"]
    if used_source == "surface":
        values = pressure_of(scene["surface_clip"])
        if values is None:
            used_source = "volume"          # empty surface: fall back to the volume
    if values is None:
        values = volume_pressure(scene)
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
    nodes = set_viridis_nodes(scene["lookup_table"], node_values)
    if nodes is None:
        return
    # Cuts: the same nodes, plus grey outside the source's min..max (OUTSIDE_COLOR).
    # A tiny step past each data end gives a sharp edge instead of a purple-to-grey
    # blend, because a color transfer function interpolates between its nodes.
    slice_lookup_table = scene["slice_lookup_table"]
    set_viridis_nodes(slice_lookup_table, node_values)
    data_min, data_max = float(values.min()), float(values.max())
    step = 1e-6 * max(data_max - data_min, abs(data_max), 1e-12)
    slice_lookup_table.AddRGBPoint(data_min, *viridis_rgb(0.0))
    slice_lookup_table.AddRGBPoint(data_min - step, *OUTSIDE_COLOR)
    slice_lookup_table.AddRGBPoint(data_max, *viridis_rgb(1.0))
    slice_lookup_table.AddRGBPoint(data_max + step, *OUTSIDE_COLOR)
    color_state.update(nodes=nodes, values=values, used_source=used_source)
    scene["scalar_bar"].SetTitle(title)


def color_detail_lines(scene):
    '''Text lines: mapped range, true range, clamped share, grey share of each visible cut.'''
    color_state = scene["color_state"]
    if color_state["nodes"] is None:
        return ["range     -"]
    node_values = color_state["nodes"][0]
    values = color_state["values"]
    clamped = 100.0 * np.mean((values < node_values[0]) | (values > node_values[-1]))
    lines = ["range     %.6g .. %.6g" % (node_values[0], node_values[-1]),
             "data      %.6g .. %.6g" % (values.min(), values.max()),
             "clamped   %.1f %% of the %s" % (clamped, color_state["used_source"])]
    for axis in "xyz":
        if cut_visible(scene, axis):
            slice_values = pressure_of(scene["slice_clips"][axis])
            if slice_values is not None:
                grey = 100.0 * np.mean((slice_values < values.min()) | (slice_values > values.max()))
                lines.append("grey      %.0f %% of cut %s" % (grey, axis))
    return lines
