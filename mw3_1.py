import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

import mw1
import mw2_3
import mw3_2  #only to read the shared isovalue rule, REGION and CAMERA (same as MW.3.2 and MW.4)

# Percentiles of the density that are used as STARTING values for the 3 isosurfaces.
# They are only a first guess. Use explore() to find really interesting values.
START_PERCENTILES = (1.0, 5.0, 99.0)

# blue = low density, green = middle, red = high density
ISO_COLORS = [(0.2, 0.4, 1.0), (0.2, 0.8, 0.4), (1.0, 0.2, 0.2)]

# The 3 interesting isovalues are the START values of the presets in MW.4 (mw4_analysis.py),
# computed in the same way (MW.4 then moves low / high a little toward the ambient density,
# until the small surface is resolved by enough grid cells):
#   low  : density.min() + 5% of the density range
#          -> small surface around the lowest density = air is accelerated around an edge
#   wrap : mw3_2.ISOVALUE (car 1.29, train 0.99), close to the median density
#          -> one skin that wraps the whole vehicle and shows the wake behind it
#   high : density at the point of maximum pressure
#          -> air hits the front and is compressed = stagnation zone
# The flow goes in +x direction (front of the vehicle = small x).
# Resulting values: car   low 1.2627  wrap 1.2900  high 1.3005
#                   train low 0.9441  wrap 0.9900  high 1.0213
# Each entry: preset name -> (short name, meaning, opacity). The big wrap surface is more
# transparent, otherwise it hides the other two.
ISO_MEANINGS = {
    "car": {
        "low": ("Low", "acceleration zone (front wheel arch / bumper corner)", 0.8),
        "wrap": ("Wrap", "flow around the whole car + wake", 0.2),
        "high": ("High", "stagnation zone (front bumper)", 0.8),
    },
    "train": {
        "low": ("Low", "acceleration zone (upper edge of the nose)", 0.8),
        "wrap": ("Wrap", "flow around the whole train + wake", 0.2),
        "high": ("High", "stagnation zone (tip of the nose)", 0.8),
    },
}
PRESET_ORDER = ("low", "wrap", "high")  #same color order: blue, green, red


def load_density_grid(dataset):
    '''
    Read only the density file (MW.3.1 does not need the pressure).
    '''
    _, density_file = mw1.get_file_paths(dataset)
    grid = mw1.read_vtu(density_file)
    #the contour filter works on the active scalars
    grid.GetPointData().SetActiveScalars("density")
    return grid


def get_density_array(grid):
    '''
    Density values of all points as a fast Numpy array.
    '''
    return vtk_to_numpy(grid.GetPointData().GetArray("density"))


def print_density_percentiles(values):
    '''
    Show how the density values are distributed. This helps to choose isovalues:
    values close to the median are the "normal" air, values far from it are special regions.
    '''
    percentiles = [0, 0.1, 1, 5, 25, 50, 75, 95, 99, 99.9, 100]
    results = np.percentile(values, percentiles)
    print("\nDensity distribution")
    print("-" * 20)
    for percentile, result in zip(percentiles, results):
        print(f"  {percentile:5.1f}% of the points are below {result:.6f}")


def compute_presets(values, dataset):
    '''
    The 3 interesting isovalues (rule: mw3_2.interesting_isovalues, shared with MW.3.2 and MW.4).
    The "high" value needs the pressure (density at the point of maximum pressure).
    '''
    pressure_file, _ = mw1.get_file_paths(dataset)
    pressure_grid = mw1.read_vtu(pressure_file)
    pressure = vtk_to_numpy(pressure_grid.GetPointData().GetArray("pressure"))
    if len(pressure) != len(values):
        raise RuntimeError("Pressure and density grids do not have the same points")
    #the rule lives in mw3_2, so MW.3.1, MW.3.2 and MW.4 always use the same values
    return mw3_2.interesting_isovalues(values, pressure, dataset)


def pick_values(values, dataset):
    '''
    The 3 isovalues (start values of the MW.4 presets) with their name, meaning and opacity.
    Returns a list of (value, name, meaning, opacity) in the order low, wrap, high.
    '''
    presets = compute_presets(values, dataset)
    return [(presets[key],) + ISO_MEANINGS[dataset][key] for key in PRESET_ORDER]


def make_contour(grid, value):
    '''
    Create the isosurface: all places where the density is exactly equal to value.
    '''
    contour = vtk.vtkContourFilter()
    contour.SetInputData(grid)
    contour.SetValue(0, value)
    contour.ComputeScalarsOff()
    #scalar tree = faster when the value is changed many times (explore mode)
    contour.UseScalarTreeOn()
    contour.Update()
    return contour


def crop_to_vehicle(contour, dataset):
    '''
    Keep only the part of the isosurface inside the area around the vehicle (same box as MW.3.2).
    On the car a few thin strips along the floor run to the end of the huge domain;
    without cropping the camera zooms out so far that the car is tiny.
    '''
    box = vtk.vtkBox()
    box.SetBounds(*mw3_2.REGION[dataset])
    clip = vtk.vtkClipPolyData()
    clip.SetInputConnection(contour.GetOutputPort())
    clip.SetClipFunction(box)
    clip.InsideOutOn()  #keep what is INSIDE the box
    clip.Update()
    return clip


def make_isosurface_actor(contour, color, opacity):
    '''
    Smooth, colored and half transparent surface from the contour filter.
    '''
    #normals make the surface look smooth instead of made of flat triangles
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(contour.GetOutputPort())
    normals.SetFeatureAngle(60.0)
    normals.SplittingOff()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    mapper.ScalarVisibilityOff()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(color)
    actor.GetProperty().SetOpacity(opacity)
    return actor


def make_object_actor(grid):
    '''
    Gray surface of the car/train, so we can see where the isosurfaces are around it.
    The outer surface of the grid = the 6 faces of the box around the air + the car/train.
    Surface cells that do not lie on the box faces belong to the car/train.
    '''
    surface = vtk.vtkDataSetSurfaceFilter()
    surface.SetInputData(grid)
    surface.Update()
    surface_poly = surface.GetOutput()

    centers = vtk.vtkCellCenters()
    centers.SetInputData(surface_poly)
    centers.Update()
    points = vtk_to_numpy(centers.GetOutput().GetPoints().GetData())

    bounds = np.array(grid.GetBounds())
    tolerance = 1e-4 * (bounds[1::2] - bounds[0::2]).max()
    on_box = np.zeros(len(points), dtype=bool)
    for axis in range(3):
        on_box |= np.abs(points[:, axis] - bounds[2 * axis]) < tolerance
        on_box |= np.abs(points[:, axis] - bounds[2 * axis + 1]) < tolerance

    is_object = numpy_to_vtk((~on_box).astype(np.uint8))
    is_object.SetName("is_object")
    surface_poly.GetCellData().AddArray(is_object)

    threshold = vtk.vtkThreshold()
    threshold.SetInputData(surface_poly)
    threshold.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_CELLS, "is_object")
    try:
        threshold.SetLowerThreshold(0.5)
        threshold.SetUpperThreshold(1.5)
        threshold.SetThresholdFunction(vtk.vtkThreshold.THRESHOLD_BETWEEN)
    except AttributeError:
        threshold.ThresholdBetween(0.5, 1.5)  #older VTK versions
    threshold.Update()

    mapper = vtk.vtkDataSetMapper()
    mapper.SetInputConnection(threshold.GetOutputPort())
    mapper.ScalarVisibilityOff()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.75, 0.75, 0.8)
    return actor


def find_label_point(contour):
    '''
    Point where the label of an isosurface points to.
    Take the biggest connected piece of the surface and use its surface point closest to its center,
    so the label arrow really ends ON the surface.
    '''
    connectivity = vtk.vtkPolyDataConnectivityFilter()
    connectivity.SetInputConnection(contour.GetOutputPort())
    connectivity.SetExtractionModeToLargestRegion()
    clean = vtk.vtkCleanPolyData()  #removes the points that are not used by the largest piece
    clean.SetInputConnection(connectivity.GetOutputPort())
    clean.Update()
    points = vtk_to_numpy(clean.GetOutput().GetPoints().GetData())
    center = points.mean(axis=0)
    return points[np.argmin(np.linalg.norm(points - center, axis=1))]


# Where the label text is placed relative to the point it points to (pixels: right, up).
# Different directions for low / wrap / high, so the labels do not overlap.
LABEL_OFFSETS = [(-100, 170), (150, 150), (-40, -170)]


def make_label(text, position, color, offset):
    '''
    Text box with an arrow that points to a 3D position.
    '''
    caption = vtk.vtkCaptionActor2D()
    caption.SetCaption(text)
    caption.SetAttachmentPoint(*position)
    caption.SetPosition(*offset)
    caption.BorderOn()
    caption.LeaderOn()
    caption.ThreeDimensionalLeaderOff()  #flat 2D arrow, always visible
    caption.SetLeaderGlyphSize(0.015)
    caption.GetTextActor().SetTextScaleModeToNone()  #fixed font size instead of filling the box
    caption.GetCaptionTextProperty().SetColor(color)
    caption.GetCaptionTextProperty().SetFontSize(15)
    caption.GetCaptionTextProperty().BoldOn()
    caption.GetCaptionTextProperty().ShadowOff()
    caption.GetCaptionTextProperty().ItalicOff()
    caption.GetProperty().SetColor(color)  #color of the arrow and the border
    caption.GetProperty().SetLineWidth(2)
    caption.SetWidth(0.13)
    caption.SetHeight(0.04)
    return caption


def make_flow_arrow(grid):
    '''
    White arrow above the front of the car/train that shows the flow direction (+x).
    '''
    object_bounds = make_object_actor(grid).GetMapper().GetInput().GetBounds()
    height = object_bounds[5] - object_bounds[4]
    length = min(0.3 * (object_bounds[1] - object_bounds[0]), 2.0 * height)  #train is very long
    start = (object_bounds[0],
             0.5 * (object_bounds[2] + object_bounds[3]),
             object_bounds[5] + 0.6 * height)

    arrow = vtk.vtkArrowSource()
    transform = vtk.vtkTransform()
    transform.Translate(start)
    transform.Scale(length, length, length)  #vtkArrowSource points in +x with length 1
    transform_filter = vtk.vtkTransformPolyDataFilter()
    transform_filter.SetInputConnection(arrow.GetOutputPort())
    transform_filter.SetTransform(transform)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(transform_filter.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(1, 1, 1)

    label = vtk.vtkBillboardTextActor3D()
    label.SetInput("flow direction")
    label.SetPosition(start[0], start[1], start[2] + 0.4 * length)
    label.GetTextProperty().SetFontSize(16)
    label.GetTextProperty().SetColor(1, 1, 1)
    return actor, label


def make_title(text):
    title = vtk.vtkTextActor()
    title.SetInput(text)
    title.GetTextProperty().SetFontSize(20)
    title.GetTextProperty().BoldOn()
    title.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    title.GetPositionCoordinate().SetValue(0.01, 0.95)
    return title


# The car data is only one half of the car (y >= 0, y = 0 is the middle plane). The low-density
# surface lies on the OUTER side (y ~ 860), so for the car we look from +y instead of -y,
# otherwise the car hides it. Focal point and distance stay the same as in MW.3.2.
CAMERA_DIRECTION = {"car": (-0.6, 1.0, 0.5)}


def set_camera(renderer, dataset):
    '''
    Same view as MW.3.2: from the side of the vehicle, slightly from above and the front.
    '''
    setup = mw3_2.CAMERA[dataset]
    focal = np.array(setup["focal"])
    direction = np.array(CAMERA_DIRECTION.get(dataset, setup["direction"]), dtype=float)
    direction /= np.linalg.norm(direction)
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(*focal)
    camera.SetPosition(*(focal + setup["distance"] * direction))
    camera.SetViewUp(0.0, 0.0, 1.0)
    renderer.ResetCameraClippingRange()


def build_scene(grid, iso_settings, dataset):
    '''
    MW.3.1: car/train surface + one isosurface for every density value.
    Every isosurface gets a label arrow that says what it shows, plus a legend and a flow arrow.
    '''
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.1, 0.1, 0.1)
    renderer.AddActor(make_object_actor(grid))

    legend_entries = []
    for index, (value, name, meaning, opacity) in enumerate(iso_settings):
        color = ISO_COLORS[index % len(ISO_COLORS)]
        surface = crop_to_vehicle(make_contour(grid, value), dataset)
        triangles = surface.GetOutput().GetNumberOfCells()
        print(f"{name:6s} density = {value:.4f}: {meaning} ({triangles} triangles)")
        if triangles == 0:
            print("  -> empty, no point has this value. Choose another value.")
            continue
        renderer.AddActor(make_isosurface_actor(surface, color, opacity))
        offset = LABEL_OFFSETS[index % len(LABEL_OFFSETS)]
        renderer.AddViewProp(make_label(f"{name} {value:.4f}", find_label_point(surface), color, offset))
        legend_entries.append((f"{name} {value:.4f}: {meaning}", color))

    legend_entries.append((f"gray: {dataset} surface", (0.75, 0.75, 0.8)))
    legend = mw2_3.make_legend(legend_entries)
    legend.GetPositionCoordinate().SetValue(0.01, 0.74)
    legend.GetPosition2Coordinate().SetValue(0.47, 0.18)
    renderer.AddViewProp(legend)

    arrow, arrow_label = make_flow_arrow(grid)
    renderer.AddActor(arrow)
    renderer.AddViewProp(arrow_label)
    renderer.AddViewProp(make_title(f"MW.3.1 Density isosurfaces - {dataset}"))
    set_camera(renderer, dataset)
    return renderer


def show(renderer, title):
    window = vtk.vtkRenderWindow()
    window.SetWindowName(title)
    window.SetSize(1100, 800)
    #depth peeling = correct drawing of several transparent surfaces behind each other
    window.SetMultiSamples(0)
    window.SetAlphaBitPlanes(1)
    renderer.SetUseDepthPeeling(1)
    renderer.SetMaximumNumberOfPeels(10)
    renderer.SetOcclusionRatio(0.0)
    window.AddRenderer(renderer)

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    #camera was already set in build_scene (same view as MW.3.2), so no ResetCamera here
    window.Render()
    interactor.Start()


def explore(dataset="car"):
    '''
    Helper to SEARCH interesting density values (second bullet of MW.3.1).
    One isosurface with a slider for the density value.
    The surface is updated when the mouse button is released (a big grid needs a moment).
    '''
    grid = load_density_grid(dataset)
    values = get_density_array(grid)
    print_density_percentiles(values)
    low, high = np.percentile(values, [0.1, 99.9])
    start = float(np.percentile(values, START_PERCENTILES[0]))

    contour = make_contour(grid, start)
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.1, 0.1, 0.1)
    renderer.AddActor(make_object_actor(grid))
    renderer.AddActor(make_isosurface_actor(contour, ISO_COLORS[0], 0.55))

    info = vtk.vtkTextActor()
    info.GetTextProperty().SetFontSize(20)
    info.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    info.GetPositionCoordinate().SetValue(0.02, 0.93)
    info.SetInput(f"density = {start:.5f}   triangles = {contour.GetOutput().GetNumberOfCells()}")
    renderer.AddViewProp(info)

    window = vtk.vtkRenderWindow()
    window.SetWindowName(f"MW.3.1 - explore density isovalue ({dataset})")
    window.SetSize(1100, 800)
    window.AddRenderer(renderer)
    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)

    representation = vtk.vtkSliderRepresentation2D()
    representation.SetMinimumValue(float(low))
    representation.SetMaximumValue(float(high))
    representation.SetValue(start)
    representation.SetTitleText("density isovalue")
    representation.SetLabelFormat("%.5f")
    representation.GetPoint1Coordinate().SetCoordinateSystemToNormalizedDisplay()
    representation.GetPoint1Coordinate().SetValue(0.2, 0.07)
    representation.GetPoint2Coordinate().SetCoordinateSystemToNormalizedDisplay()
    representation.GetPoint2Coordinate().SetValue(0.8, 0.07)
    representation.GetTitleProperty().SetColor(1, 1, 1)
    representation.GetLabelProperty().SetColor(1, 1, 1)

    slider = vtk.vtkSliderWidget()
    slider.SetInteractor(interactor)
    slider.SetRepresentation(representation)
    slider.EnabledOn()

    def update_isosurface(widget, event):
        value = widget.GetRepresentation().GetValue()
        contour.SetValue(0, value)
        contour.Update()
        info.SetInput(f"density = {value:.5f}   triangles = {contour.GetOutput().GetNumberOfCells()}")
        window.Render()

    slider.AddObserver("EndInteractionEvent", update_isosurface)

    renderer.ResetCamera()
    window.Render()
    interactor.Start()


def main(dataset="car"):
    '''
    Run MW.3.1 for the train or car dataset: 3 isosurfaces of the density.
    '''
    grid = load_density_grid(dataset)
    values = get_density_array(grid)
    print_density_percentiles(values)

    iso_settings = pick_values(values, dataset)
    print("\nIsosurfaces")
    print("-" * 20)

    renderer = build_scene(grid, iso_settings, dataset)
    show(renderer, f"MW.3.1 - Density isosurfaces ({dataset})")


if __name__ == "__main__":
    main()