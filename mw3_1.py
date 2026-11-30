import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

import mw1
import mw2_3

# Percentiles of the density that are used as STARTING values for the 3 isosurfaces.
# They are only a first guess. Use explore() to find really interesting values.
START_PERCENTILES = (1.0, 5.0, 99.0)

# After exploring, write the 3 values you picked here, e.g. {"car": [1.27, 1.30, 1.36], "train": [...]}
# If a dataset is None, the starting percentiles above are used.
CHOSEN_VALUES = {"car": None, "train": None}

# blue = low density, green = middle, red = high density
ISO_COLORS = [(0.2, 0.4, 1.0), (0.2, 0.8, 0.4), (1.0, 0.2, 0.2)]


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


def pick_values(values, dataset):
    '''
    Use the chosen isovalues if they were written into CHOSEN_VALUES, else the starting percentiles.
    '''
    if CHOSEN_VALUES.get(dataset) is not None:
        return [float(value) for value in CHOSEN_VALUES[dataset]]
    return [float(value) for value in np.percentile(values, START_PERCENTILES)]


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


def build_scene(grid, iso_values):
    '''
    MW.3.1: car/train surface + one isosurface for every density value + legend.
    '''
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.1, 0.1, 0.1)
    renderer.AddActor(make_object_actor(grid))

    legend_entries = []
    for index, value in enumerate(iso_values):
        color = ISO_COLORS[index % len(ISO_COLORS)]
        contour = make_contour(grid, value)
        triangles = contour.GetOutput().GetNumberOfCells()
        print(f"Isosurface density = {value:.6f}: {triangles} triangles")
        if triangles == 0:
            print("  -> empty, no point has this value. Choose another value.")
        renderer.AddActor(make_isosurface_actor(contour, color, 0.55))
        legend_entries.append((f"density = {value:.5f}", color))

    renderer.AddViewProp(mw2_3.make_legend(legend_entries))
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
    renderer.ResetCamera()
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

    iso_values = pick_values(values, dataset)
    print(f"\nIsovalues used: {[round(value, 6) for value in iso_values]}")

    renderer = build_scene(grid, iso_values)
    show(renderer, f"MW.3.1 - Density isosurfaces ({dataset})")


if __name__ == "__main__":
    main()