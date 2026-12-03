import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

# Same colors as the spheres in mw1.py, so color = which value.
# Shape = which value: sphere = pressure, cube = density.
PRESSURE_MIN_COLOR = (0.1, 0.3, 1.0)   # blue
PRESSURE_MAX_COLOR = (1.0, 0.1, 0.1)   # red
DENSITY_MIN_COLOR = (0.1, 0.9, 0.2)    # green
DENSITY_MAX_COLOR = (1.0, 0.6, 0.0)    # orange


def find_slice_min_and_max(slice_output, array_name):
    '''
    Find min and max of one value among the points of the slice (MW.2.3).
    The slice points come from vtkCutter, so only positions on the slice are searched.
    '''
    values = vtk_to_numpy(slice_output.GetPointData().GetArray(array_name))
    min_id = int(np.argmin(values))
    max_id = int(np.argmax(values))
    return (float(values[min_id]), slice_output.GetPoint(min_id),
            float(values[max_id]), slice_output.GetPoint(max_id))


def make_cube(position, size, color, opacity=1.0):
    '''
    Create one small colored cube marker. Black edges keep it visible on the viridis slice.
    opacity < 1 lets a smaller cube at the same position stay visible inside.
    '''
    cube = vtk.vtkCubeSource()
    cube.SetCenter(position)
    cube.SetXLength(size)
    cube.SetYLength(size)
    cube.SetZLength(size)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(cube.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(color)
    actor.GetProperty().SetOpacity(opacity)
    actor.GetProperty().EdgeVisibilityOn()
    actor.GetProperty().SetEdgeColor(0.0, 0.0, 0.0)
    actor.GetProperty().SetLineWidth(2)
    return actor


def make_legend(entries, position=(0.01, 0.70)):
    '''
    Legend box explaining markers.
    entries: (text, color) or (text, color, shape) with shape "square" (default) or "circle".
    A flat symbol at the origin is used (real marker data would be misplaced).
    '''
    square = vtk.vtkPlaneSource()
    square.SetOrigin(-0.5, -0.5, 0)
    square.SetPoint1(0.5, -0.5, 0)
    square.SetPoint2(-0.5, 0.5, 0)
    square.Update()

    circle = vtk.vtkRegularPolygonSource()
    circle.SetNumberOfSides(32)
    circle.SetRadius(0.5)
    circle.Update()

    legend = vtk.vtkLegendBoxActor()
    legend.SetNumberOfEntries(len(entries))
    for entry_id, entry in enumerate(entries):
        text, color = entry[0], entry[1]
        shape = entry[2] if len(entry) > 2 else "square"
        symbol = circle.GetOutput() if shape == "circle" else square.GetOutput()
        legend.SetEntry(entry_id, symbol, text, color)
    legend.UseBackgroundOn()
    legend.SetBackgroundColor(0.15, 0.15, 0.15)
    legend.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    legend.GetPositionCoordinate().SetValue(*position)
    legend.GetPosition2Coordinate().SetCoordinateSystemToNormalizedViewport()
    legend.GetPosition2Coordinate().SetValue(0.30, 0.28)
    return legend


def make_sphere(position, radius, color):
    '''
    Create one small colored sphere marker (used for the pressure).
    '''
    sphere = vtk.vtkSphereSource()
    sphere.SetCenter(position)
    sphere.SetRadius(radius)
    sphere.SetThetaResolution(24)
    sphere.SetPhiResolution(24)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(sphere.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(color)
    return actor


def add_slice_feature_markers(renderer, pressure_slice_output, density_slice_output, size_factor=0.03):
    '''
    MW.2.3: detect min/max of pressure and density in the slice shown in mw2.py.
    Pressure = sphere, density = cube.
    Returns the added actors, so mw2.py can remove them when the slice is moved.
    '''
    # marker size based on the slice size, not the whole data set (the data set is much larger)
    bounds = pressure_slice_output.GetBounds()
    diagonal = np.sqrt((bounds[1] - bounds[0]) ** 2 +
                       (bounds[3] - bounds[2]) ** 2 +
                       (bounds[5] - bounds[4]) ** 2)
    size = size_factor * diagonal

    p_min, p_min_pos, p_max, p_max_pos = find_slice_min_and_max(pressure_slice_output, "pressure")
    d_min, d_min_pos, d_max, d_max_pos = find_slice_min_and_max(density_slice_output, "density")

    markers = [
        ("slice max pressure", p_max, p_max_pos, PRESSURE_MAX_COLOR),
        ("slice min pressure", p_min, p_min_pos, PRESSURE_MIN_COLOR),
        ("slice max density", d_max, d_max_pos, DENSITY_MAX_COLOR),
        ("slice min density", d_min, d_min_pos, DENSITY_MIN_COLOR),
    ]

    print("\nMW.2.3 - Features in the slice")
    print("=" * 30)
    entries = []
    props = []
    for text, value, position, color in markers:
        # Pressure and density extremes can lie on the same point (e.g. train).
        # Pressure = small solid sphere, density = larger transparent cube around it,
        # so both stay visible even when they overlap.
        if "pressure" in text:
            props.append(make_sphere(position, size * 0.3, color))
            entries.append((f"{text} ({value:.6g})", color, "circle"))
        else:
            props.append(make_cube(position, size * 1.3, color, opacity=0.45))
            entries.append((f"{text} ({value:.6g})", color, "square"))
        print(f"{text}: {value:.6f} at {position}")

    props.append(make_legend(entries, position=(0.01, 0.11)))
    for prop in props:
        renderer.AddViewProp(prop)
    return props
