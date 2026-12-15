# MW.3.2 Colored isosurface: the MW.3.1 picture, with the pressure color-coded on it.
#   - the same 3 interesting density isosurfaces as MW.3.1 (Low / Wrap / High)
#   - the pressure color-coded on them with viridis
#   - an expressive color bar as legend
# Everything except the colors (vehicle, labels, flow arrow, camera, window) is
# taken from mw3_1.py, so MW.3.1 and MW.3.2 always show the same surfaces.
#
# Pipeline per surface (data -> pixel):
#   density grid + pressure array
#     -> vtkContourFilter (density == isovalue)  = the isosurface (marching cubes)
#     -> vtkClipPolyData (box REGION)            = only the area around the vehicle
#     -> vtkPolyDataNormals                      = smooth shading
#     -> vtkPolyDataMapper (colors by "pressure", viridis lookup table)
#     -> vtkActor -> vtkRenderer (+ vtkScalarBarActor = the color bar)
#
# The interactive explorer that grew out of this task (presets, cuts, color modes,
# pressure profiles along the body) answers the persona questions and therefore
# lives in MW.4: mw4_app.py, mw4_pipeline.py, mw4_analysis.py.
#
# Shared with MW.3.1 and MW.4, so all three always show the same values. Keep them here:
#   ISOVALUE, REGION, CAMERA      (read as mw3_2.ISOVALUE, ...)
#   interesting_isovalues()       the rule for the three interesting density values

import sys

import vtk
from vtk.util.numpy_support import vtk_to_numpy

import mw1
import mw2

# The "wrap" value, chosen by contouring candidates and comparing the results:
#   train: 0.99 -> a tube that follows the whole train; the nose region is clearly
#                  low pressure. 0.98 gives only fragments, 1.005 a blob at the nose.
#   car:   1.29 -> shows the car body (roof, flanks, wheel arches) plus the wake;
#                  1.27 gives only small fragments, 1.285 mostly floor and wheels.
ISOVALUE = {"train": 0.99, "car": 1.29}

# Area around the vehicle (xmin, xmax, ymin, ymax, zmin, zmax). The CFD domain is
# huge (train: 100000 wide) and the vehicle small; far away the isosurface only
# forms thin sheets along the floor that would make the vehicle look tiny.
REGION = {
    "train": (-3000.0, 47000.0, -6000.0, 6000.0, 0.0, 9000.0),
    "car": (-1500.0, 5000.0, 0.0, 3500.0, -337.0, 2500.0),
}

# Camera: (focal point, direction from focal point to camera, distance).
# We look at the vehicle from its left side, slightly from above and the front.
CAMERA = {
    "train": {"focal": (22000.0, 0.0, 2000.0), "direction": (-0.6, -1.0, 0.4), "distance": 100000.0},
    "car": {"focal": (1400.0, 500.0, 500.0), "direction": (-0.6, -1.0, 0.5), "distance": 9000.0},
}

# Color range = the global min .. max of the pressure in the whole data set, nothing
# cut off. One color bar for all three surfaces, so their colors can be compared:
# Low lies at low pressure (purple end), High at high pressure (yellow end).

# Train values are normalized (~1.0), car values are in Pa (~100000).
LABEL_FORMAT = {"train": "%.4f", "car": "%.0f"}


def interesting_isovalues(density, pressure, dataset):
    '''
    MW.3.1 / MW.3.2: the three interesting density values (one rule for all tasks).
    '''
    #low : 5 % of the density range above the minimum -> a small surface where the
    #      air is thinnest (accelerated around an edge)
    #wrap: ISOVALUE -> one skin around the whole vehicle and its wake
    #high: the density AT the point of maximum pressure -> the surface passes through
    #      that point; most of it lies where the air hits the front of the vehicle
    return {
        "low": float(density.min() + 0.05 * (density.max() - density.min())),
        "wrap": float(ISOVALUE[dataset]),
        "high": float(density[pressure.argmax()]),
    }


def load_density_grid_with_pressure(dataset):
    '''
    MW.3.2: read the density grid and copy the pressure array into it.
    '''
    # The contour filter works on ONE grid: it finds the surface from the density
    # and interpolates every other point array (here: pressure) onto the surface.
    # Pressure is stored in a separate file, so we add its array to the density grid.
    # That is only valid because both files have the same points in the same order.
    pressure_file, density_file = mw1.get_file_paths(dataset)
    density_grid = mw1.read_vtu(density_file)
    pressure_grid = mw1.read_vtu(pressure_file)
    #VTK does not raise on a missing / unreadable file, it returns an empty grid
    if density_grid.GetNumberOfPoints() == 0 or pressure_grid.GetNumberOfPoints() == 0:
        raise RuntimeError(f"Could not read the {dataset} data files")

    density_points = vtk_to_numpy(density_grid.GetPoints().GetData())
    pressure_points = vtk_to_numpy(pressure_grid.GetPoints().GetData())
    if density_points.shape != pressure_points.shape or not (density_points == pressure_points).all():
        raise RuntimeError("Pressure and density grids do not share the same points")

    density_grid.GetPointData().AddArray(pressure_grid.GetPointData().GetArray("pressure"))
    #the contour filter uses the ACTIVE scalars; make sure that is the density
    density_grid.GetPointData().SetActiveScalars("density")
    return density_grid


def make_pressure_actor(surface, lookup_table, opacity):
    '''
    MW.3.2: color one isosurface by pressure with viridis (instead of one flat MW.3.1 color).
    '''
    #normals make the shading smooth instead of showing every flat triangle
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(surface.GetOutputPort())

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    mapper.SetLookupTable(lookup_table)
    #the range is set once on the lookup table, shared by all three surfaces
    mapper.UseLookupTableScalarRangeOn()
    #On an isosurface the density is constant (that is what an isosurface is), so
    #we color by the OTHER array, the pressure.
    mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectColorArray("pressure")

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetOpacity(opacity)
    #a little shading shows the 3D shape, but not so much that colors get dark
    actor.GetProperty().SetAmbient(0.55)
    actor.GetProperty().SetDiffuse(0.45)
    return actor


def make_scalar_bar(lookup_table, dataset):
    '''
    MW.3.2: expressive color bar: what is shown, where the range comes from, readable labels.
    '''
    scalar_bar = vtk.vtkScalarBarActor()
    scalar_bar.SetLookupTable(lookup_table)
    unit = "Pa" if dataset == "car" else "normalized"
    scalar_bar.SetTitle(f"Pressure ({unit})\nwhole data set\nmin - max")
    scalar_bar.SetNumberOfLabels(6)
    scalar_bar.SetLabelFormat(LABEL_FORMAT[dataset])
    #lower left: the upper right holds the MW.3.1 flow arrow and labels
    scalar_bar.SetPosition(0.01, 0.04)
    scalar_bar.SetWidth(0.12)
    scalar_bar.SetHeight(0.66)
    scalar_bar.UnconstrainedFontSizeOn()
    scalar_bar.GetTitleTextProperty().SetFontSize(15)
    scalar_bar.GetLabelTextProperty().SetFontSize(14)
    scalar_bar.GetTitleTextProperty().SetColor(1.0, 1.0, 1.0)
    scalar_bar.GetLabelTextProperty().SetColor(1.0, 1.0, 1.0)
    return scalar_bar


def build_scene(dataset):
    '''
    MW.3.2: the MW.3.1 scene (same 3 surfaces, vehicle, labels, camera), colored by pressure.
    '''
    #Imported here, not at the top: mw3_1 imports this file (for ISOVALUE, REGION,
    #CAMERA), so a top-level import would be circular. Inside the function both
    #modules are already loaded.
    import mw3_1

    grid = load_density_grid_with_pressure(dataset)
    density = vtk_to_numpy(grid.GetPointData().GetArray("density"))
    pressure = vtk_to_numpy(grid.GetPointData().GetArray("pressure"))
    isovalues = interesting_isovalues(density, pressure, dataset)

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.1, 0.1, 0.1)
    renderer.AddActor(mw3_1.make_object_actor(grid))   #grey vehicle, as in MW.3.1

    #the same surfaces as MW.3.1: same values, same cropping
    surfaces = []
    for key in mw3_1.PRESET_ORDER:
        name, meaning, opacity = mw3_1.ISO_MEANINGS[dataset][key]
        surface = mw3_1.crop_to_vehicle(mw3_1.make_contour(grid, isovalues[key]), dataset)
        triangles = surface.GetOutput().GetNumberOfCells()
        print(f"{name:6s} density = {isovalues[key]:.4f}: {meaning} ({triangles} triangles)")
        if triangles > 0:
            surfaces.append((key, name, meaning, opacity, surface))

    #one global viridis color range for all three surfaces: the whole data set's pressure
    low, high = float(pressure.min()), float(pressure.max())
    print(f"Pressure colors: {low:.6f} to {high:.6f} (min - max of the whole data set)")
    lookup_table = mw2.make_viridis_table()   #viridis from Matplotlib, as in MW.2.1
    lookup_table.SetRange(low, high)

    for index, (key, name, meaning, opacity, surface) in enumerate(surfaces):
        renderer.AddActor(make_pressure_actor(surface, lookup_table, opacity))
        #white labels: the surfaces are colored by pressure now, not by a fixed color
        offset = mw3_1.LABEL_OFFSETS[index % len(mw3_1.LABEL_OFFSETS)]
        renderer.AddViewProp(mw3_1.make_label(f"{name} {isovalues[key]:.4f}",
                                              mw3_1.find_label_point(surface), (1.0, 1.0, 1.0), offset))

    #what each surface means (MW.3.1 shows this in its color legend; here the colors
    #are the pressure, so it is plain text in the upper left corner)
    meanings = vtk.vtkTextActor()
    meanings.SetInput("\n".join(f"{name} {isovalues[key]:.4f}: {meaning}"
                                for key, name, meaning, _, _ in surfaces)
                      + f"\ngrey: {dataset} surface")
    meanings.GetTextProperty().SetFontSize(15)
    meanings.GetTextProperty().SetColor(1.0, 1.0, 1.0)
    meanings.GetTextProperty().SetVerticalJustificationToTop()
    meanings.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    meanings.GetPositionCoordinate().SetValue(0.01, 0.93)
    renderer.AddViewProp(meanings)

    renderer.AddViewProp(make_scalar_bar(lookup_table, dataset))
    arrow, arrow_label = mw3_1.make_flow_arrow(grid)
    renderer.AddActor(arrow)
    renderer.AddViewProp(arrow_label)
    renderer.AddViewProp(mw3_1.make_title(f"MW.3.2 Pressure on the density isosurfaces - {dataset}"))
    mw3_1.set_camera(renderer, dataset)
    return renderer


def main(dataset="train"):
    '''
    Run MW.3.2 for the train or car dataset; blocks until the window is closed.
    '''
    if dataset not in ("train", "car"):
        raise ValueError("dataset must be 'train' or 'car'")
    import mw3_1   #see build_scene: avoids a circular import
    mw3_1.show(build_scene(dataset), f"MW.3.2 - Colored isosurfaces ({dataset})")


if __name__ == "__main__":
    # python mw3_2.py car  -> dataset from the command line
    main(sys.argv[1] if len(sys.argv) > 1 else "train")
