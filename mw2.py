import numpy as np
import vtk
import matplotlib as mpl

import mw1
import mw2_3


def make_viridis_table():
    '''
    Create a VTK lookup table from Matplotlib's viridis color map
    '''
    color_map = mpl.colormaps["viridis"]

    table = vtk.vtkLookupTable()
    table.SetNumberOfTableValues(256)
    table.Build()

    for color_id in range(256):
        red, green, blue, alpha = color_map(color_id / 255)
        table.SetTableValue(color_id, red, green, blue, alpha)
        #takes rgb from each position in the colormap from matplotlib
    return table


def make_slice(grid, x_position):
    '''
    Create a slice orthogonal (perpendicular) to the x driving direction
    '''
    plane = vtk.vtkPlane() 
    plane.SetOrigin(x_position, 0.0, 0.0)
    plane.SetNormal(1.0, 0.0, 0.0) 
    #normal points along the x axis (driving direction), yz is the plane

    cutter = vtk.vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(grid)
    cutter.Update()
    #cutter finds where the plane intersects the grid, which is what we need.
    return cutter


def add_density_contours(renderer, density_slice, density_min, density_max):
    '''
    Draw 10 density isolines and label one point on each line
    '''
    contour = vtk.vtkContourFilter()
    contour.SetInputConnection(density_slice.GetOutputPort())

    #Create 10 evenly spaced values for the lines.
    values = np.linspace(density_min, density_max, 10) 
    for contour_id, value in enumerate(values):
        contour.SetValue(contour_id, value)
    contour.Update()

    contour_mapper = vtk.vtkPolyDataMapper()
    contour_mapper.SetInputConnection(contour.GetOutputPort())
    contour_mapper.ScalarVisibilityOff()

    contour_actor = vtk.vtkActor()
    contour_actor.SetMapper(contour_mapper)
    contour_actor.GetProperty().SetColor(0.05, 0.05, 0.05)
    contour_actor.GetProperty().SetLineWidth(2)
    renderer.AddActor(contour_actor)

    #Make one small label for each contour value.
    for contour_id, value in enumerate(values):
        one_contour = vtk.vtkContourFilter()
        one_contour.SetInputConnection(density_slice.GetOutputPort())
        one_contour.SetValue(0, value)
        one_contour.Update()

        output = one_contour.GetOutput()
        if output.GetNumberOfPoints() == 0:
            continue

        label = vtk.vtkTextActor3D()
        label.SetInput(f"{value:.2f}")
        label.SetPosition(output.GetPoint(0))
        label.GetTextProperty().SetColor(0.05, 0.05, 0.05)
        label.GetTextProperty().SetFontSize(16)
        renderer.AddActor(label)


def show_slice(pressure_grid, density_grid):
    '''
    Show the bounding box, pressure slice, and density contours
    '''
    #the slice is placed halfway through the data set so it intersects it
    bounds = pressure_grid.GetBounds()
    x_position = (bounds[0] + bounds[1]) / 2

    pressure_values = mw1.get_values(pressure_grid, "pressure")
    density_values = mw1.get_values(density_grid, "density")

    pressure_slice = make_slice(pressure_grid, x_position)
    density_slice = make_slice(density_grid, x_position)

    pressure_min = float(np.min(pressure_values))
    pressure_max = float(np.max(pressure_values))
    density_min = float(np.min(density_values))
    density_max = float(np.max(density_values))

    #color the slice using the pressure values and the viridis color map
    pressure_mapper = vtk.vtkPolyDataMapper()
    pressure_mapper.SetInputConnection(pressure_slice.GetOutputPort())
    pressure_mapper.SetLookupTable(make_viridis_table())
    pressure_mapper.SetScalarRange(pressure_min, pressure_max)

    pressure_actor = vtk.vtkActor()
    pressure_actor.SetMapper(pressure_mapper)

    #vtkOutlineFilter turns the data set's bounds into 12 visible lines
    outline = vtk.vtkOutlineFilter()
    outline.SetInputData(pressure_grid)
    outline_mapper = vtk.vtkPolyDataMapper()
    outline_mapper.SetInputConnection(outline.GetOutputPort())
    outline_actor = vtk.vtkActor()
    outline_actor.SetMapper(outline_mapper)
    outline_actor.GetProperty().SetColor(0.9, 0.9, 0.9)
    outline_actor.GetProperty().SetLineWidth(2)

    #show the data set surface behind the slice
    surface_mapper = vtk.vtkDataSetMapper()
    surface_mapper.SetInputData(pressure_grid)
    surface_mapper.ScalarVisibilityOff()
    surface_actor = vtk.vtkActor()
    surface_actor.SetMapper(surface_mapper)
    surface_actor.GetProperty().SetColor(0.55, 0.65, 0.75)
    surface_actor.GetProperty().SetOpacity(0.15)

    #add the previous mw1 visualization together with the new slice
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.1, 0.1, 0.1)
    renderer.AddActor(surface_actor)
    renderer.AddActor(outline_actor)
    renderer.AddActor(pressure_actor)
    add_density_contours(renderer, density_slice, density_min, density_max)
    mw2_3.add_slice_feature_markers(renderer, pressure_grid, density_grid, x_position)   # ← 2.3: add min/max markers for pressure and density

    #the scalar bar explains the pressure colors on the slice
    scalar_bar = vtk.vtkScalarBarActor()
    scalar_bar.SetLookupTable(pressure_mapper.GetLookupTable())
    scalar_bar.SetTitle("Pressure")
    scalar_bar.SetNumberOfLabels(5)
    renderer.AddViewProp(scalar_bar)

    window = vtk.vtkRenderWindow()
    window.SetWindowName("MW.2 - Slice Visualization")
    window.SetSize(1100, 800)
    window.AddRenderer(renderer)

    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(window)
    renderer.ResetCamera()
    window.Render()
    interactor.Start()


def main(dataset="train"):
    '''
    Run MW.2.1 and MW.2.2 for the train or car dataset
    '''
    pressure_file, density_file = mw1.get_file_paths(dataset)
    pressure_grid = mw1.read_vtu(pressure_file)
    density_grid = mw1.read_vtu(density_file)
    show_slice(pressure_grid, density_grid)


if __name__ == "__main__":
    main()
