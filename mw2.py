import numpy as np
import vtk
import matplotlib as mpl
from vtk.util.numpy_support import vtk_to_numpy

import mw1
import mw2_3

# Where the slice starts: 0.0 = front (nose), 1.0 = rear, 0.5 = middle of the vehicle.
# It can be moved afterwards with the slider at the bottom of the window.
SLICE_FRACTION = 0.5

# How far the slider goes beyond the vehicle, in vehicle lengths (in front of the nose / behind the rear).
SLIDER_OVERHANG = 0.1

# The flow domain is much larger than the vehicle (train: 100 km vs. 3 m cross section),
# so the slice is cropped to the region around the vehicle. The crop goes this many
# vehicle sizes beyond the vehicle on every side.
CROP_MARGIN = 0.6

# Color range of the slice: percentiles of the values in the (cropped) slice.
# The few extreme values right at the vehicle would otherwise use up most of the colors.
COLOR_PERCENTILES = (2.0, 98.0)

NUMBER_OF_ISOLINES = 10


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


def extract_vehicle_surface(grid):
    '''
    The surface of the grid = outer box of the flow domain + the vehicle (a hole in the grid).
    Keep only the cells that do not touch the outer box -> the vehicle surface.
    '''
    surface = vtk.vtkDataSetSurfaceFilter()
    surface.SetInputData(grid)

    bounds = grid.GetBounds()
    eps = 1e-4 * max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4])
    inner_box = vtk.vtkBox()
    inner_box.SetBounds(bounds[0] + eps, bounds[1] - eps,
                        bounds[2] + eps, bounds[3] - eps,
                        bounds[4] + eps, bounds[5] - eps)

    extract = vtk.vtkExtractPolyDataGeometry()
    extract.SetInputConnection(surface.GetOutputPort())
    extract.SetImplicitFunction(inner_box)
    extract.ExtractInsideOn()
    extract.ExtractBoundaryCellsOff()  #only cells completely inside the box
    extract.Update()
    return extract.GetOutput()


def make_slice_pipeline(grid, plane, crop_box):
    '''
    Slice orthogonal (perpendicular) to the x driving direction, cropped to the region
    around the vehicle. The plane is shared, so moving the plane moves every slice.
    '''
    cutter = vtk.vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(grid)
    #cutter finds where the plane intersects the grid, which is what we need.

    clipper = vtk.vtkClipPolyData()
    clipper.SetInputConnection(cutter.GetOutputPort())
    clipper.SetClipFunction(crop_box)
    clipper.InsideOutOn()  #keep the part inside the crop box
    return clipper


def get_slice_values(slice_output, array_name):
    return vtk_to_numpy(slice_output.GetPointData().GetArray(array_name))


class SliceScene:
    '''
    Everything that MW.2.1, 2.2 and 2.3 share: data, the movable slice, renderer.
    '''

    def __init__(self, dataset, part, fraction=SLICE_FRACTION):
        pressure_file, density_file = mw1.get_file_paths(dataset)
        self.dataset = dataset
        self.part = part
        self.pressure_grid = mw1.read_vtu(pressure_file)
        self.density_grid = mw1.read_vtu(density_file)

        self.vehicle = extract_vehicle_surface(self.pressure_grid)
        vb = self.vehicle_bounds = self.vehicle.GetBounds()
        db = self.pressure_grid.GetBounds()

        #the slice goes through the vehicle, not through the middle of the flow domain
        #(the middle of the domain lies just in front of the nose and misses the vehicle)
        self.x_position = vb[0] + fraction * (vb[1] - vb[0])

        #slider range: the vehicle plus a bit in front and behind, inside the data set
        overhang = SLIDER_OVERHANG * (vb[1] - vb[0])
        self.x_range = (max(db[0], vb[0] - overhang), min(db[1], vb[1] + overhang))

        #crop only in y and z; in x the box covers the whole data set, so it fits every slice position
        size = max(vb[3] - vb[2], vb[5] - vb[4])
        margin = CROP_MARGIN * size
        self.crop_bounds = (db[0], db[1],
                            vb[2] - margin, vb[3] + margin,
                            vb[4] - margin, vb[5] + margin)
        crop_box = vtk.vtkBox()
        crop_box.SetBounds(self.crop_bounds)

        #ONE plane for everything (slices and vehicle split): moving it moves all of them
        self.plane = vtk.vtkPlane()
        self.plane.SetOrigin(self.x_position, 0.0, 0.0)
        self.plane.SetNormal(1.0, 0.0, 0.0)
        #normal points along the x axis (driving direction), yz is the plane

        self.pressure_clipper = make_slice_pipeline(self.pressure_grid, self.plane, crop_box)
        self.density_clipper = make_slice_pipeline(self.density_grid, self.plane, crop_box)

        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.1, 0.1, 0.1)

        #props that depend on the slice position and are rebuilt when it changes
        self.pressure_mapper = None
        self.contour_filter = None
        self.label_actor = None
        self.marker_props = []
        self.title = None

    @property
    def pressure_slice(self):
        return self.pressure_clipper.GetOutput()

    @property
    def density_slice(self):
        return self.density_clipper.GetOutput()

    # ---------- parts that are built once ----------

    def add_vehicle_and_outline(self):
        '''
        Previous MW.1 context: the vehicle surface and the outline of the data set.
        '''
        #Split the vehicle at the slice. The camera looks from the front, so the front part
        #is almost transparent (it would hide the slice), the rear part is more solid.
        #This way the vehicle clearly goes through the slice. Same plane -> follows the slider.
        for keep_front, opacity in ((True, 0.12), (False, 0.6)):
            clipper = vtk.vtkClipPolyData()
            clipper.SetInputData(self.vehicle)
            clipper.SetClipFunction(self.plane)
            clipper.SetInsideOut(keep_front)  #InsideOut keeps x < slice = front part
            vehicle_mapper = vtk.vtkPolyDataMapper()
            vehicle_mapper.SetInputConnection(clipper.GetOutputPort())
            vehicle_mapper.ScalarVisibilityOff()
            vehicle_actor = vtk.vtkActor()
            vehicle_actor.SetMapper(vehicle_mapper)
            vehicle_actor.GetProperty().SetColor(0.8, 0.82, 0.85)
            vehicle_actor.GetProperty().SetOpacity(opacity)
            self.renderer.AddActor(vehicle_actor)

        #vtkOutlineFilter turns the data set's bounds into 12 visible lines
        outline = vtk.vtkOutlineFilter()
        outline.SetInputData(self.pressure_grid)
        outline_mapper = vtk.vtkPolyDataMapper()
        outline_mapper.SetInputConnection(outline.GetOutputPort())
        outline_actor = vtk.vtkActor()
        outline_actor.SetMapper(outline_mapper)
        outline_actor.GetProperty().SetColor(0.9, 0.9, 0.9)
        outline_actor.GetProperty().SetLineWidth(2)
        self.renderer.AddActor(outline_actor)

    def add_dataset_extremes(self):
        '''
        Previous MW.1 context: the min / max of pressure and density in the WHOLE data set.
        Same colors as the MW.1 spheres, drawn as wire spheres so they are not mixed up
        with the solid markers of MW.2.3 (which mark the min / max in the slice only).
        '''
        #size from the cross section, not the length: the train is ~13x longer than
        #high, and a sphere sized by its length would cover the whole slice
        vb = self.vehicle_bounds
        radius = 0.04 * max(vb[3] - vb[2], vb[5] - vb[4])
        entries = []
        for grid, name, min_color, max_color in (
                (self.pressure_grid, "pressure", mw2_3.PRESSURE_MIN_COLOR, mw2_3.PRESSURE_MAX_COLOR),
                (self.density_grid, "density", mw2_3.DENSITY_MIN_COLOR, mw2_3.DENSITY_MAX_COLOR)):
            values = vtk_to_numpy(grid.GetPointData().GetArray(name))
            min_value, min_position, max_value, max_position = mw1.find_min_and_max(values, grid)
            for text, value, position, color in (("min", min_value, min_position, min_color),
                                                 ("max", max_value, max_position, max_color)):
                #a coarse sphere drawn as wireframe: few, clearly separated lines,
                #so it reads as "open" even when it is small on the screen
                source = vtk.vtkSphereSource()
                source.SetCenter(position)
                source.SetRadius(radius)
                source.SetThetaResolution(10)
                source.SetPhiResolution(8)
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputConnection(source.GetOutputPort())
                sphere = vtk.vtkActor()
                sphere.SetMapper(mapper)
                sphere.GetProperty().SetColor(color)
                sphere.GetProperty().SetRepresentationToWireframe()
                sphere.GetProperty().SetLineWidth(2)
                sphere.GetProperty().LightingOff()   #full color on every line
                self.renderer.AddActor(sphere)
                entries.append((f"data set {text} {name} ({value:.6g}), wire sphere", color, "circle"))
        legend = mw2_3.make_legend(entries, position=(0.01, 0.70))
        self.renderer.AddViewProp(legend)

    def add_pressure_slice(self):
        '''
        MW.2.1: color the slice with the pressure (viridis).
        '''
        self.pressure_mapper = vtk.vtkPolyDataMapper()
        self.pressure_mapper.SetInputConnection(self.pressure_clipper.GetOutputPort())
        self.pressure_mapper.SetScalarModeToUsePointFieldData()
        self.pressure_mapper.SelectColorArray("pressure")
        self.pressure_mapper.SetLookupTable(make_viridis_table())

        actor = vtk.vtkActor()
        actor.SetMapper(self.pressure_mapper)
        #no shading: the colors on the slice are exactly the colors of the color bar
        actor.GetProperty().SetAmbient(1.0)
        actor.GetProperty().SetDiffuse(0.0)
        self.renderer.AddActor(actor)

        scalar_bar = vtk.vtkScalarBarActor()
        scalar_bar.SetLookupTable(self.pressure_mapper.GetLookupTable())
        scalar_bar.SetTitle("Pressure")
        scalar_bar.SetNumberOfLabels(6)
        scalar_bar.SetLabelFormat("%.6g")
        scalar_bar.SetMaximumWidthInPixels(110)
        self.renderer.AddViewProp(scalar_bar)

    def add_density_contours(self):
        '''
        MW.2.2: density isolines on the slice (the values are set in update_slice).
        '''
        self.contour_filter = vtk.vtkContourFilter()
        self.contour_filter.SetInputConnection(self.density_clipper.GetOutputPort())
        self.contour_filter.SetInputArrayToProcess(
            0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "density")

        contour_mapper = vtk.vtkPolyDataMapper()
        contour_mapper.SetInputConnection(self.contour_filter.GetOutputPort())
        contour_mapper.ScalarVisibilityOff()
        contour_actor = vtk.vtkActor()
        contour_actor.SetMapper(contour_mapper)
        contour_actor.GetProperty().SetColor(1.0, 1.0, 1.0)
        contour_actor.GetProperty().SetLineWidth(2.5)
        #move the lines a little in front of the slice so they are not hidden by it
        contour_actor.SetPosition(-0.002 * (self.crop_bounds[3] - self.crop_bounds[2]), 0, 0)
        self.renderer.AddActor(contour_actor)

    def add_title(self):
        self.title = vtk.vtkTextActor()
        self.title.GetTextProperty().SetFontSize(20)
        self.title.GetTextProperty().SetColor(1.0, 1.0, 1.0)
        self.title.SetPosition(15, 15)
        self.renderer.AddViewProp(self.title)

    # ---------- parts that change with the slice position ----------

    def update_slice(self):
        '''
        Recompute everything that depends on the slice position:
        color range, isolines + labels, min/max markers, title.
        '''
        self.plane.SetOrigin(self.x_position, 0.0, 0.0)
        self.pressure_clipper.Update()
        self.density_clipper.Update()

        vb = self.vehicle_bounds
        fraction = (self.x_position - vb[0]) / (vb[1] - vb[0])
        print(f"\nMW.{self.part} - slice at x = {self.x_position:.1f} "
              f"({fraction:.0%} of the vehicle length, vehicle x: {vb[0]:.1f} to {vb[1]:.1f})")

        if self.title is not None:
            names = {"2.1": "Pressure slice", "2.2": "Density isolines", "2.3": "Min/max in the slice"}
            self.title.SetInput(f"MW.{self.part} - {names[self.part]} ({self.dataset})\n"
                                f"slice at x = {self.x_position:.0f}  ({fraction:.0%} of the vehicle)")

        if self.pressure_slice.GetNumberOfPoints() == 0:
            print("The slice is empty at this position.")
            return

        if self.pressure_mapper is not None:
            #color range from the values of THIS slice, so the color changes stay visible
            values = get_slice_values(self.pressure_slice, "pressure")
            low, high = np.percentile(values, COLOR_PERCENTILES)
            self.pressure_mapper.SetScalarRange(low, high)
            print(f"Pressure in the slice: {values.min():.6g} to {values.max():.6g}, "
                  f"colors from {low:.6g} to {high:.6g} "
                  f"({COLOR_PERCENTILES[0]:g}-{COLOR_PERCENTILES[1]:g} percentile)")

        if self.contour_filter is not None:
            self.update_density_contours()

        if self.part == "2.3":
            for prop in self.marker_props:
                self.renderer.RemoveViewProp(prop)
            self.marker_props = mw2_3.add_slice_feature_markers(
                self.renderer, self.pressure_slice, self.density_slice)

    def update_density_contours(self):
        values = get_slice_values(self.density_slice, "density")
        #values between the percentiles, so the lines spread over the whole slice
        low, high = np.percentile(values, COLOR_PERCENTILES)
        isovalues = np.linspace(low, high, NUMBER_OF_ISOLINES)

        self.contour_filter.SetNumberOfContours(0)
        for contour_id, value in enumerate(isovalues):
            self.contour_filter.SetValue(contour_id, value)
        self.contour_filter.Update()

        if self.label_actor is not None:
            self.renderer.RemoveViewProp(self.label_actor)
        self.label_actor = self.make_contour_labels(self.contour_filter.GetOutput())
        if self.label_actor is not None:
            self.renderer.AddViewProp(self.label_actor)

        print("Density isovalues: " + ", ".join(f"{v:.4f}" for v in isovalues))

    def make_contour_labels(self, contour_output):
        '''
        Put the density value as text on every bigger piece of every isoline.
        The labels are 2D text, so they keep the same readable size when zooming.
        '''
        if contour_output.GetNumberOfPoints() == 0:
            return None

        connectivity = vtk.vtkPolyDataConnectivityFilter()
        connectivity.SetInputData(contour_output)
        connectivity.SetExtractionModeToAllRegions()
        connectivity.ColorRegionsOn()
        connectivity.Update()
        pieces = connectivity.GetOutput()
        region_ids = vtk_to_numpy(pieces.GetPointData().GetArray("RegionId"))
        density = vtk_to_numpy(pieces.GetPointData().GetArray("density"))
        points = vtk_to_numpy(pieces.GetPoints().GetData())

        min_points = max(15, int(0.01 * len(points)))  #skip tiny pieces, they only clutter
        #labels closer than this to an existing label are skipped, so they do not overlap
        min_distance = 0.08 * (self.crop_bounds[3] - self.crop_bounds[2])

        regions = [np.where(region_ids == region_id)[0] for region_id in np.unique(region_ids)]
        regions.sort(key=len, reverse=True)  #longest lines get their label first

        placed = []
        label_points = vtk.vtkPoints()
        label_texts = vtk.vtkStringArray()
        label_texts.SetName("label")
        for ids in regions:
            if len(ids) < min_points:
                break
            #try the middle of the piece first, then other points along it
            for fraction in (0.5, 0.25, 0.75, 0.0):
                point = points[ids[int(fraction * (len(ids) - 1))]]
                if all(np.linalg.norm(point - other) > min_distance for other in placed):
                    placed.append(point)
                    label_points.InsertNextPoint(point)
                    label_texts.InsertNextValue(f"{density[ids[0]]:.4f}")
                    break

        labels = vtk.vtkPolyData()
        labels.SetPoints(label_points)
        labels.GetPointData().AddArray(label_texts)

        label_mapper = vtk.vtkLabeledDataMapper()
        label_mapper.SetInputData(labels)
        label_mapper.SetLabelModeToLabelFieldData()
        label_mapper.SetFieldDataName("label")
        text = label_mapper.GetLabelTextProperty()
        text.SetFontSize(15)
        text.BoldOn()
        text.SetColor(1.0, 1.0, 1.0)
        text.ShadowOff()
        text.SetBackgroundColor(0.0, 0.0, 0.0)
        text.SetBackgroundOpacity(0.7)
        text.SetJustificationToCentered()
        text.SetVerticalJustificationToCentered()

        label_actor = vtk.vtkActor2D()
        label_actor.SetMapper(label_mapper)
        return label_actor

    def move_slice(self, new_x):
        '''
        Move the slice to a new x position. The camera moves along, so the view stays the same.
        '''
        new_x = min(max(new_x, self.x_range[0]), self.x_range[1])
        shift = new_x - self.x_position
        if abs(shift) < 1e-9:
            return
        camera = self.renderer.GetActiveCamera()
        fx, fy, fz = camera.GetFocalPoint()
        px, py, pz = camera.GetPosition()
        camera.SetFocalPoint(fx + shift, fy, fz)
        camera.SetPosition(px + shift, py, pz)
        self.x_position = new_x
        self.update_slice()
        self.renderer.ResetCameraClippingRange()

    # ---------- window ----------

    def setup_camera(self):
        '''
        Look at the slice from the front at an angle, so the vehicle going through it is visible.
        '''
        camera = self.renderer.GetActiveCamera()
        cx = self.x_position
        cy = (self.crop_bounds[2] + self.crop_bounds[3]) / 2
        cz = (self.crop_bounds[4] + self.crop_bounds[5]) / 2
        camera.SetFocalPoint(cx, cy, cz)
        camera.SetPosition(cx - 1.0, cy, cz)  #in front of the slice, looking in +x
        camera.SetViewUp(0.0, 0.0, 1.0)
        #fit the camera to the cropped slice region (not the whole huge data set)
        half_width = 0.5 * (self.crop_bounds[3] - self.crop_bounds[2])
        self.renderer.ResetCamera(cx - half_width, cx + half_width, *self.crop_bounds[2:])
        camera.Azimuth(-30)
        camera.Elevation(15)
        camera.Zoom(1.1)
        self.renderer.ResetCameraClippingRange()

    def add_slider(self, interactor):
        '''
        Slider at the bottom of the window to move the slice along the x axis.
        The slice is recomputed when the mouse is released (cutting the grid takes a moment).
        '''
        rep = vtk.vtkSliderRepresentation2D()
        rep.SetMinimumValue(self.x_range[0])
        rep.SetMaximumValue(self.x_range[1])
        rep.SetValue(self.x_position)
        rep.SetTitleText("slice position x  (drag + release)")
        rep.SetLabelFormat("%.0f")
        rep.GetPoint1Coordinate().SetCoordinateSystemToNormalizedDisplay()
        rep.GetPoint1Coordinate().SetValue(0.38, 0.08)
        rep.GetPoint2Coordinate().SetCoordinateSystemToNormalizedDisplay()
        rep.GetPoint2Coordinate().SetValue(0.78, 0.08)
        rep.SetSliderLength(0.02)
        rep.SetSliderWidth(0.03)
        rep.SetTubeWidth(0.008)
        rep.SetTitleHeight(0.022)
        rep.SetLabelHeight(0.022)
        rep.GetSliderProperty().SetColor(1.0, 0.8, 0.2)
        rep.GetSelectedProperty().SetColor(1.0, 1.0, 1.0)

        slider = vtk.vtkSliderWidget()
        slider.SetInteractor(interactor)
        slider.SetRepresentation(rep)
        slider.SetAnimationModeToJump()  #clicking on the tube jumps there

        def on_release(widget, event):
            self.move_slice(widget.GetRepresentation().GetValue())
            interactor.GetRenderWindow().Render()

        slider.AddObserver("EndInteractionEvent", on_release)
        slider.EnabledOn()

        #keyboard: Left / Right arrow moves the slice by 5% of the vehicle length
        step = 0.05 * (self.vehicle_bounds[1] - self.vehicle_bounds[0])

        def on_key(obj, event):
            key = obj.GetKeySym()
            if key in ("Left", "Right"):
                self.move_slice(self.x_position + (step if key == "Right" else -step))
                rep.SetValue(self.x_position)
                obj.GetRenderWindow().Render()

        interactor.AddObserver("KeyPressEvent", on_key)
        return slider

    def show(self):
        window = vtk.vtkRenderWindow()
        window.SetWindowName(f"MW.{self.part} - Slice Visualization")
        window.SetSize(1100, 800)
        window.AddRenderer(self.renderer)

        interactor = vtk.vtkRenderWindowInteractor()
        interactor.SetRenderWindow(window)
        interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        self.slider = self.add_slider(interactor)  #keep a reference, otherwise it disappears
        window.Render()
        interactor.Start()


def build_scene(dataset, part, fraction=SLICE_FRACTION):
    '''
    Build the scene for one part: "2.1", "2.2" or "2.3".
    '''
    if part not in ("2.1", "2.2", "2.3"):
        raise ValueError("part must be '2.1', '2.2' or '2.3'")

    scene = SliceScene(dataset, part, fraction)
    scene.add_vehicle_and_outline()
    scene.add_dataset_extremes()
    scene.add_pressure_slice()
    if part == "2.2":
        scene.add_density_contours()
    #2.3: the min/max markers are created in update_slice
    scene.add_title()
    scene.update_slice()
    scene.setup_camera()
    return scene


def main(dataset="train", part="2.1"):
    '''
    Run MW.2.1, MW.2.2 or MW.2.3 for the train or car dataset.
    The slice can be moved with the slider or the Left / Right arrow keys.
    '''
    scene = build_scene(dataset, part)
    scene.show()


if __name__ == "__main__":
    main()
