# MW.4 persona explorer - layer 3 of 3: USER INTERFACE (Qt).
#
# MW.4: the MW.3.2 colored isosurface, plus the variants and interaction the
# persona questions need: presets that fly to the lowest / highest pressure, three
# movable cuts, color scale choices, and the pressure profiles along the roof and
# the underbody as a graph (click the graph to put the x cut there).
#
# Only the window and its controls live here. Every computation is a call into
#   mw4_analysis   data + analysis  (load, presets, isovalue check, body profiles)
#   mw4_pipeline   VTK pipeline     (isosurface, cuts, colors, camera, profile lines)
# see mw4_analysis.py for the three layers. To understand what is drawn and how,
# read mw4_pipeline.py; this file only decides WHEN to call it.

import html
import os
import sys

import numpy as np
import vtk
from matplotlib import colormaps

# Linux only: VTK draws with X11 (GLX). On a Wayland desktop Qt would otherwise
# open a Wayland window, into which VTK cannot draw; "xcb" makes Qt use X11
# (through XWayland). Windows and macOS have one native window system each, which
# Qt and VTK both use; forcing "xcb" there would stop Qt from starting at all.
# Must be set before the QApplication exists, i.e. before PySide6 starts up.
if sys.platform.startswith("linux"):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

from PySide6 import QtCore, QtWidgets  # noqa: E402
# VTK's own Qt widget: a QWidget that owns a vtkRenderWindow and forwards Qt's mouse
# and key events to a vtkRenderWindowInteractor. It picks PySide6 automatically.
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: E402
# Matplotlib's Qt canvas: a QWidget that shows a Matplotlib figure. Imported after
# PySide6, so Matplotlib uses the same Qt binding.
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from mw4_analysis import (  # noqa: E402
    DATASET, analyze_dataset, body_profiles, check_isovalue, current_preset,
    load_density_grid_with_pressure, preset_bounds, profile_summary_lines,
)
from mw4_pipeline import (  # noqa: E402
    COLOR_MODES, COLOR_SOURCES, LABEL_FORMAT, PROFILE_COLORS, REGION, SLICE_START,
    add_profiles, attach_to_render_window, build_scene, color_detail_lines, cut_feature_lines,
    cut_visible, frame_bounds, get_isovalue, set_cropped, set_cut_isolines_visible,
    set_cut_markers_visible, set_cut_position, set_cut_visible, set_isovalue, set_marker_axis,
    set_profiles_visible, set_surface_opacity, set_surface_visible, set_view,
    uncropped_surface, update_color_range,
)

# The window (the VTK engine is the course requirement; Qt is only the wrapping):
#
#   ┌──────────────────────────────────────┬───────────────────────┐
#   │ QVTKRenderWindowInteractor           │ control panel (Qt)     │
#   │  = vtkRenderWindow + 2 vtkRenderers  │  How to read           │
#   │    isosurface, 3 cuts, color bar,    │  Surface: presets,     │
#   │    profile lines (on top)            │    density, opacity    │
#   │    (mouse: turn / zoom / move)       │  Pressure along body   │
#   ├──────────────────────────────────────┤  Cuts x / y / z        │
#   │ profile graph (Matplotlib in Qt)     │  Colors, view, details │
#   │  pressure along roof and underbody   │                        │
#   ├──────────────────────────────────────┴───────────────────────┤
#   │ status bar: what just happened / "Drawing ..."                │
#   └───────────────────────────────────────────────────────────────┘
#
# What Qt changes compared with the earlier VTK-only panel (see git history):
#  - ONE event loop (Qt's). VTK draws inside a Qt widget, nothing is nested.
#  - Real widgets: buttons, check boxes, drop-down lists, a number field. No
#    keyboard codes to learn, no text measured during a render.
#  - The panel scrolls, so a small window never makes text and controls overlap.
#  - Heavy work (new surface, car ~2.6 s) runs only when a slider is let go, a
#    value is typed or a button is pressed; meanwhile the cursor shows "busy".
# Written as plain functions and closures (no classes), like the rest of the project.
#
# Needs PySide6:  pip install pyside6-essentials   (in the project's .venv)
# Run from the repository root:  python main.py   (buttons "Run MW.4 - ...")
#                            or  python mw4_app.py car

WINDOW_SIZE = (1600, 950)
PANEL_WIDTH = 430            # pixels; the 3D view gets the rest
DENSITY_STEPS = 1000         # a QSlider holds integers: 0..1000 is mapped onto the density range
GRAPH_HEIGHT = 270           # pixels of the profile graph under the 3D view (start size)

# Panel look: dark, with the viridis teal / yellow as accent colors so the controls
# match the color map of the data.
STYLE_SHEET = """
QWidget { background: #1f2023; color: #e8eaed; font-size: 10pt; }
QScrollArea { border: none; }
QGroupBox { border: 1px solid #3c4043; border-radius: 6px; margin-top: 16px;
            padding: 10px 8px 8px 8px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px;
                   color: #35b779; font-weight: bold; }
QPushButton { background: #2d2e31; border: 1px solid #5f6368; border-radius: 4px;
              padding: 6px 8px; }
QPushButton:hover { background: #3c4043; border-color: #35b779; }
QPushButton:pressed { background: #21918c; }
QComboBox, QDoubleSpinBox { background: #2d2e31; border: 1px solid #5f6368;
                            border-radius: 4px; padding: 3px 6px; }
QSlider::groove:horizontal { height: 6px; background: #3c4043; border-radius: 3px; }
QSlider::sub-page:horizontal { background: #21918c; border-radius: 3px; }
QSlider::handle:horizontal { background: #fde725; width: 14px; margin: -5px 0;
                             border-radius: 7px; }
QSlider::handle:horizontal:disabled { background: #5f6368; }
QLabel#title { font-size: 14pt; font-weight: bold; }
QLabel#hint { color: #9aa0a6; font-size: 9pt; }
QLabel#colorhelp { background: #26282b; border-left: 3px solid #21918c;
                   border-radius: 3px; padding: 6px; }
QPushButton#small { padding: 2px 6px; font-size: 9pt; }
QLabel#details { font-family: monospace; font-size: 9pt; background: #17181a;
                 border-radius: 4px; padding: 6px; }
QSplitter::handle { background: #3c4043; }
QStatusBar { background: #17181a; color: #bdc1c6; }
"""


# Plain-language names shown in the panel and the status bar.
PRESET_NAMES = {"wrap": "around the vehicle", "low": "lowest-pressure point",
                "high": "highest-pressure point"}

# The "Highest pressure" button goes to ONE point, the maximum of the whole data set.
# That point is not where most of the high pressure is: the large high-pressure
# REGION is at the front, where the air hits the vehicle (stagnation). Measured on
# the data: train max p in the gap between the two cars (x ~ 25300) vs region at
# the nose tip; car max p on the side mirror vs region at the front bumper.
HIGH_PRESSURE_PLACES = {
    "train": {"point": "in the gap between the two cars", "region": "at the nose tip"},
    "car": {"point": "on the side mirror", "region": "at the front bumper"},
}
COLOR_MODE_NAMES = {"window": "balanced (2-98 %)", "equalized": "equalized",
                    "minmax": "full range"}
COLOR_SOURCE_NAMES = {"surface": "the surface", "volume": "the whole area"}

# Plain-language help for the color settings, one entry per combination of
# "Fit colors to" (source) and "Color scale" (mode). Shown under the two drop-down
# lists and updated when either changes, so a general user can pick a setting by
# what it is good for. Background: see COLOR_MODES / COLOR_SOURCES in mw4_pipeline.py.
#   (source, mode): (name, what it does, good, watch out, use it when)
COLOR_HELP = {
    ("surface", "minmax"): (
        "Plain full range",
        "The colors run from the lowest to the highest pressure found on the surface. "
        "Nothing is adjusted.",
        "The numbers at the ends of the color bar are the real lowest and highest "
        "pressure on the surface.",
        "A few extreme points stretch the scale, so most of the surface gets only a few "
        "middle colors (on the train no point is yellow at all).",
        "You want the unprocessed picture, e.g. to compare it with 'balanced'.",
    ),
    ("surface", "window"): (
        "Balanced - the start setting",
        "The colors cover the middle 96 % of the pressures on the surface. The lowest and "
        "highest 2 % simply get the end colors (purple / yellow).",
        "Differences across the surface are easy to see. This is the 'windowing' "
        "of the lecture (slides 5.16-5.17).",
        "4 % of the surface is drawn in the end colors without detail, and the end numbers "
        "of the color bar are not the true lowest / highest pressure (see the details).",
        "Normal viewing. Same color range as the MW.3.2 window.",
    ),
    ("surface", "equalized"): (
        "Equalized surface",
        "Every color is used for the same share of the surface: each tenth of the color "
        "bar covers 10 % of it.",
        "Shows the finest patterns and borders on the surface.",
        "Equal color steps are NOT equal pressure steps, so the colors cannot tell how much "
        "higher one place is than another. Not a method from the lecture.",
        "Searching for small patterns (exploring).",
    ),
    ("volume", "minmax"): (
        "Full range of all the air",
        "The colors run from the lowest to the highest pressure in all the air of the shown "
        "area, on the surface or not.",
        "Nothing is cut off: the ends of the color bar are the true extremes of the area.",
        "The range is so wide that the surface shows only one or two colors.",
        "Looking with the cuts for where the overall lowest / highest pressure is.",
    ),
    ("volume", "window"): (
        "Balanced over all the air",
        "The colors cover the middle 96 % of the pressures in all the air of the shown area.",
        "The cuts are colored almost completely (hardly any grey), and the scale stays the "
        "same when you change the density, so different surfaces can be compared.",
        "The colors on the surface bunch together: most of it falls into two or three colors.",
        "Looking at the cuts, or comparing several densities on the same scale.",
    ),
    ("volume", "equalized"): (
        "Equalized over all the air",
        "Every color is used for the same share of the air in the shown area.",
        "Shows fine structure in the cuts.",
        "The surface colors bunch together, and equal color steps are not equal pressure "
        "steps, so comparing values is hard.",
        "Exploring fine structure in the cuts.",
    ),
}

# Short tool tips of the drop-down entries.
COLOR_MODE_TIPS = {
    "window": "Middle 96 % of the pressures get all colors; the extreme 2 % at each end "
              "get purple / yellow.",
    "equalized": "Every color covers the same share of points; color steps are not equal "
                 "pressure steps.",
    "minmax": "Lowest to highest pressure, nothing adjusted.",
}
COLOR_SOURCE_TIPS = {
    "surface": "Colors spread over the pressures that occur on the surface.",
    "volume": "Colors spread over the pressures of all the air in the shown area "
              "(better for the cuts).",
}


def viridis_gradient_css():
    '''CSS gradient of viridis for the color legend in the panel (MW.4).'''
    stops = []
    for position in np.linspace(0.0, 1.0, 9):
        red, green, blue, _ = colormaps["viridis"](position)
        stops.append("stop:%.3f rgb(%d,%d,%d)" % (position, 255 * red, 255 * green, 255 * blue))
    return "qlineargradient(x1:0, y1:0, x2:1, y2:0, %s)" % ", ".join(stops)


def make_float_slider(low, high, value):
    '''A horizontal QSlider for a float range: integer 0..DENSITY_STEPS mapped onto low..high.'''
    slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    slider.setRange(0, DENSITY_STEPS)
    slider.setValue(round((value - low) / (high - low) * DENSITY_STEPS))
    # A slider with keyboard focus would recompute the surface on every arrow key.
    slider.setFocusPolicy(QtCore.Qt.NoFocus)
    return slider


def build_window(dataset):
    '''Build the Qt window around the VTK scene of MW.4; returns the QMainWindow (not shown yet).'''
    # Layer 1: data and analysis. Layer 2: the VTK scene (see the files' headers).
    grid = load_density_grid_with_pressure(dataset)
    analysis = analyze_dataset(grid, dataset)
    presets = analysis["presets"]
    isovalue_range = analysis["isovalue_range"]
    scene = build_scene(grid, dataset, presets["wrap"])
    color_state = scene["color_state"]          # mode / source chosen in the panel
    # Pressure along the roof and the underbody, front to rear (graph + 3D lines).
    profiles = body_profiles(grid, dataset)
    add_profiles(scene, profiles)

    # Result of the isovalue check of the current surface (shown in the details).
    check_state = {"lines": [], "passed": False}

    def refresh_check():
        '''Run the isovalue check (mw4_analysis) on the current, uncropped surface.'''
        lines, passed = check_isovalue(analysis, uncropped_surface(scene), get_isovalue(scene))
        check_state.update(lines=lines, passed=passed)

    def print_status(reason):
        '''Print the check and the color range to the console after every change.'''
        print("--- %s: %s ---" % (dataset, reason))
        for line in check_state["lines"] + color_detail_lines(scene):
            print(line)

    # ------------------------------------------------------------------ Qt window
    main_window = QtWidgets.QMainWindow()
    main_window.setWindowTitle("MW.4 Air pressure around the %s" % dataset)
    main_window.resize(*WINDOW_SIZE)
    main_window.setStyleSheet(STYLE_SHEET)

    central = QtWidgets.QWidget()
    central_layout = QtWidgets.QHBoxLayout(central)
    central_layout.setContentsMargins(0, 0, 0, 0)
    central_layout.setSpacing(0)
    main_window.setCentralWidget(central)

    # left: the VTK view on top, the profile graph below; the user can drag the
    # border between them (QSplitter).
    left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
    central_layout.addWidget(left, stretch=1)

    # The VTK widget owns the vtkRenderWindow; we add our renderers.
    vtk_widget = QVTKRenderWindowInteractor(left)
    render_window = vtk_widget.GetRenderWindow()
    attach_to_render_window(scene, render_window)
    interactor = render_window.GetInteractor()
    interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    left.addWidget(vtk_widget)

    # The profile graph: a Matplotlib figure inside a Qt widget.
    figure = Figure(layout="constrained", facecolor="#1f2023")
    axes = figure.add_subplot()
    canvas = FigureCanvasQTAgg(figure)
    canvas.setMinimumHeight(150)
    left.addWidget(canvas)
    left.setStretchFactor(0, 1)
    left.setSizes([WINDOW_SIZE[1] - GRAPH_HEIGHT, GRAPH_HEIGHT])

    # VTK's default keys (3 = stereo, w = wireframe, q / e = quit, ...) would still
    # work inside the VTK widget; everything is in the panel now, so swallow them.
    def swallow_char_event(caller, event):
        '''Stop VTK's default key bindings from running.'''
        interactor.GetCommand(char_tag).SetAbortFlag(1)

    char_tag = interactor.AddObserver("CharEvent", swallow_char_event, 10.0)

    # right: the control panel, inside a scroll area
    panel = QtWidgets.QWidget()
    panel_layout = QtWidgets.QVBoxLayout(panel)
    panel_layout.setContentsMargins(14, 12, 14, 12)
    scroll = QtWidgets.QScrollArea()
    scroll.setWidget(panel)
    scroll.setWidgetResizable(True)
    scroll.setFixedWidth(PANEL_WIDTH)
    scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    central_layout.addWidget(scroll)

    status_bar = main_window.statusBar()

    def render():
        '''Draw the 3D view again.'''
        render_window.Render()

    def hint(text):
        '''Small grey explanation label.'''
        label = QtWidgets.QLabel(text)
        label.setObjectName("hint")
        label.setWordWrap(True)
        return label

    title = QtWidgets.QLabel("Air pressure around the %s" % dataset)
    title.setObjectName("title")
    panel_layout.addWidget(title)

    # --- How to read ---
    read_box = QtWidgets.QGroupBox("How to read the picture")
    read_layout = QtWidgets.QVBoxLayout(read_box)
    read_text = QtWidgets.QLabel()
    read_text.setWordWrap(True)
    read_text.setTextFormat(QtCore.Qt.RichText)
    read_layout.addWidget(read_text)
    gradient = QtWidgets.QLabel()
    gradient.setFixedHeight(14)
    gradient.setStyleSheet("background: %s; border-radius: 3px;" % viridis_gradient_css())
    read_layout.addWidget(gradient)
    gradient_labels = QtWidgets.QHBoxLayout()
    gradient_labels.addWidget(QtWidgets.QLabel("low pressure"))
    gradient_labels.addStretch()
    gradient_labels.addWidget(QtWidgets.QLabel("high pressure"))
    read_layout.addLayout(gradient_labels)
    grey_note = hint("Grey on a cut: this pressure does not occur on the surface.")
    read_layout.addWidget(grey_note)
    panel_layout.addWidget(read_box)

    # --- Surface ---
    surface_box = QtWidgets.QGroupBox("Surface")
    surface_layout = QtWidgets.QVBoxLayout(surface_box)
    surface_layout.addWidget(QtWidgets.QLabel("Jump to"))
    preset_row = QtWidgets.QHBoxLayout()
    preset_buttons = {}
    preset_tips = {
        "wrap": "One surface wrapping the whole vehicle: pressure along the body, front to back.",
        "low": "A small surface around the point of LOWEST pressure; the camera flies there.",
        "high": ("Single POINT: the camera flies to the highest pressure of the whole data set (%s, p = %s).\n"
                 "Region: the large high-pressure area is elsewhere, %s, where the air hits the "
                 "vehicle. 'Whole vehicle' shows it." % (
                     HIGH_PRESSURE_PLACES[dataset]["point"],
                     LABEL_FORMAT[dataset] % analysis["extremes"]["high"][1],
                     HIGH_PRESSURE_PLACES[dataset]["region"])),
    }
    for name, text in (("wrap", "Whole vehicle"), ("low", "Lowest pressure"), ("high", "Highest pressure")):
        button = QtWidgets.QPushButton(text)
        button.setToolTip(preset_tips[name])
        preset_row.addWidget(button)
        preset_buttons[name] = button
    surface_layout.addLayout(preset_row)

    density_row = QtWidgets.QHBoxLayout()
    density_row.addWidget(QtWidgets.QLabel("Density"))
    density_slider = make_float_slider(*isovalue_range, presets["wrap"])
    density_row.addWidget(density_slider, stretch=1)
    density_field = QtWidgets.QDoubleSpinBox()
    density_field.setDecimals(4)
    density_field.setRange(*analysis["density_range"])
    density_field.setSingleStep((isovalue_range[1] - isovalue_range[0]) / 100)
    density_field.setValue(presets["wrap"])
    density_field.setKeyboardTracking(False)        # apply on Enter, not on every digit
    density_row.addWidget(density_field)
    surface_layout.addLayout(density_row)
    surface_layout.addWidget(hint("The surface is redrawn when you let go of the slider "
                                  "or press Enter in the number field."))

    surface_check = QtWidgets.QCheckBox("Show surface")
    surface_check.setChecked(True)
    surface_layout.addWidget(surface_check)
    opacity_row = QtWidgets.QHBoxLayout()
    opacity_row.addWidget(QtWidgets.QLabel("See-through"))
    opacity_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    opacity_slider.setRange(10, 100)
    opacity_slider.setValue(100)
    opacity_slider.setFocusPolicy(QtCore.Qt.NoFocus)
    opacity_row.addWidget(opacity_slider, stretch=1)
    opacity_row.addWidget(QtWidgets.QLabel("Solid"))
    surface_layout.addLayout(opacity_row)
    panel_layout.addWidget(surface_box)

    # --- Pressure along the body ---
    profile_box = QtWidgets.QGroupBox("Pressure along the body")
    profile_layout = QtWidgets.QVBoxLayout(profile_box)
    profile_layout.addWidget(QtWidgets.QLabel(
        "The graph under the 3D view shows the pressure on the body from the front to "
        "the rear, along two lines in the middle of the %s:" % dataset))
    profile_layout.itemAt(0).widget().setWordWrap(True)
    for name, text in (("roof", "roof line (top)"), ("underbody", "underbody line (bottom)")):
        red, green, blue = PROFILE_COLORS[name]
        profile_layout.addWidget(QtWidgets.QLabel(
            "<span style='color:rgb(%d,%d,%d)'>&#9632;</span> %s"
            % (255 * red, 255 * green, 255 * blue, text)))
    profile_check = QtWidgets.QCheckBox("Show the two lines in 3D")
    profile_check.setChecked(True)
    profile_layout.addWidget(profile_check)
    profile_text = QtWidgets.QLabel()
    profile_text.setObjectName("details")
    profile_text.setWordWrap(True)
    profile_layout.addWidget(profile_text)
    profile_layout.addWidget(hint("In the graph: \u25b2 highest, \u25bc lowest, dashed line = "
                                  "steepest change (also a ball on the 3D line). Click in the "
                                  "graph to put the front-back cut (x) at that place."))
    panel_layout.addWidget(profile_box)

    # --- Cuts ---
    cuts_box = QtWidgets.QGroupBox("Cuts through the air")
    cuts_layout = QtWidgets.QGridLayout(cuts_box)
    cut_checks, cut_sliders, cut_values, cut_resets = {}, {}, {}, {}
    for row, (axis, text) in enumerate((("x", "x  front-back"), ("y", "y  left-right"), ("z", "z  height"))):
        check = QtWidgets.QCheckBox(text)
        axis_index = "xyz".index(axis)
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        # slice positions are in data units; the crop region bounds are whole numbers
        slider.setRange(int(REGION[dataset][2 * axis_index]), int(REGION[dataset][2 * axis_index + 1]))
        slider.setValue(int(SLICE_START[dataset][axis]))
        slider.setFocusPolicy(QtCore.Qt.NoFocus)
        value_label = QtWidgets.QLabel("%d" % slider.value())
        value_label.setMinimumWidth(52)
        value_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        cuts_layout.addWidget(check, row, 0)
        cuts_layout.addWidget(slider, row, 1)
        cuts_layout.addWidget(value_label, row, 2)
        reset = QtWidgets.QPushButton("Reset")
        reset.setObjectName("small")
        reset.setToolTip("Back to the start position (%d), through the middle of the %s."
                         % (SLICE_START[dataset][axis], dataset))
        cuts_layout.addWidget(reset, row, 3)
        cut_checks[axis], cut_sliders[axis], cut_values[axis] = check, slider, value_label
        cut_resets[axis] = reset
    cuts_layout.setColumnStretch(1, 1)
    cuts_layout.addWidget(hint("Moving a cut also switches it on. Reset puts it back "
                               "through the middle of the %s." % dataset), 3, 0, 1, 4)
    # Density on the cuts (MW.2.2) and the min / max of each cut (MW.2.3): the cut
    # colors show the pressure, the lines and green / orange markers the density.
    isolines_check = QtWidgets.QCheckBox("Density lines on the cuts")
    isolines_check.setChecked(True)
    isolines_check.setToolTip("10 lines of equal air density, the same 10 values on every cut. "
                              "Lines close together = the density changes a lot there.")
    cuts_layout.addWidget(isolines_check, 4, 0, 1, 4)
    # Markers go on ONE cut, chosen here (start: x, the cut the graph moves). With all
    # three cuts on, markers on every cut could not be told apart.
    markers_check = QtWidgets.QCheckBox("Lowest / highest values on cut")
    markers_check.setToolTip("Sphere = pressure (blue lowest, red highest), cube = density "
                             "(green lowest, orange highest), found on the chosen cut.")
    cuts_layout.addWidget(markers_check, 5, 0, 1, 2)
    marker_axis_combo = QtWidgets.QComboBox()
    for axis in "xyz":
        marker_axis_combo.addItem(axis, axis)
    marker_axis_combo.setToolTip("The cut whose lowest / highest pressure and density are marked.")
    cuts_layout.addWidget(marker_axis_combo, 5, 2, 1, 2)
    panel_layout.addWidget(cuts_box)

    # --- Colors and view ---
    colors_box = QtWidgets.QGroupBox("Colors and view")
    colors_layout = QtWidgets.QFormLayout(colors_box)
    mode_combo = QtWidgets.QComboBox()
    for index, mode in enumerate(COLOR_MODES):
        mode_combo.addItem(COLOR_MODE_NAMES[mode], mode)
        # shown when the mouse rests on an entry of the open list
        mode_combo.setItemData(index, COLOR_MODE_TIPS[mode], QtCore.Qt.ToolTipRole)
    colors_layout.addRow("Color scale", mode_combo)
    source_combo = QtWidgets.QComboBox()
    for index, source in enumerate(COLOR_SOURCES):
        source_combo.addItem(COLOR_SOURCE_NAMES[source], source)
        source_combo.setItemData(index, COLOR_SOURCE_TIPS[source], QtCore.Qt.ToolTipRole)
    colors_layout.addRow("Fit colors to", source_combo)
    # What the chosen combination means, in plain words (COLOR_HELP).
    color_help = QtWidgets.QLabel()
    color_help.setObjectName("colorhelp")
    color_help.setWordWrap(True)
    color_help.setTextFormat(QtCore.Qt.RichText)
    colors_layout.addRow(color_help)
    crop_check = QtWidgets.QCheckBox("Only around the vehicle")
    crop_check.setChecked(True)
    colors_layout.addRow("Area", crop_check)
    reset_button = QtWidgets.QPushButton("Back to the start view")
    colors_layout.addRow(reset_button)
    colors_layout.addRow(hint("Mouse on the 3D view: left drag = turn, wheel = zoom, "
                              "shift + left drag = move, ctrl + left drag = tilt."))
    panel_layout.addWidget(colors_box)

    # --- Details (for the expert / the exam) ---
    details_check = QtWidgets.QCheckBox("Show details (numbers and isovalue check)")
    panel_layout.addWidget(details_check)
    details_label = QtWidgets.QLabel()
    details_label.setObjectName("details")
    details_label.setTextFormat(QtCore.Qt.RichText)
    details_label.setWordWrap(True)
    details_label.setVisible(False)
    panel_layout.addWidget(details_label)
    panel_layout.addStretch()

    # ------------------------------------------------------------------ panel text
    def refresh_texts():
        '''Update the "How to read" text and the details box from the current state.'''
        preset = current_preset(analysis, get_isovalue(scene))
        showing = PRESET_NAMES[preset] if preset else "your own density value"
        read_text.setText(
            "The <b>surface</b> joins all places where the air has the same density "
            "(<b>%.4f</b>).<br>Its <b>color</b> is the air pressure there.<br>"
            "Showing: <b>%s</b>" % (get_isovalue(scene), html.escape(showing)))
        any_cut = any(cut_visible(scene, axis) for axis in "xyz")
        grey_note.setVisible(any_cut and color_state["used_source"] == "surface")
        if details_check.isChecked():
            rows = ["<b>colors</b>  %s, fitted to %s" % (
                html.escape(COLOR_MODE_NAMES[color_state["mode"]]),
                html.escape(COLOR_SOURCE_NAMES[color_state["used_source"]]))]
            rows += [html.escape(line) for line in color_detail_lines(scene)]
            rows.append("")
            rows += [html.escape(line) for line in cut_feature_lines(scene)]
            rows.append("")
            for line in check_state["lines"]:
                # green for passed checks, salmon for failed ones, white otherwise
                color = "#81c995" if "[ok]" in line or "pass" in line else (
                    "#f28b82" if "[NO]" in line or "fail" in line.lower() else "#e8eaed")
                rows.append('<span style="color:%s">%s</span>' % (color, html.escape(line)))
            details_label.setText("<br>".join(row.replace("\n", "<br>").replace("  ", "&nbsp;&nbsp;")
                                              for row in rows))

    def run_busy(message, work):
        '''Run `work` with a busy cursor and `message` in the status bar.'''
        status_bar.showMessage(message)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        # Paint the status bar now; user input waits until the work is done, so a
        # second click cannot start a second computation in the middle of the first.
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
        try:
            return work()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    # ------------------------------------------------------------------ profile graph
    number_format = LABEL_FORMAT[dataset]
    profile_text.setText("<br>".join(html.escape(line).replace("  ", "&nbsp;&nbsp;")
                                     for line in profile_summary_lines(profiles, number_format)))

    def draw_profile_graph():
        '''Draw the pressure profiles, their highest / lowest / steepest points and the x cut.'''
        axes.clear()
        axes.set_facecolor("#17181a")
        for name, text in (("roof", "roof"), ("underbody", "underbody")):
            profile = profiles[name]
            color = PROFILE_COLORS[name]
            axes.plot(profile["x"], profile["pressure"], color=color, linewidth=1.8, label=text)
            axes.plot(*profile["max"], marker="^", markersize=10, color=color, linestyle="none")
            axes.plot(*profile["min"], marker="v", markersize=10, color=color, linestyle="none")
            axes.axvline(profile["steepest"][0], color=color, linestyle="--", linewidth=1.0, alpha=0.7)
        if cut_visible(scene, "x"):
            # where the front-back cut is, in viridis yellow like the slider handles
            cut_x = scene["slice_planes"]["x"].GetOrigin()[0]
            axes.axvline(cut_x, color="#fde725", linewidth=1.5, label="x cut")
        axes.set_xlabel("x  (front \u2192 rear)", color="#e8eaed")
        axes.set_ylabel("Pressure (%s)" % ("Pa" if dataset == "car" else "normalized"), color="#e8eaed")
        axes.tick_params(colors="#bdc1c6")
        for spine in axes.spines.values():
            spine.set_color("#5f6368")
        axes.grid(color="#3c4043", linewidth=0.6)
        axes.legend(loc="best", facecolor="#26282b", edgecolor="#5f6368", labelcolor="#e8eaed")
        canvas.draw_idle()

    # ------------------------------------------------------------------ actions
    def sync_density_controls(value):
        '''Move slider and number field to `value` without triggering their signals.'''
        for widget in (density_slider, density_field):
            widget.blockSignals(True)
        low, high = isovalue_range
        density_slider.setValue(round((min(max(value, low), high) - low) / (high - low) * DENSITY_STEPS))
        density_field.setValue(value)
        for widget in (density_slider, density_field):
            widget.blockSignals(False)

    def apply_isovalue(value, reason):
        '''Draw the surface for one density value: contour, colors, check, panel.'''
        def work():
            triangles = set_isovalue(scene, value)
            refresh_check()
            return triangles
        triangles = run_busy("Drawing the surface for density %.4f ..." % value, work)
        sync_density_controls(value)
        refresh_texts()
        render()
        if triangles == 0:
            status_bar.showMessage("Density %.4f: no surface - no air has this density here." % value)
        else:
            status_bar.showMessage("Density %.4f drawn." % value)
        print_status(reason)

    def slider_density():
        '''Density value of the slider position.'''
        low, high = isovalue_range
        return low + density_slider.value() / DENSITY_STEPS * (high - low)

    def on_density_slider_moved(_):
        '''While dragging only show the value; a click on the track applies at once.'''
        value = slider_density()
        density_field.blockSignals(True)
        density_field.setValue(value)
        density_field.blockSignals(False)
        if density_slider.isSliderDown():
            status_bar.showMessage("Let go to draw density %.4f" % value)
        else:
            apply_isovalue(value, "density slider clicked")

    density_slider.valueChanged.connect(on_density_slider_moved)
    density_slider.sliderReleased.connect(lambda: apply_isovalue(slider_density(), "density slider released"))
    density_field.valueChanged.connect(lambda value: apply_isovalue(value, "density typed"))

    def apply_preset(name):
        '''Jump to a preset; low / high also fly the camera to their small surface.'''
        apply_isovalue(presets[name], "preset %s" % name)
        set_view(scene, scene["start_view"])
        if name != "wrap":
            bounds = preset_bounds(analysis, name)
            if bounds is not None:
                frame_bounds(scene, bounds)
            message = "Showing the %s (zoomed in; 'Back to the start view' returns)." % PRESET_NAMES[name]
            if name == "high":
                # Say plainly that this is one point, not the high-pressure region.
                message = ("Highest single point, %s (p = %s). The high-pressure REGION is %s. "
                           "'Back to the start view' returns." % (
                               HIGH_PRESSURE_PLACES[dataset]["point"],
                               LABEL_FORMAT[dataset] % analysis["extremes"]["high"][1],
                               HIGH_PRESSURE_PLACES[dataset]["region"]))
            status_bar.showMessage(message)
        render()

    for name, button in preset_buttons.items():
        button.clicked.connect(lambda checked=False, name=name: apply_preset(name))

    def on_surface_check(checked):
        '''Show or hide the isosurface.'''
        set_surface_visible(scene, checked)
        render()

    surface_check.toggled.connect(on_surface_check)

    def on_opacity(value):
        '''See-through surface (cheap, live while dragging).'''
        set_surface_opacity(scene, value / 100.0)
        render()

    opacity_slider.valueChanged.connect(on_opacity)

    def show_cut(axis, visible):
        '''Show or hide one cut and update everything that depends on it.'''
        cut_checks[axis].blockSignals(True)
        cut_checks[axis].setChecked(visible)
        cut_checks[axis].blockSignals(False)
        run_busy("Cutting %s ..." % axis, lambda: set_cut_visible(scene, axis, visible))
        refresh_texts()
        render()
        if axis == "x":
            draw_profile_graph()               # the yellow x-cut line in the graph
        status_bar.showMessage("Cut %s %s." % (axis, "shown" if visible else "hidden"))

    def move_cut(axis):
        '''Apply the slider position of one cut (and switch the cut on).'''
        run_busy("Cutting %s ..." % axis,
                 lambda: set_cut_position(scene, axis, cut_sliders[axis].value()))
        show_cut(axis, True)
        status_bar.showMessage("Cut %s moved to %d." % (axis, cut_sliders[axis].value()))
        print_status("cut %s moved" % axis)

    def make_cut_handlers(axis):
        '''Connect the check box and slider of one cut.'''
        def on_value(value):
            cut_values[axis].setText("%d" % value)
            if cut_sliders[axis].isSliderDown():
                status_bar.showMessage("Let go to move cut %s to %d" % (axis, value))
            else:
                move_cut(axis)                 # click on the track
        cut_checks[axis].toggled.connect(lambda checked: show_cut(axis, checked))
        cut_sliders[axis].valueChanged.connect(on_value)
        cut_sliders[axis].sliderReleased.connect(lambda: move_cut(axis))

    for axis in "xyz":
        make_cut_handlers(axis)

    def on_isolines_check(checked):
        '''Show or hide the density lines on the cuts.'''
        set_cut_isolines_visible(scene, checked)
        refresh_texts()
        render()
        status_bar.showMessage("Density lines %s." % ("shown" if checked else "hidden"))

    def on_markers_check(checked):
        '''Show or hide the min / max markers on the chosen cut.'''
        run_busy("Finding the lowest / highest values on the cut ...",
                 lambda: set_cut_markers_visible(scene, checked))
        refresh_texts()
        render()
        show_marker_status()

    def show_marker_status():
        '''Tell where the markers are, or that their cut is switched off.'''
        axis = marker_axis_combo.currentData()
        if not markers_check.isChecked():
            status_bar.showMessage("Markers hidden.")
        elif not cut_visible(scene, axis):
            status_bar.showMessage("Markers are drawn on cut %s: switch on cut %s." % (axis, axis))
        else:
            status_bar.showMessage("Markers on cut %s." % axis)

    def on_marker_axis(_):
        '''Move the markers to the chosen cut.'''
        run_busy("Finding the lowest / highest values on the cut ...",
                 lambda: set_marker_axis(scene, marker_axis_combo.currentData()))
        refresh_texts()
        render()
        show_marker_status()

    isolines_check.toggled.connect(on_isolines_check)
    markers_check.toggled.connect(on_markers_check)
    marker_axis_combo.currentIndexChanged.connect(on_marker_axis)

    def reset_cut(axis):
        '''Put one cut back to its start position (through the middle of the vehicle).'''
        start = int(SLICE_START[dataset][axis])
        cut_sliders[axis].blockSignals(True)       # move the knob without "moved" events
        cut_sliders[axis].setValue(start)
        cut_sliders[axis].blockSignals(False)
        cut_values[axis].setText("%d" % start)
        # A hidden cut only gets its new position; it is computed when shown.
        run_busy("Cutting %s ..." % axis, lambda: set_cut_position(scene, axis, start))
        if cut_visible(scene, axis):
            refresh_texts()
            render()
            if axis == "x":
                draw_profile_graph()
        status_bar.showMessage("Cut %s back at its start position %d." % (axis, start))
        print_status("cut %s reset" % axis)

    for axis in "xyz":
        cut_resets[axis].clicked.connect(lambda checked=False, axis=axis: reset_cut(axis))

    def refresh_color_help():
        '''Explain the chosen color scale + source combination in plain words.'''
        name, what, good, watch, when = COLOR_HELP[(color_state["source"], color_state["mode"])]
        color_help.setText(
            "<b>%s</b><br>%s<br><br>"
            "<span style='color:#81c995'><b>Good:</b></span> %s<br>"
            "<span style='color:#f28b82'><b>Watch out:</b></span> %s<br>"
            "<span style='color:#fde725'><b>Use it when:</b></span> %s"
            % tuple(html.escape(text) for text in (name, what, good, watch, when)))

    def on_color_change(_=None):
        '''Color scale or source changed: recompute the mapping, never the geometry.'''
        color_state["mode"] = mode_combo.currentData()
        color_state["source"] = source_combo.currentData()
        update_color_range(scene)
        refresh_color_help()
        refresh_texts()
        render()
        status_bar.showMessage("Colors: %s, fitted to %s." % (
            COLOR_MODE_NAMES[color_state["mode"]], COLOR_SOURCE_NAMES[color_state["used_source"]]))

    mode_combo.currentIndexChanged.connect(on_color_change)
    source_combo.currentIndexChanged.connect(on_color_change)

    def on_crop(checked):
        '''Only the area around the vehicle, or the whole simulation domain.'''
        run_busy("Changing the area ...", lambda: set_cropped(scene, checked))
        refresh_texts()
        render()
        status_bar.showMessage("Showing %s." % ("only the area around the vehicle" if checked
                                                 else "the whole simulation area"))

    crop_check.toggled.connect(on_crop)

    def on_reset_view():
        '''Back to the start camera.'''
        set_view(scene, scene["start_view"])
        render()
        status_bar.showMessage("Back to the start view.")

    reset_button.clicked.connect(on_reset_view)

    def on_details(checked):
        '''Show or hide the numbers and the isovalue check.'''
        details_label.setVisible(checked)
        refresh_texts()

    details_check.toggled.connect(on_details)

    def on_profile_check(checked):
        '''Show or hide the profile lines in the 3D view (the graph stays).'''
        set_profiles_visible(scene, checked)
        render()

    profile_check.toggled.connect(on_profile_check)

    def on_graph_click(event):
        '''Click in the graph: put the front-back cut (x) at the clicked x and show it.'''
        if event.inaxes is not axes or event.xdata is None:
            return
        slider = cut_sliders["x"]
        x = int(min(max(round(event.xdata), slider.minimum()), slider.maximum()))
        slider.blockSignals(True)
        slider.setValue(x)
        slider.blockSignals(False)
        cut_values["x"].setText("%d" % x)
        run_busy("Cutting x ...", lambda: set_cut_position(scene, "x", x))
        show_cut("x", True)
        status_bar.showMessage("Cut x moved to %d (clicked in the graph)." % x)
        print_status("cut x from graph")

    canvas.mpl_connect("button_press_event", on_graph_click)

    # ------------------------------------------------------------------ start state
    refresh_check()
    refresh_color_help()
    refresh_texts()
    draw_profile_graph()
    print_status("start")
    print("--- %s: pressure along the body ---" % dataset)
    for line in profile_summary_lines(profiles, number_format):
        print(line)
    status_bar.showMessage("Ready. Drag in the 3D view to turn it.")

    # Keep the VTK widget reachable (tests, and so Python does not free it early).
    main_window.vtk_widget = vtk_widget
    return main_window


def main(dataset=DATASET):
    '''Show MW.4 in a Qt window; blocks until the window is closed.'''
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    main_window = build_window(dataset)
    main_window.show()
    # Initialize after show(): the render window needs the native window of the widget.
    main_window.vtk_widget.Initialize()
    main_window.vtk_widget.Start()
    application.exec()


if __name__ == "__main__":
    # python mw4_app.py car  -> dataset from the command line
    main(sys.argv[1] if len(sys.argv) > 1 else DATASET)
