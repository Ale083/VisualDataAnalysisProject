# Poster content plan

Plan for the final poster: the story we want to tell, the persona questions and their
answers, what we built, and the hypotheses we found in the data. All numbers were measured on the
real data sets (2026-12-14 .. 15). The appendix at the end says how to check every answer live in
MW.4, so it doubles as a demo script and as preparation for questions.

Changes to existing code files are listed separately in `poster/team_changes.md`.

---

## Deadlines and poster requirements

- **Final submission: 2027-01-03 23:55**
  - software as .zip → seafile.rlp.net
  - poster as PDF → Moodle
- **Poster:** DIN A1, English or German, 2,500–6,000 characters including spaces, link to the software
  - must contain: results, what the app does, how to use it, lecture techniques used, which team member did which part
- **Presentation: 2027-01-11**, 5 min talk + 5 min questions, including a live demo
- 10 of the 30 minutes of the oral exam are about this assignment → everyone must be able to explain the whole program, including the parts written by others

## Not checked yet

- Running on Windows (PySide6 must be installed: `pip install -r requirements.txt`)
- Real mouse use and small window sizes (tested only on Linux, where the window is always maximised)

---

## Poster structure (the story)

1. **Data and personas**
   - Data: CFD simulation of air pressure and density around a train (ICE) and a car (BMW)
     (→ comparison table in the hypothesis "normalised by the free-stream values")
   - Personas: an automotive aerodynamics engineer and a fluid-mechanics student (→ section "Personas")
2. **What we built to answer the personas**
   - Told in two stages:
     1. **Learning the concepts (MW.1 – MW.3):** to learn VTK first, each task implements one concept
        in its own VTK window (statistics and extrema, cutting plane and color map, isolines,
        isosurfaces). The Tk launcher (`main.py`) opens each window.
     2. **Answering the personas (MW.4):** an all-in-one app that brings these concepts together
        in one Qt window (3D view, cuts, isosurfaces, pressure-profile graph, extreme-value buttons).
3. **The concepts used, and how they answer the personas**
   - e.g. isosurface, isolines, color map (viridis), cutting planes, pressure-profile graph
   - this is where the "lecture techniques used" requirement is covered
4. **Screenshots**
   - next to each answer, the screen that shows it

Poster requirements that do not have a place in this flow yet: how to use the app, who did which
part, the software link, data limitations and future work (→ sections below).

---

## Personas

The 6 questions of the assignment PDF are split between two personas, 3 each. The poster does not
follow the MW numbering; it goes "why does this person want to know this → how does our program
answer it". The persona introduction follows the 4-point frame of exercise 3.2.3 (target audience).

### Persona introduction

| | Aerodynamics engineer (car) | Fluid-mechanics student (train) |
|---|---|---|
| How did they get the data? | from the CFD team while developing a new car | from the professor, as course or lab material |
| Why are they interested? | fuel economy, EV range, high-speed stability | to see the principles from the lecture in a real flow around a vehicle |
| What do they want to know? | where to change the shape (location and numbers) | where and why pressure and density change |
| Visualization literacy | high | low |

### Question assignment and why

Each question is rephrased the way that person would actually ask it.

**Aerodynamics engineer (car data)**: fuel economy, EV range, high-speed stability

#### Q3. Where on the car body is the pressure highest and lowest? (→ fuel economy, range)

**Why it matters to the engineer:** high pressure on forward-facing surfaces pushes the car
backwards. This drag costs fuel and EV range. To decide which part to refine first, the engineer
needs to know where the pressure is strongest and weakest.

> "Where does the air push hardest on the body, and where does it pull hardest? If that is a part
> like the bumper or the mirror, refining that part first will reduce drag."

#### Q6. How does the pressure change along the underbody, from front to rear? (→ high-speed stability)

**Why it matters to the engineer:** if the pressure under the car is higher than above it, the car
lifts, the tyres lose grip, and the car becomes unstable at speed. A lifting rear is especially bad:
the rear slides out more easily in fast corners.

> "How does the pressure under the car change from front to rear? If I know whether the front or
> the rear lifts, I can judge high-speed stability and decide where to refine the underbody, e.g.
> the diffuser."

#### Q1. At which point along the car does the pressure change most? (→ fuel economy: where the flow separates)

**Why it matters to the engineer:** where the pressure rises again steeply, the flow detaches from
the body (separation), and the wake behind it increases drag. Q3 asks "where is it strongest";
Q1 asks "where is the flow at risk of separating".

> "Where along the car does the pressure change most steeply? If the steep rises are the candidates
> for separation, smoothing the shape there (rear window angle, end of the boot) will reduce drag."

**Fluid-mechanics student (train data)**: checking what was learned in the lecture

#### Q2. Where are the highest and lowest pressure regions around the train? (Bernoulli, stagnation point)

**Why it matters to the student:** the lecture says, by Bernoulli's principle, "where the air stops
(stagnation point) the pressure is highest, where it flows fast around an edge it is lowest". This
is the step of checking that on real train data.

> "I learned that pressure is highest where the air stops at the nose, and lowest where it runs
> fast around an edge. Is that true for a real train? If not, why not?"

#### Q4. How does the air density change around the train? (compressibility)

**Why it matters to the student:** in the incompressible Bernoulli equation (p + ½ρv² = const), the
density ρ is not a variable but a value held constant.

> "This equation assumes constant density. How much does the density actually change in our data?
> If it hardly changes, I can use this equation to get other values, such as the speed, from the
> pressure."

#### Q5. How does the pressure change from the front to the back? (adverse pressure gradient, wake)

**Why it matters to the student:** the lecture says "where the pressure rises again (adverse pressure
gradient), the flow separates from the surface, and a wake forms behind it". This is the step of
finding where that happens on a real train.

> "Following the train, where does the pressure fall and where does it rise again? Can this data
> also show the wake behind that rise?"

### Link to the design

- **Student (low visualization literacy):** plain-language explanations in the Qt UI, preset
  buttons, the meaning labels in MW.3.1 ("stagnation zone") → reach the key regions without
  difficult controls.
- **Engineer (high visualization literacy):** color range modes (balanced, equalized, full range),
  free x/y/z cuts, direct control of the isovalue. The weakness of colors alone (no "how much") is
  covered by the pressure-profile graph (front-to-rear pressure with ▲▼ values).

---

## What we built to answer the personas (poster part 2)

We built it in two stages. First we split the tasks between us and implemented one VTK concept per
task, each on its own (MW.1 – MW.3.2). Then we brought those results together in one all-in-one app
(MW.4) that answers the persona questions.

### Stage 1: learning the concepts (MW.1 – MW.3.2)

One file and one VTK window per task. The Tk launcher (`main.py`) has a button per task and data set.

| Task | File | What it does | Concepts used (lecture slides) |
|---|---|---|---|
| MW.1 | `mw1.py` | Prints point / cell counts, cell types, bounding box, min / max (with location), mean and median of pressure and density. Draws the bounding box and 4 spheres at the extrema | unstructured grids and cell types (4.11 – 4.15) |
| MW.2.1 | `mw2.py` | Cut orthogonal to the driving direction (x), pressure in viridis, color bar. Slider and ←/→ keys move the cut | cutting planes and color maps (5.15 – 5.29) |
| MW.2.2 | `mw2.py` | 10 density isolines with value labels on the same cut | isolines, marching squares (5.7 – 5.12) |
| MW.2.3 | `mw2_3.py` | Markers and a legend at the min / max of pressure and density in the cut | preattentive color (2.6 – 2.10) |
| MW.3.1 | `mw3_1.py` | 3 density isosurfaces (Low, Wrap, High) with meaning labels | isosurfaces, marching cubes (5.31 – 5.42) |
| MW.3.2 | `mw3_2.py` | Pressure in viridis on the MW.3.1 surfaces, one color bar | isosurface + color map |

- One rule, `mw3_2.interesting_isovalues`, picks the three isovalues for MW.3.1, MW.3.2 and MW.4:
  Low = density minimum + 5 % of the range, Wrap = the value that wraps the vehicle in one layer,
  High = the density at the point of highest pressure.

### Stage 2: answering the personas (MW.4)

One Qt window with a 3D view, a pressure graph and a control panel.
Most of MW.4 is the stage-1 work brought together, not new features. Where each feature comes from:

| MW.4 feature | Based on |
|---|---|
| Location of the highest / lowest pressure of the whole data set (preset buttons) | MW.1 (extrema and their location) |
| x / y / z cuts with pressure in viridis | MW.2.1 (one x cut → three directions) |
| Density isolines with value labels on the cuts | MW.2.2 |
| Min / max markers and legend on a cut | MW.2.3 (calls the `mw2_3` marker and legend functions directly) |
| Density isosurfaces Low / Wrap / High and their meaning | MW.3.1 (shares `interesting_isovalues`) |
| Pressure in viridis on the isosurfaces, color bar | MW.3.2 |
| **New in MW.4** | roof / underbody pressure graph linked to the 3D view (click → move the cut), fixed color range and isoline values so cuts can be compared, preset buttons, Qt control panel |

The code is split into three files along the visualization pipeline of the lecture
(1.30: Data → Filtering → Mapping → Rendering):

| File | Role | Pipeline stage |
|---|---|---|
| `mw4_analysis.py` | reads the data; ambient value (inlet air); pressure extrema; the 3 presets; isosurface check; roof and underbody pressure profiles from the body outline | Data, Filtering (numbers only, draws nothing) |
| `mw4_pipeline.py` | isosurface → normals → region clip → pressure color; x/y/z cuts; density isolines and min/max markers on the cuts; profile lines; color bar | Filtering, Mapping, Rendering (VTK, knows nothing about Qt) |
| `mw4_app.py` | Qt window, 3D view, pressure graph below (matplotlib), panel on the right | Interaction |

Imports go one way only: `main.py → mw4_app → mw4_pipeline`, `mw4_app → mw4_analysis`.
So the analysis and the VTK scene can be tested without opening a window.

**Screen layout**
- **3D view:** density isosurface (color = pressure), x/y/z cuts (color = pressure, white lines =
  density), roof and underbody lines, markers.
- **Pressure graph:** roof line (white) and underbody line (pink) from front to rear.
  ▲ highest, ▼ lowest, dashed line = steepest change. Clicking the graph moves the x cut there.
- **Panel on the right:**
  - Surface: 3 preset buttons (Whole vehicle, Lowest pressure, Highest pressure), density slider
    and input box, opacity
  - Pressure along the body: summary numbers of the graph, show the lines in 3D
  - Cuts through the air: switch x/y/z cuts on, position sliders, Reset, density lines on/off,
    min/max markers on/off and the cut that gets them (x/y/z, default x)
  - Colors and view: color range mode (balanced 2–98 %, equalized, full range), color reference
    (surface / whole region), only the region around the vehicle, back to the start view
  - Show details: color range values, min / max per cut, isosurface check results

**Design decisions**
- **The color range and the isoline values of the cuts are fixed, independent of the cut position.**
  Only then can cuts at different positions be compared by color and by lines.
  (MW.2 adapts them to each cut.)
- **The extreme-value buttons separate "single point" from "region".** On the train, the single
  highest-pressure point (gap between the cars) is not where the large high-pressure region is (nose tip).
- **Presets Low / High are moved a little toward the ambient value so the surface is big enough.**
  A value right next to an extremum gives a tiny surface around one point.
- **The ambient value is the inlet (free-stream) air:** train 1.0000, car 1.29251 kg/m³. The median
  of all points is biased toward disturbed air, because the grid is much denser near the vehicle.
- **Pressure gets color, density gets shape (isosurfaces, isolines).** 5 of the 6 questions are
  about pressure, and color is the easiest to read. The reverse (density color on a pressure
  isosurface) would only show temperature differences (density varies by 24–49 % of its full range
  on a pressure isosurface); no persona asks about temperature, so we left it out.
- **Min / max markers are drawn on one chosen cut only,** with the cut named in the legend
  ("cut x: min pressure"). With markers on all three cuts it was impossible to tell which marker
  belongs to which cut.

**Stability (the old version crashed)**
- The old MW.3.2 (VTK window + Tk launcher) ran a VTK event loop inside the Tk event loop, and on
  every render a Python function measured VTK text to lay out its panel. The call order in the
  segfault report pointed to exactly that.
- MW.4 builds the panel from Qt widgets, so no Python callback runs during rendering. The VTK view
  is a widget inside the Qt window, so there is only one event loop.
- Heavy work runs once when a slider is released, and input is blocked while it runs, so the next
  click cannot interrupt it.
- The region clip now uses a non-merging point locator (car cut 2.97 s → 0.03 s).
- The original crash could not be reproduced, so "fixed" cannot be proven. The most likely cause
  was removed by design, and it has not crashed since in our tests.

### Who did what (by task)

| Task | Team member |
|---|---|
| MW.1, MW.2.1, MW.2.2, Tk launcher `main.py` | Ale083 |
| MW.2.3, MW.3.1 | ladyme12120 |
| MW.3.2, MW.4 | Babogaeguri |

### Existing files changed while integrating

Small changes to `mw1.py`, `mw2.py`, `mw3_1.py` and `main.py` are listed with their reasons in
`poster/team_changes.md`.

### How to use

- Install: `python -m pip install -r requirements.txt` (numpy, vtk, matplotlib, pyside6-essentials).
  Install VTK with pip (9.7 works). The older VTK 9.2 from the Ubuntu apt package could not read these .vtu files.
- Data: put the 4 .vtu files into `VIS_2026_WS_Data/Car_BMW/` and `VIS_2026_WS_Data/Train_ICE/`.
- Run: `python main.py` → choose task and data set in the launcher. MW.4 alone:
  `python mw4_app.py train` (or `car`).
- MW.4 mouse: left drag = rotate, wheel = zoom, Shift + left drag = pan, Ctrl + left drag = roll.

---

## How the concepts answer the personas (poster part 3)

For each question: the answer the persona gets, and where the technique that shows it comes from in
the lecture (slide numbers). Anything not found in the lecture material is listed as
"additional (not in the lecture)". What to do and what to look at in MW.4 is in the appendix.

### Aerodynamics engineer (car data)

**Q3 Highest / lowest pressure on the body → fuel economy, range**
- **Answer:** the air pushes hardest on forward-facing surfaces. On the centreline that is the
  **front bumper** (102277 – 102432 Pa); the single highest point of the whole car is the
  **side mirror** (102710 Pa). Both cause drag, so bumper and mirror are the first candidates for
  shape refinement. The lowest pressures are at the front edge of the roof (100128 Pa; an
  upward-facing surface, so more lift than drag) and at the lower edge near the front wheel (98340 Pa).
- **Link to the lecture:**
  - isosurface and marching cubes (5.31 – 5.42); on an unstructured grid (4.14) the isosurface is
    computed per cell type.
  - pressure color on the isosurface: color maps (5.15 – 5.18) and viridis (5.21, 5.27);
    windowing the color range to part of the values (5.16 – 5.17).
  - front-to-rear pressure graph: line chart (6.84).
  - extreme-value buttons that fly the camera there: overview first, details on demand
    (Shneiderman's mantra 9.10, zoom and pan 9.12).

**Q6 Pressure along the underbody, front to rear → high-speed stability**
- **Answer:** the underbody pressure is high below the bumper, drops under the front, is flat under
  the middle, reaches its lowest at the rear axle (100719 Pa) and rises again toward the rear end.
  Underbody minus roof on the centreline: front half −105 Pa (pressed down), rear half +43 Pa
  (slight lift). **Nearly neutral, with a slight tendency of the rear to lift**, so the rear
  underbody (diffuser) is a candidate for refinement. These are centreline values only, not the
  lift of the whole car.
- **Link to the lecture:**
  - cutting planes with color mapping (5.5, 5.29); moving axis-parallel cuts (5.56 – 5.57);
    values on the cut come from interpolation inside the cells (4.20 – 4.25, 5.29).
  - underbody pressure graph: line chart (6.84).
  - clicking the graph moves the x cut in the 3D view: linking of views (9.14).
  - fixed color range while moving the cut: normalising and fixing the color map range (5.16).

**Q1 Where the pressure changes most → fuel economy**
- **Answer:** the steepest drop is right behind the front bumper (accelerating flow, little risk of
  separation). What matters more to the engineer is where the pressure **rises again steeply**
  (adverse pressure gradient): from the rear end of the roof to the rear window and boot
  (x ≈ 2700 – 3300, 100580 → 101463 Pa), and the underbody behind the rear axle. These are the
  separation candidates, i.e. where to refine the rear window angle, a spoiler, or the diffuser.
- **Link to the lecture:**
  - reading slopes in a line chart (6.84); comparing a side view (y cut) and positions along the car
    (x cuts) with cutting planes (5.29, 5.56 – 5.57).
  - slight smoothing of the profile before plotting: the filtering stage of the visualization
    pipeline (1.30).
- **Additional (not in the lecture):** finding the point of largest slope (dp/dx) and marking it with
  a dashed line in the graph and a sphere in 3D.
- **Limitation:** the dashed line and sphere use the size of the slope, not its sign, so they point at
  the bumper drop. The rising part has to be followed by eye in the graph.

### Fluid-mechanics student (train data)

**Q2 Highest / lowest pressure regions → Bernoulli, stagnation point**
- **Answer:** as in the lecture. The large high-pressure region is around the **nose tip
  (stagnation point)**, where the air stops; the lowest pressure of the whole data set (0.9456) is
  where the air runs fast around the upper side edge of the nose. But the single **highest point**
  (1.0468) is not at the nose tip; it is at the side edge of the gap between the cars. That differs
  from the textbook and is a starting point for the crosswind hypothesis.
- **Link to the lecture:**
  - high / low regions: density isosurfaces and marching cubes (5.31 – 5.42), pressure color map
    and viridis on them (5.15 – 5.27).
  - single highest / lowest point: extreme-value buttons, overview to detail (9.10, 9.12).
  - color of the min / max markers: preattentive processing (2.6 – 2.10).
    Shape (sphere = pressure, cube = density): Bertin's retinal variable shape (2.32).

**Q4 Density change → compressibility**
- **Answer:** density changes by only −6.0 % / +2.6 % relative to the free stream (1.0), and it
  changes in the same places as the pressure (on each cut, lowest pressure and lowest density are at
  the same point). So **the incompressible Bernoulli equation may be used.** Only at the nose
  shoulder, where the air is fastest, is it borderline. The density changes most around the nose
  (of the same 10 density lines, all 10 cross a cut at the nose, only 5 a cut through the body).
- **Link to the lecture:**
  - density isolines on the cut: isolines (5.7 – 5.9) and marching squares (5.11 – 5.12) applied to
    a cut through 3D data (a 2D technique used in 3D via cutting planes, 5.29).
    Cut color (pressure) + isolines (density) is the same combination as the lecture demo
    (5.30: slicing, color mapping, isolines).
  - min / max markers: preattentive color (2.6 – 2.10), Bertin's shape (2.32).
- **Additional (not in the lecture):** the 10 isoline values are fixed for all cuts instead of being
  adapted to each cut, so the number and spacing of lines can be compared between positions.

**Q5 Pressure from front to back → adverse pressure gradient, wake**
- **Answer:** the pressure falls around the nose (acceleration, lowest 0.9771), then rises again and
  recovers: an **adverse pressure gradient**. The same shape repeats on a small scale at the gap
  between the cars. Separation cannot be confirmed without velocity data, and the wake cannot be
  seen because the rear of the train is cut off by the end of the simulation domain.
- **Link to the lecture:**
  - front-to-rear pressure graph: line chart (6.84).
  - clicking the graph moves the x cut in 3D: linking (9.14); color map on the cut (5.29).

---

## Train data hypothesis: crosswind (2026-12-14)

**Hypothesis:** the train data looks like a simulation with a **crosswind from the −y side**. There is
no metadata about wind, so this cannot be confirmed, but all measurements below point the same way.

| Measurement (real data) | −y side | +y side |
|---|---|---|
| Mean pressure on the body side wall (x 5000..45000) | **1.0015** | 0.9977 |
| Lowest pressure at the nose side edge | 0.9856 | **0.9456** (lowest of the whole data set) |
| Mean pressure at the nose side edge | 1.0006 | 0.9692 |
| Location of the highest pressure of the data set | **here** (edge of the gap between the cars) | |

- The train is symmetric left / right, but the pressure is consistently higher on −y and lower on +y.
- The nose stagnation point (highest pressure at the nose, 1.0323) is not on the centre line but
  shifted to y = −761.
- The mirror position of the lowest point (607, 1275, 2951), i.e. (606, −1274, 2952), has an
  ordinary pressure of 1.0019.
- The highest point (1.0468) is a narrow vertical strip (95 points) at x = 25292..25325,
  y = −1527..−1394: air coming in on the windward side (−y) hits the front edge of the rear car.

**What it explains**
- Why the lowest pressure is at the nose edge on the **leeward side (+y)**: the flow accelerates
  strongly around that edge.
- Why the highest pressure is not at the nose tip but in the **gap between the cars on the windward
  side (−y)**.

**What it does not explain (open question)**
- The gap maximum (1.0468) is higher than the nose stagnation value (1.0323). In a steady flow the
  stagnation point should be the maximum. Possible causes are fluctuations in an instantaneous
  snapshot or grid resolution; the data alone cannot decide.

**Where it is used on the poster**
- interpreting the train results (Q2 highest / lowest regions, Q5 front-to-back change, MW.1 extrema)
- a concrete example for the row "no description of the simulation conditions" in the data
  limitations table

---

## Train data hypothesis: normalised by the free-stream values (2026-12-14)

**Hypothesis:** the train's pressure and density are stored as **ratios to the free-stream values
(p∞, ρ∞)**. A value of 1.0228 means "2.28 % higher than undisturbed air".

- A CFD simulation fixes at the domain inlet (the wall where air comes in) "incoming air has this
  pressure and this density". This is a **boundary condition**. This data seems to set those inlet
  values to 1.
- So the reference is not a single point but **all the air far upstream that the train does not affect**.

| Region (real data) | Points | Pressure | Density |
|---|---|---|---|
| train inlet wall (x < −49900) | 1,177 | 1.00000 – 1.00009 | 1.00000 – 1.00006 |
| train far upstream (x −45000..−35000) | 6,361 | 1.00000 – 1.00011 | 1.00000 – 1.00008 |
| train 5–10 m ahead of the nose (x −10000..−5000) | 7,200 | 0.99967 – 1.00397 | 0.99976 – 1.00283 |
| train, whole data set | 1,068,701 | 0.94558 – 1.04679 | 0.93974 – 1.02617 |
| car inlet wall (for comparison) | 777 | 101325.0 – 101325.1 Pa | 1.29251 kg/m³ |

- Thousands of points at the inlet and far upstream are all 1.0000 – 1.0001; values move away from 1
  closer to the nose.
- The car data is not normalised: inlet pressure **101325 Pa (standard atmosphere)** and density
  1.29251 kg/m³, in physical units. The two data sets are stored differently, which is why only the
  train has no units.

  | | Train | Car |
  |---|---|---|
  | Kind of data | simulation | simulation |
  | Stored as | ratio to free stream (no unit) | physical units |
  | Inlet (free-stream) pressure | 1.0000 | 101325 Pa |
  | Inlet (free-stream) density | 1.0000 | 1.29251 kg/m³ |

  - Both are simulation results, not measurements. The difference is only units or no units.
  - Putting the car inlet values into the ideal gas law (p = ρRT) gives 0 °C (−0.05 °C):
    it looks like "standard pressure, air at 0 °C" (inferred from the values, not from metadata).
- The median of the whole data set (density 0.9956) is not the reference. Grid points are dense near
  the train surface and sparse in the far field, so the median is biased toward the air around the train.

**Limitation**
- Inferred from the values, not confirmed by metadata. The real pressure and density (physical
  units) of the train case are unknown.

**Where it is used on the poster**
- introducing the train data ("why no units": ratio to the free stream)
- the reference value and −6.0 % / +2.6 % in student question Q4
- the premise of the hypothesis "train speed estimate" below
- example for "no description of the simulation conditions" in the limitations table

---

## Train data hypothesis: estimated train speed (2026-12-14)

**Hypothesis:** putting the pressure and the density at the nose stagnation point into the
compressible formulas gives **the same speed** from both: about Mach 0.21, about 260 km/h. That is
below the usual limit for treating air as incompressible (Mach 0.3).

| Measurement (real data) | Value |
|---|---|
| Pressure / density far upstream (x ≈ −40000) | 1.0001 / 1.0001 |
| Nose stagnation point (highest pressure at the nose) | (−1495, −761, 1036) |
| Pressure / density at the stagnation point | 1.0323 / 1.0228 |
| Speed from pressure | Mach 0.213, about 261 km/h |
| Speed from density | Mach 0.212, about 260 km/h |

- Formulas (how much pressure and density rise when the air is brought to rest, air γ = 1.4):
  - pressure: p_stag / p_upstream = (1 + 0.2 M²)^3.5
  - density: ρ_stag / ρ_upstream = (1 + 0.2 M²)^2.5
  - speed: M × 340 m/s (speed of sound)
- Upstream pressure and density are both 1.0001, so the data seems normalised to "ambient air = 1".
  Therefore the upstream value 1.0 is the right reference, not the median (density 0.9956).
  (With the median, pressure gives Mach 0.223 and density Mach 0.233, which disagree.)
- The key point is that pressure and density **independently** give the same speed: the density
  follows the pressure, and by the amount the formula predicts.

**Limitations (must be called an "estimate" on the poster)**
- The data has no velocity, so the speed cannot be compared with anything.
- The normalisation is inferred from upstream values, not confirmed by metadata.
- If the crosswind hypothesis is right, this is the relative speed of wind and train combined, which
  may differ from the train's own speed.

**Where it is used on the poster**
- student question Q4 (density change, why the incompressible assumption is fine)
- limitations table, row "no velocity field": with velocities this estimate could be checked.

---

## Car data hypothesis: the highest density is a numerical artefact (2026-12-15)

**Hypothesis:** the car's highest density (1.44084 kg/m³ at (2226, 10843, −337)) is not produced by
the flow but is a **numerical artefact** at the road (floor) boundary.

| Evidence (real data) | Value |
|---|---|
| Points with density > 1.31 | 159 (of about 4.3 million) |
| Where they are | all within 3 mm of the road (z = −337), y 6149–15277 (the body ends at y ≤ 1032); none near the car |
| Pressure at the highest-density point | 101370 Pa (about the same as ambient 101325 Pa); only the density is ~11 % higher |
| Temperature from the ideal gas law (p = ρRT) | **−28 °C** at that point; 0–4 °C everywhere else (median 0.55 °C) |
| Density at increasing distance from that point | 0 mm 1.4408 → 1 mm 1.3522 → 6 mm 1.3040 → 15 mm 1.2876 (normal) |
| For comparison: highest-pressure point (side mirror) | density 1.3005, about 2 °C, normal |

- Pressure is normal, only the density spikes, and it is back to normal within 15 mm.
- There is no aerodynamic reason for one spot on the road to be almost 30 °C colder.
- As a side result, the median temperature of 0.55 °C supports the "standard pressure, 0 °C" hypothesis.

**What we cannot rule out**
- We do not know the simulation setup. A cold-wall condition on the floor would make it possible.

**Effect on our program**
- MW.1 – Car: the orange sphere (highest density) points to the floor about 10 m from the car. It
  has to be explained as an outlier.
- MW.3.1 / MW.3.2 High surface: not affected (it uses the density at the highest-pressure point, 1.3005).
- MW.3.1 / MW.3.2 **Low surface: affected.** Low = minimum + 5 % of the density range, and the range
  maximum is this outlier. With the range 1.25335 – 1.44084, Low = 1.2627. Without the 159 floor
  points the maximum is below 1.31 and Low would be about 1.256. So the Low surface is drawn at a
  slightly higher value than intended and is slightly larger. (Code not changed; something to
  explain if asked.)
- MW.2, MW.4: not affected; the color ranges are mostly the 2–98 % percentiles.

**Where it is used on the poster**
- data limitations (even simulation data contains numerical errors)
- MW.1 – Car results (location of the orange sphere)

---

## Data limitations and future work

The poster lists the data limitations and turns them into future work: what more data and
information would allow.

| Limitation | What it prevents | Data / information that would help |
|---|---|---|
| No velocity field, only pressure and density | cannot show directly where the flow separates; only estimated from pressure | velocity vectors → streamlines, separation regions |
| No time dependence (one steady state) | cannot show the train passing by or pressure waves spreading | time-resolved results (3D + t) |
| Only one driving condition | no comparison between speeds or shapes | results for several speeds and shape variants → comparative visualization |
| No force information such as the drag coefficient | cannot tell the engineer "how much better" in numbers | wall shear stress, drag and lift coefficients |
| No description of the simulation conditions (units, speed, reference state) | the train values look normalised (about 1.0) but this cannot be confirmed | metadata (units, inflow speed, reference pressure and density) |

---

## Appendix: checking each question in MW.4

For each question: what to do in MW.4 and what you should see. Where an earlier window (MW.1 –
MW.3.2) shows the same thing, it is noted as "(same feature: …)". All numbers were measured on the
real data (2026-12-14 .. 15).

### Student persona: fluid-mechanics student (train data)

#### Q2. Where are the highest and lowest pressure regions around the train?

**1) MW.4 – Train, "Lowest pressure" / "Highest pressure" buttons (single point)**
- Press each button and watch where the camera goes. Both go to the **single lowest / highest
  pressure point of the whole data set**.
- **What to see:**
  - Lowest 0.9456: upper side edge of the nose (x = 607), where the air accelerates around the edge.
  - Highest 1.0468: not at the nose but at the side edge of the **gap between the two cars**
    (x = 25325). This differs from the textbook "highest at the nose tip" (→ crosswind hypothesis).
  - The tooltip and the status bar say "the single point is in the gap; the high-pressure region is
    at the nose tip".
- (same feature: MW.1 – Train, blue and red spheres)

**2) MW.4 – Train, density surface (region)**
- Press "Highest pressure", then "Back to the start view": the whole high-pressure-side density
  surface is visible. Do the same with "Lowest pressure" for the low side.
- **What to see:** the high-side surface (density 1.0188) sits mostly on the **nose tip**, with a
  small piece in the gap between the cars: where the air stops and the pressure rises (stagnation).
  The low-side surface (0.9441) sits at the upper edge of the nose. The surface color is pressure.
- (same feature: MW.3.1 – Train High / Low surfaces, MW.3.2 – Train with pressure color. MW.3.1 uses
  High = 1.0213; MW.4 moves it a little toward the ambient value, to 1.0188, so the surface is big enough.)

**3) MW.4 – Train, markers on the x cut (lowest pressure = lowest density)**
- Switch on the x cut, move the slider to 607, and switch on "Lowest / highest values on cut"
  (leave the box next to it at x).
- **What to see:** the blue sphere (lowest pressure) is inside the green cube (lowest density):
  the lowest pressure and lowest density of the whole data set are the same point.
- (same feature: MW.1 – Train, small blue sphere inside the large green one; MW.2.3 – Train)

#### Q4. How does the density change around the train?

**1) MW.4 – Train, markers on the x cut (does density follow pressure?)**
- Switch on the x cut and "Lowest / highest values on cut" (box next to it at x), then move the cut
  from front to back. "Show details" gives the distance between the points
  ("min p to min density: … apart").
- **What to see:** at almost every position the blue sphere (lowest pressure on the cut) is inside
  the green cube (lowest density on the cut), and red (highest pressure) and orange (highest density)
  nearly overlap. Distances (mm; the train cross section is about 3600 high):

  | Cut x | lowest p ↔ lowest density | highest p ↔ highest density |
  |---|---|---|
  | 100 (nose) | 0 | 31 |
  | 607 (lowest point of the data set) | 0 | 46 |
  | 1000 | 0 | 0 |
  | 10000 | 0 | 0 |
  | 22000 (start position) | 110 | 0 |
  | 25300 (gap between the cars) | 0 | 0 |
  | 40000 | 0 | 430 |

- (same feature: MW.2.3 – Train)

**2) MW.4 – Train, density lines on the x cut (where does density change most?)**
- With the x cut on, 10 white density lines are drawn on it ("Density lines on the cuts", on by
  default). Put the cut at the nose (x ≈ 100) and then at the body (x ≈ 22000) and compare the number
  of lines and their labels.
- **What to see:** the 10 values (0.9717 – 1.0071, step 0.0039) are **the same on every cut**, so many
  closely spaced lines mean a strong density change.

  | Cut position | Lines visible | Density range on the cut |
  |---|---|---|
  | nose x = 100 | 10 | 0.9408 – 1.0079 |
  | behind the nose x = 1000 | 8 | 0.9464 – 1.0023 |
  | body x = 22000 | 5 | 0.9814 – 1.0020 |
  | gap between the cars x = 25300 | 8 | 0.9793 – 1.0253 |

- The cut color is pressure, the lines are density: both on one cut.
- (same feature: MW.2.2 – Train. But MW.2.2 fits its 10 lines to each cut's own range, so it always
  shows 10 lines and the body even looks denser. To compare positions there, compare the label
  values, not the line spacing.)

**3) MW.4 – Train, "Show details" (how much does it change?)**
- Switch on "Show details" and look at the CHECK part at the bottom.
- **What to see:** "ambient 1.0000" is the reference (undisturbed air at the inlet far ahead of the
  train), and "in range 0.9397 .. 1.0262" is the density range of the whole data set. That is only
  **−6.0 % / +2.6 %** of the reference: the number that shows the air can be treated as nearly
  incompressible at this speed.
- (same feature: MW.1 – Train console output, density min and max)
- See also the hypothesis "estimated train speed": speeds from pressure and density agree.

#### Q5. How does the pressure change from front to back?

**1) MW.4 – Train, graph below the 3D view**
- Follow the white roof line from front to back:
  - highest 1.0126 at the nose (x = −1172)
  - lowest 0.9771 right behind the nose (x = 1952)
  - rises again and levels off at about 0.995
  - a spike at the gap between the cars
  - a slight rise toward the rear
- **What to see:** the part after the minimum where the pressure **rises again** is the adverse
  pressure gradient. Clicking the graph moves the x cut there, so look at the cut's color in 3D too.
- The pink underbody line has its lowest value 0.9639 right behind the nose (x = −896) and rises slowly
  toward the rear.

**1-1) MW.4 – Train graph: the gap between the cars (x ≈ 25000)**
- Click near x ≈ 25000 in the graph and zoom in.
- **What to see:** the nose pattern "impact → acceleration → recovery" repeats **on a small scale**.

  | Position (white roof line) | Pressure | Meaning |
  |---|---|---|
  | front car body (x ≈ 22000–24000) | about 0.9955 | flat |
  | just before the gap (x = 24537) | 0.9969 | slight rise |
  | front face of the rear car (x = 25325) | **1.0058** | air hits the rear car (small stagnation point) |
  | just behind the front edge of the rear car (x = 25418) | **0.9897** | accelerates around the edge |
  | x = 25989 → 26254 | 0.9939 → 0.9961 | recovers (adverse pressure gradient) |
  | after that | about 0.996 | flat again |

- Smaller than at the nose: the nose goes 1.0126 → 0.9771 (difference 0.036) and takes thousands of mm
  to recover; the gap goes 1.0058 → 0.9897 (difference 0.016) and recovers within about 1000 mm,
  because the rear car is shielded by the front car.
- The pink underbody line has the same shape: it drops at the end of the front car just before the gap
  (x = 24709, 0.9846), rises at the front face of the rear car (1.0030), drops again (0.9896) and recovers.
- The graph shows values on the train centreline (y = 0). The highest pressure of the data set
  (1.0468) is in the same gap but at the side edge (y ≈ −1500), so it is much higher than the graph
  (→ crosswind hypothesis).

**⚠️ Rear end of the train: the wake cannot be seen**
- The train body ends at x = 46697 and the simulation domain at x = 46754, only 57 further. The rear
  of the train is therefore **cut off by the end of the domain**, not a real tail. Check by eye in
  MW.1 – Train that the train reaches the right-hand wall.
- So there is no air behind the tail in the data, and **the wake cannot be seen in this data.**
- Q5 answer: "From front to back we see a favourable pressure gradient (acceleration) → an adverse
  pressure gradient (deceleration, recovery) → a flat part, and the same pattern repeats on a small
  scale at the gap between the cars. The wake lies outside the data domain."
- This limitation also goes into "Data limitations" on the poster.

### Engineer persona: automotive aerodynamics engineer (car data)

The car data is **one half of the car** (y ≥ 0; y = 0 is the car's centre plane). The body spans
x = −848 (front) to x = 3914 (rear); pressure is in Pa.

#### Q3. Where on the car body is the pressure highest and lowest?

**1) MW.4 – Car, graph below the 3D view**
- Look at the ▲ (highest) and ▼ (lowest) marks in the graph and the numbers in the panel. These are
  pressures **on the body surface**, not in the air.
- **What to see:**
  - highest: roof line 102277 Pa, underbody line 102432 Pa, both at the **front bumper** (x = −811)
  - lowest: roof line 100128 Pa at the **front edge of the roof** (x = 1212), where air coming over
    the windscreen speeds up around the edge
  - lowest on the underbody line: 100719 Pa (x = 2669, near the rear axle)

**2) MW.4 – Car, "Highest pressure" / "Lowest pressure" buttons**
- **What to see:** both buttons go to the highest / lowest point of the whole data set.
  - highest 102710 Pa: **side mirror** (796, 830, 637), where the air hits the mirror face head-on
  - lowest 98340 Pa: **lower edge near the front wheel** (−274, 862, −165)
  - why this differs from the graph (bumper): the graph measures only on the car's **centreline**,
    the buttons search the **whole car**.
- (same feature: MW.1 – Car red and blue spheres; MW.3.2 – Car High surface (yellow at the bumper,
  a yellow spot on the mirror) and Low surface (purple near the front wheel). The orange sphere in
  MW.1 – Car (highest density) is the floor outlier about 10 m from the car (→ car hypothesis).)

**What the engineer gets: the level of the pressure (p(x) itself: where is it highest and lowest?)**
- **Points to:** mostly the front: bumper, mirror, front wheel.
- **Kind of problem:** air hitting the car head-on and pushing it.
- **Fix:** make forward-facing surfaces smaller and rounder (e.g. a smaller mirror).
- Like Q1 it locates candidate places for shape changes, but Q3 finds the front (head-on pressure)
  and Q1 the rear (separation candidates).

#### Q6. How does the pressure change along the underbody, from front to rear?

**1) MW.4 – Car, pink underbody line in the graph**
- Follow it from front to rear (mean per section):
  - below the front bumper (x −848..−500): 101272 Pa, high
  - front underbody (x −500..0): 100926 Pa, drops
  - middle of the floor (x 0..2600): about 101049 Pa, nearly flat
  - near the rear axle (x 2600..3000): 100910 Pa, low again (lowest 100719)
  - rear end (x 3000..3914): 101147 Pa, rises again (where the rear underbody sweeps up)
- **What to see:** if the underbody pressure is **higher than the roof, the car lifts**; if lower, it
  is pressed down (downforce). Underbody minus roof on the centreline, front and rear half:

  | Section | Underbody − roof | Meaning |
  |---|---|---|
  | front half | **−105 Pa** | front pressed down |
  | rear half | **+43 Pa** | rear lifts slightly |
  | whole | −31 Pa | very slightly pressed down overall |

  The front is pressed down and the rear lifts slightly. For high-speed stability a **lifting rear is
  the worse case**: less rear grip makes the rear slide out more easily in fast corners (oversteer).
  But the size is only a few % of the dynamic pressure estimated from the bumper stagnation point
  (about 1100 Pa). Conclusion: "nearly neutral, with a slight tendency of the rear to lift". These are
  centreline values only and cannot be taken as the lift of the whole car.

**2) MW.4 – Car, cuts**
- Click near the lowest point of the underbody line (x ≈ 2669): the x cut moves there. Look at the
  color in the gap under the car.
- Lower the z cut to underbody height to see the whole underbody pressure from above.
- **What a good shape looks like:** the space under the car should be at **lower pressure than its
  surroundings overall**, so the whole floor acts like a suction cup pressing the car down
  (downforce). Strictly, it must be lower than **above** the car (roof, bonnet) for the car to be
  pressed down; if higher, it lifts.
  - z cut: is the pressure under the floor **evenly** low? **High-pressure patches** in front of the
    wheels or around the axles lift the car.
  - x cut: on the same cut, is the pressure under the car lower than above it?
  - rear underbody: from the lowest point (rear axle, 100719 Pa) to the rear end, the pressure should
    recover **gradually** (the diffuser's job). Too steep and the flow separates and downforce is lost.
- For reference, the underbody pressure on the centreline is about 101000 – 101100 Pa under the middle
  of the floor, below the ambient air (inlet 101325 Pa).
- (same feature: MW.2.1 – Car x cut. The z cut exists only in MW.4.)

#### Q1. At which point along the car does the pressure change most?

**1) MW.4 – Car, dashed lines in the graph**
- A dashed line marks where the pressure changes most steeply on each line; the 3D view shows a sphere
  of the same color.
- **What to see:** both roof and underbody lines drop most steeply at the **front bumper** (x = −811),
  where the pressure that peaked at the bumper falls as the air flows around it.
- Apart from the front, the next steepest part of the roof line is **below the windscreen**
  (x ≈ 420–570): the pressure rises to 101968 Pa (air hits the windscreen), then falls to the lowest
  100128 Pa at the front edge of the roof (x = 1212). A candidate place for shape refinement.
- **Key part the dashed line does not show:** from the rear end of the roof (x ≈ 2700, 100580 Pa) to
  the rear window and boot (x ≈ 3300, 101463 Pa) the roof line **rises most steeply** (about
  3.3 Pa/mm at x ≈ 2746). The underbody line also rises most steeply behind the rear axle
  (x ≈ 2721). The dashed line ignores the direction and points at the bumper drop, so this rising
  part has to be found by following the graph by eye.

**What the engineer gets: the slope of the change (derivative dp/dx: where does it change fastest?)**
- The steepest part is **not at** an extremum (highest / lowest) but on the slope between extrema;
  at an extremum dp/dx = 0.
- The sign matters: dp/dx < 0 (pressure falling, accelerating) is little risk of separation;
  **dp/dx > 0 (pressure rising, adverse pressure gradient) is the separation candidate.**
- **Points to:** mostly the rear: rear window and boot (x ≈ 2700 – 3300), rear underbody.
- **Kind of problem:** the flow detaches and forms a wake.
- **Fix:** make the change more gradual (rear window angle, spoiler, diffuser).

**2) MW.4 – Car, cuts (y cut, comparing x cuts)**
- MW.4's cuts **keep their colors when moved**: the color range does not depend on the position, so
  cuts at different positions can be compared by color directly.
- **y cut (side view):** put it near the car's centre and follow the pressure from roof → rear window
  → boot. It shows the same as the white roof line in the graph, plus the air around the body. Check
  how the pressure behind the rear window recovers and whether a low-pressure region remains behind the car.
- **Comparing two x cuts:** click x ≈ 2700 and then x ≈ 3300 in the graph and compare the color above
  the roof on the two cuts. This also shows whether the change happens across the **whole width** of
  the car, not only on the centreline.
- If the difference is hard to see, switch the color mode to **equalized**, which emphasises small differences.
- (Not yet checked on screen; written from how the code works.)
- (same feature: MW.2.1 – Car x cut, where each cut gets its own color range so it must be compared by
  numbers. The y cut exists only in MW.4.)
