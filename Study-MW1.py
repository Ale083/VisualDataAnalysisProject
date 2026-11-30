#!/usr/bin/env python3
"""
MW.1 - Preliminary Analysis
  MW.1.1 기본 통계를 콘솔에 출력
  MW.1.2 바운딩 박스(선 12개) + 전체 데이터의 압력/밀도 최대·최소 위치에 구 4개

pressure / density 가 별도 .vtu 파일이므로 두 파일을 읽어 하나로 합친다.
데이터 폴더(VIS_2026_WS_Data)는 이 스크립트와 같은 폴더에 있다고 가정하고 재귀 검색한다.

사용법 (VS Code ▶ 버튼 = car, train 둘 다 순서대로 실행):
    python MW1.py                 # car → (창 닫으면) train
    python MW1.py --data car
    python MW1.py --data train
    python MW1.py --no-vis        # 통계만 출력
"""
import argparse
import glob
import os
import sys

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(SCRIPT_DIR, "VIS_2026_WS_Data")
DATASETS = {"car": "car_BMW", "train": "train_ICE"}  # 파일 이름 접두어

CELL_TYPES = {  # VTK 셀 타입 번호 (vtkCellType.h)
    "tetrahedra": vtk.VTK_TETRA,   # 10
    "prisms (wedges)": vtk.VTK_WEDGE,  # 13
    "pyramids": vtk.VTK_PYRAMID,   # 14
}

# MW.1.2 마커 색 (MW.2.3 슬라이스 마커의 빨강/파랑과 겹치지 않게 다른 색 사용)
GLOBAL_MARKERS = [
    ("pressure", "max", (1.0, 0.55, 0.0)),   # 주황
    ("pressure", "min", (0.0, 0.85, 0.85)),  # 청록
    ("density", "max", (0.9, 0.0, 0.9)),     # 자홍
    ("density", "min", (0.55, 0.9, 0.1)),    # 연두
]


# ----------------------------------------------------------------------
# 데이터 로드 (MW2-3.py 와 동일한 방식)
# ----------------------------------------------------------------------
def find_file(prefix, kind):
    pattern = os.path.join(DATA_ROOT, "**", f"{prefix}_{kind}.vtu")
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        sys.exit(f"파일을 못 찾았습니다: {pattern}")
    return hits[0]


def load_vtu(path):
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(path)
    reader.Update()
    data = reader.GetOutput()
    if data.GetPointData().GetNumberOfArrays() == 0 and data.GetCellData().GetNumberOfArrays() > 0:
        c2p = vtk.vtkCellDataToPointData()
        c2p.SetInputData(data)
        c2p.PassCellDataOff()
        c2p.Update()
        data = c2p.GetOutput()
    return data


def pick_array(data, keyword, path):
    pd = data.GetPointData()
    names = [pd.GetArrayName(i) for i in range(pd.GetNumberOfArrays())]
    for n in names:
        if n and keyword in n.lower():
            return n
    if len(names) == 1:
        return names[0]
    sys.exit(f"{os.path.basename(path)} 에서 '{keyword}' 배열을 못 찾았습니다. 배열 목록: {names}")


def load_merged(prefix):
    p_path = find_file(prefix, "pressure")
    d_path = find_file(prefix, "density")
    pdata = load_vtu(p_path)
    ddata = load_vtu(d_path)
    p_name = pick_array(pdata, "pressure", p_path)
    d_name = pick_array(ddata, "density", d_path)

    same_mesh = False
    if pdata.GetNumberOfPoints() == ddata.GetNumberOfPoints():
        same_mesh = np.allclose(vtk_to_numpy(pdata.GetPoints().GetData()),
                                vtk_to_numpy(ddata.GetPoints().GetData()))
    if same_mesh:
        src = ddata.GetPointData().GetArray(d_name)
    else:
        print("경고: 두 파일의 격자가 달라 density 를 보간합니다 (vtkProbeFilter).")
        probe = vtk.vtkProbeFilter()
        probe.SetInputData(pdata)
        probe.SetSourceData(ddata)
        probe.Update()
        src = probe.GetOutput().GetPointData().GetArray(d_name)

    arr = src.NewInstance()
    arr.DeepCopy(src)
    if d_name == p_name:
        d_name = "density"
    arr.SetName(d_name)
    pdata.GetPointData().AddArray(arr)
    return pdata, p_name, d_name


# ----------------------------------------------------------------------
# MW.1.1 기본 통계
# ----------------------------------------------------------------------
def count_cell_types(data):
    try:
        types = vtk_to_numpy(data.GetCellTypesArray())  # 빠른 방법
    except Exception:
        types = np.array([data.GetCellType(i) for i in range(data.GetNumberOfCells())])
    counts = {name: int(np.sum(types == t)) for name, t in CELL_TYPES.items()}
    uniq, cnt = np.unique(types, return_counts=True)
    others = {int(u): int(c) for u, c in zip(uniq, cnt) if u not in CELL_TYPES.values()}
    return counts, others


def extrema(points, values):
    i_min, i_max = int(np.argmin(values)), int(np.argmax(values))
    return {"min": (points[i_min], float(values[i_min])),
            "max": (points[i_max], float(values[i_max]))}


def compute_stats(data, p_name, d_name):
    pts = vtk_to_numpy(data.GetPoints().GetData())
    p = vtk_to_numpy(data.GetPointData().GetArray(p_name)).astype(float)
    d = vtk_to_numpy(data.GetPointData().GetArray(d_name)).astype(float)
    counts, others = count_cell_types(data)
    return {
        "n_points": data.GetNumberOfPoints(),
        "n_cells": data.GetNumberOfCells(),
        "cell_counts": counts,
        "other_cells": others,
        "bounds": data.GetBounds(),
        "pressure": extrema(pts, p),
        "density": extrema(pts, d),
        "p_mean": float(np.mean(p)), "p_median": float(np.median(p)),
        "d_mean": float(np.mean(d)), "d_median": float(np.median(d)),
    }


def fmt_pt(pt):
    return f"({pt[0]:.6g}, {pt[1]:.6g}, {pt[2]:.6g})"


def print_stats(name, s):
    print(f"\n==================== MW.1.1 Basic Statistics: {name} ====================")
    print(f"Number of vertices      : {s['n_points']}")
    print(f"Overall number of cells : {s['n_cells']}")
    for k, v in s["cell_counts"].items():
        print(f"  {k:<16}      : {v}")
    if s["other_cells"]:
        print(f"  (other cell types {{VTK type id: count}}: {s['other_cells']})")
    b = s["bounds"]
    print("Bounding box:")
    print(f"  x: min {b[0]:.6g}  max {b[1]:.6g}")
    print(f"  y: min {b[2]:.6g}  max {b[3]:.6g}")
    print(f"  z: min {b[4]:.6g}  max {b[5]:.6g}")
    for var in ("pressure", "density"):
        for kind in ("max", "min"):
            pt, val = s[var][kind]
            label = "highest" if kind == "max" else "lowest"
            print(f"{label:<7} {var:<8}: value {val:.6g} at {fmt_pt(pt)}")
    print(f"Mean pressure   : {s['p_mean']:.6g}")
    print(f"Median pressure : {s['p_median']:.6g}")
    print(f"Mean density    : {s['d_mean']:.6g}")
    print(f"Median density  : {s['d_median']:.6g}")


# ----------------------------------------------------------------------
# MW.1.2 개요 시각화
# ----------------------------------------------------------------------
def make_bbox_actor(bounds):
    """바운딩 박스 8개 꼭짓점과 12개 선분을 직접 구성."""
    x0, x1, y0, y1, z0, z1 = bounds
    corners = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
               (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0),   # 아래면
             (4, 5), (5, 6), (6, 7), (7, 4),   # 윗면
             (0, 4), (1, 5), (2, 6), (3, 7)]   # 세로 모서리
    points = vtk.vtkPoints()
    for c in corners:
        points.InsertNextPoint(c)
    lines = vtk.vtkCellArray()
    for a, b in edges:
        line = vtk.vtkLine()
        line.GetPointIds().SetId(0, a)
        line.GetPointIds().SetId(1, b)
        lines.InsertNextCell(line)
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetLines(lines)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(1, 1, 1)
    actor.GetProperty().SetLineWidth(2)
    return actor


def make_sphere_actor(center, radius, color):
    src = vtk.vtkSphereSource()
    src.SetCenter(*center)
    src.SetRadius(radius)
    src.SetThetaResolution(32)
    src.SetPhiResolution(32)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(src.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    return actor


def make_legend(entries):
    legend = vtk.vtkLegendBoxActor()
    legend.SetNumberOfEntries(len(entries))
    for i, (label, color) in enumerate(entries):
        circle = vtk.vtkRegularPolygonSource()  # 범례용 원점 중심 2D 원
        circle.SetNumberOfSides(32)
        circle.SetRadius(0.5)
        circle.Update()
        legend.SetEntry(i, circle.GetOutput(), label, color)
    legend.UseBackgroundOn()
    legend.SetBackgroundColor(0.15, 0.15, 0.15)
    legend.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    legend.GetPositionCoordinate().SetValue(0.02, 0.62)
    legend.GetPosition2Coordinate().SetCoordinateSystemToNormalizedViewport()
    legend.GetPosition2Coordinate().SetValue(0.30, 0.36)
    return legend


def build_overview(renderer, stats, marker_frac):
    """MW.1.2 요소를 renderer 에 추가 (MW.2 통합 시 이 함수만 호출)."""
    b = stats["bounds"]
    diag = np.sqrt((b[1] - b[0]) ** 2 + (b[3] - b[2]) ** 2 + (b[5] - b[4]) ** 2)
    radius = marker_frac * diag

    renderer.AddActor(make_bbox_actor(b))
    entries = []
    for var, kind, color in GLOBAL_MARKERS:
        pt, val = stats[var][kind]
        renderer.AddActor(make_sphere_actor(pt, radius, color))
        entries.append((f"global {kind} {var} ({val:.5g})", color))
    renderer.AddViewProp(make_legend(entries))
    return radius


def show(name, stats, marker_frac):
    ren = vtk.vtkRenderer()
    ren.SetBackground(0.1, 0.1, 0.12)
    radius = build_overview(ren, stats, marker_frac)
    print(f"[{name}] 구 반지름: {radius:.6g}")

    win = vtk.vtkRenderWindow()
    win.AddRenderer(ren)
    win.SetSize(1100, 800)
    win.SetWindowName(f"MW.1.2 - Overview ({name})")
    iren = vtk.vtkRenderWindowInteractor()
    iren.SetRenderWindow(win)
    iren.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
    ren.ResetCamera()
    win.Render()
    iren.Start()
    win.Finalize()  # 창 닫은 뒤 다음 데이터셋 창을 띄우기 위해 정리


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["car", "train", "both"], default="both")
    ap.add_argument("--marker", type=float, default=0.01,
                    help="구 반지름 = 바운딩 박스 대각선 × 이 값 (기본 0.01)")
    ap.add_argument("--no-vis", action="store_true", help="통계만 출력하고 창은 띄우지 않음")
    args = ap.parse_args()

    names = ["car", "train"] if args.data == "both" else [args.data]
    for name in names:
        print(f"\n[{name}] 데이터 로드 중...")
        data, p_name, d_name = load_merged(DATASETS[name])
        print(f"[{name}] 사용 배열: pressure='{p_name}', density='{d_name}'")
        stats = compute_stats(data, p_name, d_name)
        print_stats(name, stats)
        if not args.no_vis:
            show(name, stats, args.marker)


if __name__ == "__main__":
    main()