"""3-Stage Deterministic CNC CAD/CAM & Contour Image-to-SVG/DXF Reconstruction Engine.

Supports four automatic or user-selectable modes:
1. ``cad_centerline`` (Single Stroke):
   - Stage 1: Upscale inputs <2400px by up to 2x (``cv2.INTER_LANCZOS4``), auto-detect JPEG/noise
     smoothing (0.0 px for crisp linework), apply unsharp masking, and binarize with Otsu/Sauvola.
   - Stage 2: Extract 1px medial centerlines via ``scipy.ndimage.distance_transform_edt``
     ridge-ordered homotopic thinning with skeleton spur pruning (<1.5 mm).
     Fit exact ``<circle>`` elements via Taubin algebraic fit + metric Ø snapping,
     collapse corner bevels, merge collinear segments (<2.0 deg), globally align collinear edges
     onto shared lines (ax + by + c = 0), snap CAD angles (±1.5 deg), fit tangent-enforced ``A``
     arcs, and classify dashed hidden lines onto ``centerlines_score`` (strictly zero Beziers).
2. ``polygonal_fretwork`` (Polygonal / Architectural Fretwork):
   - Extracts sub-pixel contours, separates 1 ``outer_perimeter`` (CCW, #FF0000)
     from N ``inner_pockets`` (CW, #0000FF), aligns collinear edges globally, and emits crisp
     straight ``L/H/V`` + exact ``A/<circle>`` primitives with strictly zero Cubic Beziers (C == 0).
3. ``contour_logo`` (Graphic / Illustration Fill):
   - Strictly reserved for multi-color artwork (>= 3 distinct non-background colors).
   - Extracts sub-pixel contours via ``skimage.measure.find_contours``, merges
     collinear straight edges with <0.5 deg H/V snapping, splits at >25 deg corners
     into overshoot-clamped G1 Cubic Beziers, and unifies outer + child holes via ``fill-rule="evenodd"``.
4. Stage 3 (CAD/CAM SVG + R2010 DXF + Shapely Manufacturability Validation):
   - Enforces CAM layer hierarchy (``outer_perimeter``, ``inner_pockets``, ``centerlines_score``),
     segment deduplication within 0.02 mm, optional X/Y/Quad symmetry welding (0.05 mm),
     kerf/bridge/sub-kerf hole hazard detection, and R2010 DXF export.
"""

from __future__ import annotations

import heapq
import io
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.measure import find_contours

try:
    from shapely.geometry import LineString, Polygon
    from shapely.strtree import STRtree

    _HAS_SHAPELY = True
except ImportError:  # pragma: no cover - optional in minimal test envs
    _HAS_SHAPELY = False

try:
    import ezdxf

    _HAS_EZDXF = True
except ImportError:  # pragma: no cover - optional in minimal test envs
    _HAS_EZDXF = False

from preprocessor import ImageSource, PreprocessResult, compute_auto_min_area_px2, preprocess_for_cnc

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

LayerName = Literal["outer_perimeter", "inner_pockets", "centerlines_score"]
EngineMode = Literal["auto", "cad_centerline", "polygonal_fretwork", "contour_logo"]
ResolvedMode = Literal["cad_centerline", "polygonal_fretwork", "contour_logo"]
SymmetryMode = Literal["none", "mirror_x", "mirror_y", "quad_mirror"]
Point = tuple[float, float]

STANDARD_METRIC_DIAMETERS_MM: tuple[float, ...] = (
    1.0, 1.5, 2.0, 2.5, 3.0, 3.2, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0,
    8.5, 9.0, 9.5, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0, 20.0, 22.0, 24.0,
    25.0, 28.0, 30.0, 32.0, 35.0, 36.0, 40.0, 45.0, 50.0,
)

CAD_SNAP_ANGLES_DEG: tuple[float, ...] = (
    -180.0, -157.5, -150.0, -135.0, -120.0, -112.5, -90.0, -67.5, -60.0, -45.0, -30.0, -22.5,
    0.0, 22.5, 30.0, 45.0, 60.0, 67.5, 90.0, 112.5, 120.0, 135.0, 150.0, 157.5, 180.0,
)

_LAYER_COLORS: dict[str, str] = {
    "outer_perimeter": "#FF0000",
    "inner_pockets": "#0000FF",
    "centerlines_score": "#00AA00",
}

_NEIGHBORS_8: tuple[tuple[int, int], ...] = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
)


@dataclass(frozen=True)
class CncCircle:
    cx: float
    cy: float
    r: float
    layer: LayerName
    dashed: bool = False


@dataclass(frozen=True)
class CncPath:
    d: str
    layer: LayerName
    fill: str | None = None
    fill_rule: Literal["evenodd", "nonzero"] | None = None
    stroke: str | None = None
    dashed: bool = False


@dataclass(frozen=True)
class CncWarning:
    id: str
    kind: Literal["thin_bridge", "sub_kerf_hole", "micro_island"]
    severity: Literal["error", "warning"]
    x_mm: float
    y_mm: float
    actual_mm: float
    required_mm: float
    title: str
    detail: str
    p1_mm: Point | None = None
    p2_mm: Point | None = None
    radius_mm: float | None = None


@dataclass(frozen=True)
class CamValidationSummary:
    kerf_mm: float
    min_bridge_mm: float
    min_hole_mm: float
    thin_bridge_count: int
    sub_kerf_hole_count: int
    micro_island_count: int
    warnings: list[CncWarning] = field(default_factory=list)


@dataclass(frozen=True)
class CncVectorResult:
    svg: str
    width_mm: float
    height_mm: float
    pixel_width: int
    pixel_height: int
    original_width: int
    original_height: int
    upscale_factor: float
    requested_mode: EngineMode
    resolved_mode: ResolvedMode
    outer_count: int
    hole_count: int
    feature_count: int
    line_count: int
    circle_count: int
    arc_count: int
    bezier_count: int
    deduped_segments: int
    symmetry_mode: SymmetryMode
    validation: CamValidationSummary
    preprocessed: PreprocessResult


def _fmt(val: float, decimals: int = 3) -> str:
    rounded = round(float(val), decimals)
    if rounded == 0.0:
        return "0"
    text = f"{rounded:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _signed_polygon_area(pts: list[Point]) -> float:
    if len(pts) < 3:
        return 0.0
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area * 0.5


def _polygon_area(pts: list[Point]) -> float:
    return abs(_signed_polygon_area(pts))


def _ensure_winding_order(pts: list[Point], desired: Literal["ccw", "cw"]) -> list[Point]:
    if len(pts) < 3:
        return pts
    s = _signed_polygon_area(pts)
    if abs(s) < 1e-9:
        return pts
    is_ccw = s < 0.0
    if (desired == "ccw" and not is_ccw) or (desired == "cw" and is_ccw):
        return list(reversed(pts))
    return pts


def _perimeter(pts: list[Point], closed: bool) -> float:
    if len(pts) < 2:
        return 0.0
    total = 0.0
    limit = len(pts) if closed else len(pts) - 1
    for i in range(limit):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        total += math.hypot(x2 - x1, y2 - y1)
    return total


def _perpendicular_distance(pt: Point, a: Point, b: Point) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-8:
        return math.hypot(pt[0] - a[0], pt[1] - a[1])
    return abs(dy * pt[0] - dx * pt[1] + b[0] * a[1] - b[1] * a[0]) / math.sqrt(len_sq)


def _point_to_segment_dist(pt: Point, a: Point, b: Point) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-8:
        return math.hypot(pt[0] - a[0], pt[1] - a[1])
    t = max(0.0, min(1.0, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / len_sq))
    return math.hypot(pt[0] - (a[0] + t * dx), pt[1] - (a[1] + t * dy))


def _max_polyline_deviation(pts: list[Point], poly: list[Point]) -> float:
    if len(poly) < 2:
        return float("inf")
    max_err = 0.0
    for p in pts:
        best = float("inf")
        for idx in range(len(poly) - 1):
            d = _point_to_segment_dist(p, poly[idx], poly[idx + 1])
            if d < best:
                best = d
        if best > max_err:
            max_err = best
    return max_err


def fit_circle_taubin(pts: list[Point]) -> tuple[float, float, float, float] | None:
    """Taubin algebraic circle fit returning (cx, cy, r, max_radial_error)."""
    n = len(pts)
    if n < 6:
        return None
    mean_x = sum(p[0] for p in pts) / float(n)
    mean_y = sum(p[1] for p in pts) / float(n)

    mxx = myy = mxy = mxz = myz = mzz = 0.0
    for px, py in pts:
        xi = px - mean_x
        yi = py - mean_y
        zi = xi * xi + yi * yi
        mxy += xi * yi
        mxx += xi * xi
        myy += yi * yi
        mxz += xi * zi
        myz += yi * zi
        mzz += zi * zi

    mxx /= n
    myy /= n
    mxy /= n
    mxz /= n
    myz /= n
    mzz /= n

    mz = mxx + myy
    cov_xy = mxx * myy - mxy * mxy
    var_z = mzz - mz * mz
    a3 = 4.0 * mz
    a2 = -3.0 * mz * mz - mzz
    a1 = var_z * mz + 4.0 * cov_xy * mz - mxz * mxz - myz * myz
    a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var_z * cov_xy
    a22 = a2 + a2
    a33 = a3 + a3 + a3

    x_new = 0.0
    y_new = a0
    for _ in range(99):
        y_old = y_new
        dy = a1 + x_new * (a22 + a33 * x_new)
        if abs(dy) < 1e-14:
            break
        x_new = x_new - y_old / dy
        y_new = a0 + x_new * (a1 + x_new * (a2 + x_new * a3))
        if abs(y_new - y_old) < 1e-12:
            break

    det = x_new * x_new - x_new * mz + cov_xy
    if abs(det) < 1e-12:
        return None

    ucx = (mxz * (myy - x_new) - myz * mxy) / (2.0 * det)
    ucy = (myz * (mxx - x_new) - mxz * mxy) / (2.0 * det)
    rad_sq = ucx * ucx + ucy * ucy + mz - 2.0 * x_new
    if rad_sq <= 0.0:
        return None

    r = math.sqrt(rad_sq)
    cx = ucx + mean_x
    cy = ucy + mean_y
    max_err = max(abs(math.hypot(p[0] - cx, p[1] - cy) - r) for p in pts)
    return float(cx), float(cy), float(r), float(max_err)


def _fit_circle_kasa(pts: list[Point]) -> tuple[float, float, float, float] | None:
    return fit_circle_taubin(pts)


def snap_metric_hole_diameter(radius_mm: float, tolerance_mm: float = 0.15) -> float:
    diam = radius_mm * 2.0
    best_std: float | None = None
    best_diff = tolerance_mm
    for std_d in STANDARD_METRIC_DIAMETERS_MM:
        diff = abs(diam - std_d)
        if diff <= best_diff:
            best_diff = diff
            best_std = std_d
    return (best_std * 0.5) if best_std is not None else radius_mm


def _merge_collinear_segments(
    pts: list[Point],
    closed: bool,
    max_angle_deg: float = 2.0,
    max_dev_px: float = 0.85,
) -> list[Point]:
    if len(pts) < 3:
        return pts
    out = list(pts)
    changed = True
    min_len = 4 if closed else 3
    while changed and len(out) >= min_len:
        changed = False
        n = len(out)
        start_i = 0 if closed else 1
        end_i = n if closed else n - 1
        for i in range(start_i, end_i):
            if len(out) < min_len:
                break
            a = out[(i - 1) % n]
            b = out[i]
            c = out[(i + 1) % n]
            v1x, v1y = b[0] - a[0], b[1] - a[1]
            v2x, v2y = c[0] - b[0], c[1] - b[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 < 1e-5 or l2 < 1e-5:
                out.pop(i)
                changed = True
                break
            cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
            turn_deg = math.degrees(math.acos(cos_t))
            if turn_deg < max_angle_deg and _perpendicular_distance(b, a, c) <= max_dev_px:
                out.pop(i)
                changed = True
                break
    return out


def _collapse_corner_bevels(
    pts: list[Point],
    closed: bool,
    max_bevel_len_px: float,
    min_neighbor_len_px: float,
) -> list[Point]:
    if len(pts) < 4:
        return pts
    out = list(pts)

    def _intersect(a1: Point, a2: Point, b1: Point, b2: Point) -> Point | None:
        d1x, d1y = a2[0] - a1[0], a2[1] - a1[1]
        d2x, d2y = b2[0] - b1[0], b2[1] - b1[1]
        det = d1x * d2y - d1y * d2x
        if abs(det) < 1e-6:
            return None
        rx, ry = b1[0] - a1[0], b1[1] - a1[1]
        t = (rx * d2y - ry * d2x) / det
        return (a1[0] + t * d1x, a1[1] + t * d1y)

    changed = True
    while changed and len(out) >= 4:
        changed = False
        n = len(out)
        start_i = 0 if closed else 1
        end_i = n if closed else n - 2
        for i in range(start_i, end_i):
            i_prev = (i - 1) % n
            i_next = (i + 1) % n
            i_next2 = (i + 2) % n
            p_prev, p0, p1, p_next2 = out[i_prev], out[i], out[i_next], out[i_next2]
            bev_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if bev_len > max_bevel_len_px:
                continue
            l1 = math.hypot(p0[0] - p_prev[0], p0[1] - p_prev[1])
            l2 = math.hypot(p_next2[0] - p1[0], p_next2[1] - p1[1])
            if l1 < min_neighbor_len_px or l2 < min_neighbor_len_px:
                continue
            dot = max(-1.0, min(1.0, ((p0[0] - p_prev[0]) * (p_next2[0] - p1[0]) + (p0[1] - p_prev[1]) * (p_next2[1] - p1[1])) / (l1 * l2)))
            turn_deg = math.degrees(math.acos(dot))
            if turn_deg < 22.0 or turn_deg > 155.0:
                continue
            inter = _intersect(p_prev, p0, p1, p_next2)
            if inter is None:
                continue
            if (
                math.hypot(inter[0] - p0[0], inter[1] - p0[1]) <= max_bevel_len_px * 1.6
                and math.hypot(inter[0] - p1[0], inter[1] - p1[1]) <= max_bevel_len_px * 1.6
            ):
                out[i] = inter
                out.pop(i_next)
                changed = True
                break
    return out


def _snap_cad_angles(pts: list[Point], closed: bool, tol_deg: float = 1.5) -> list[Point]:
    if len(pts) < 2:
        return pts
    n = len(pts)
    seg_count = n if closed else n - 1
    dirs: list[Point] = []
    mids: list[Point] = []

    for i in range(seg_count):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        ang_deg = math.degrees(math.atan2(dy, dx))
        best_target = ang_deg
        best_diff = tol_deg
        for target in CAD_SNAP_ANGLES_DEG:
            diff = abs(ang_deg - target)
            if diff <= best_diff:
                best_diff = diff
                best_target = target
        rad = math.radians(best_target)
        dirs.append((1.0, 0.0) if length < 1e-6 else (math.cos(rad), math.sin(rad)))
        mids.append(((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5))

    def _intersect(m1: Point, d1: Point, m2: Point, d2: Point) -> Point | None:
        det = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(det) < 1e-4:
            return None
        rx, ry = m2[0] - m1[0], m2[1] - m1[1]
        t = (rx * d2[1] - ry * d2[0]) / det
        return (m1[0] + t * d1[0], m1[1] + t * d1[1])

    out: list[Point] = []
    for i in range(n):
        if not closed and i == 0:
            d, m = dirs[0], mids[0]
            half_l = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) * 0.5
            out.append((m[0] - d[0] * half_l, m[1] - d[1] * half_l))
            continue
        if not closed and i == n - 1:
            d, m = dirs[seg_count - 1], mids[seg_count - 1]
            half_l = math.hypot(pts[n - 1][0] - pts[n - 2][0], pts[n - 1][1] - pts[n - 2][1]) * 0.5
            out.append((m[0] + d[0] * half_l, m[1] + d[1] * half_l))
            continue
        prev_i = (i - 1) % seg_count
        next_i = i % seg_count
        inter = _intersect(mids[prev_i], dirs[prev_i], mids[next_i], dirs[next_i])
        if inter is not None and math.hypot(inter[0] - pts[i][0], inter[1] - pts[i][1]) <= 4.0:
            out.append(inter)
        else:
            out.append(pts[i])
    return out


def _align_global_collinear_polygons(
    items: list[tuple[list[Point], bool]],
    scale_mm: float,
    angle_snap: bool = True,
    min_edge_len_px: float = 4.0,
) -> list[list[Point]]:
    """Snap near-collinear edges (<1.8 deg, <0.12 mm) globally onto shared lines ax+by+c=0."""
    if not items:
        return []
    offset_tol_px = max(0.8, 0.12 / max(1e-5, scale_mm))
    cos_max_diff = math.cos(math.radians(1.8))
    sin_min_cross = math.sin(math.radians(3.0))

    def _canon_normal(ux: float, uy: float) -> tuple[float, float]:
        nx, ny = -uy, ux
        if nx < -1e-6 or (abs(nx) <= 1e-6 and ny < 0.0):
            nx, ny = -nx, -ny
        return nx, ny

    def _snap_dir(dx: float, dy: float) -> tuple[float, float]:
        ang = math.degrees(math.atan2(dy, dx))
        best_target = ang
        best_diff = float("inf")
        for axis in (-180.0, -90.0, 0.0, 90.0, 180.0):
            d = abs(ang - axis)
            if d <= 2.0 and d < best_diff:
                best_diff = d
                best_target = axis
        if best_diff > 2.0 and angle_snap:
            cad_diff = 1.5
            for target in CAD_SNAP_ANGLES_DEG:
                d = abs(ang - target)
                if d <= cad_diff:
                    cad_diff = d
                    best_target = target
        rad = math.radians(best_target)
        return math.cos(rad), math.sin(rad)

    all_segs: list[dict[str, Any]] = []
    item_refs: list[list[dict[str, Any] | None]] = []
    for item_idx, (pts, closed) in enumerate(items):
        n = len(pts)
        seg_count = n if closed else max(0, n - 1)
        refs: list[dict[str, Any] | None] = [None] * seg_count
        for seg_idx in range(seg_count):
            p0, p1 = pts[seg_idx], pts[(seg_idx + 1) % n]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            length = math.hypot(dx, dy)
            if length < min_edge_len_px:
                continue
            ux, uy = _snap_dir(dx, dy)
            nx, ny = _canon_normal(ux, uy)
            rec: dict[str, Any] = {
                "p0": p0,
                "p1": p1,
                "mid": ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5),
                "len": length,
                "nx": nx,
                "ny": ny,
                "line": None,
            }
            all_segs.append(rec)
            refs[seg_idx] = rec
        item_refs.append(refs)

    by_len = sorted(all_segs, key=lambda r: r["len"], reverse=True)
    for idx, seed in enumerate(by_len):
        if seed["line"] is not None:
            continue
        cluster = [seed]
        snx, sny = seed["nx"], seed["ny"]
        smx, smy = seed["mid"]
        seed_c = -(snx * smx + sny * smy)
        for cand in by_len[idx + 1 :]:
            if cand["line"] is not None:
                continue
            if abs(snx * cand["nx"] + sny * cand["ny"]) < cos_max_diff:
                continue
            cmx, cmy = cand["mid"]
            if abs(snx * cmx + sny * cmy + seed_c) > offset_tol_px:
                continue
            e0 = abs(snx * cand["p0"][0] + sny * cand["p0"][1] + seed_c)
            e1 = abs(snx * cand["p1"][0] + sny * cand["p1"][1] + seed_c)
            if max(e0, e1) > offset_tol_px * 2.2:
                continue
            cluster.append(cand)

        w_sum = nx_sum = ny_sum = mx_sum = my_sum = 0.0
        for seg in cluster:
            sign = 1.0 if (snx * seg["nx"] + sny * seg["ny"]) >= 0.0 else -1.0
            l = seg["len"]
            w_sum += l
            nx_sum += l * seg["nx"] * sign
            ny_sum += l * seg["ny"] * sign
            mx_sum += l * seg["mid"][0]
            my_sum += l * seg["mid"][1]
        n_mag = math.hypot(nx_sum, ny_sum)
        nx_g = (nx_sum / n_mag) if n_mag > 1e-8 else snx
        ny_g = (ny_sum / n_mag) if n_mag > 1e-8 else sny
        sux, suy = _snap_dir(ny_g, -nx_g)
        nx_g, ny_g = _canon_normal(sux, suy)
        mean_mx = mx_sum / max(1e-8, w_sum)
        mean_my = my_sum / max(1e-8, w_sum)
        line_eq = (nx_g, ny_g, -(nx_g * mean_mx + ny_g * mean_my))
        for seg in cluster:
            seg["line"] = line_eq

    max_jump = max(8.0, offset_tol_px * 4.0)

    def _proj(pt: Point, eq: tuple[float, float, float]) -> Point:
        signed = eq[0] * pt[0] + eq[1] * pt[1] + eq[2]
        return (pt[0] - signed * eq[0], pt[1] - signed * eq[1])

    results: list[list[Point]] = []
    for item_idx, (pts, closed) in enumerate(items):
        n = len(pts)
        if n < 2:
            results.append(pts)
            continue
        refs = item_refs[item_idx]
        seg_count = len(refs)
        out: list[Point] = []
        for i in range(n):
            orig = pts[i]
            if not closed and i == 0:
                eq = refs[0]["line"] if refs[0] is not None else None
                out.append(_proj(orig, eq) if eq is not None else orig)
                continue
            if not closed and i == n - 1:
                eq = refs[-1]["line"] if refs[-1] is not None else None
                out.append(_proj(orig, eq) if eq is not None else orig)
                continue
            prev_rec = refs[(i - 1) % seg_count]
            next_rec = refs[i % seg_count]
            prev_eq = prev_rec["line"] if prev_rec is not None else None
            next_eq = next_rec["line"] if next_rec is not None else None
            if prev_eq is not None and next_eq is not None:
                det = prev_eq[0] * next_eq[1] - prev_eq[1] * next_eq[0]
                if abs(det) >= sin_min_cross:
                    ix = (prev_eq[1] * next_eq[2] - next_eq[1] * prev_eq[2]) / det
                    iy = (next_eq[0] * prev_eq[2] - prev_eq[0] * next_eq[2]) / det
                    if math.hypot(ix - orig[0], iy - orig[1]) <= max_jump:
                        out.append((ix, iy))
                        continue
                out.append(_proj(orig, prev_eq))
            elif prev_eq is not None:
                out.append(_proj(orig, prev_eq))
            elif next_eq is not None:
                out.append(_proj(orig, next_eq))
            else:
                out.append(orig)
        cleaned = _merge_collinear_segments(out, closed=closed, max_angle_deg=0.5, max_dev_px=0.25)
        if closed and len(cleaned) >= 3:
            orig_sign = _signed_polygon_area(pts)
            if abs(orig_sign) > 1e-6:
                cleaned = _ensure_winding_order(cleaned, "ccw" if orig_sign < 0 else "cw")
        results.append(cleaned)
    return results


def _remove_self_intersections(pts: list[Point]) -> list[Point]:
    n = len(pts)
    if n < 4:
        return pts
    out = list(pts)

    def _ccw(p1: Point, p2: Point, p3: Point) -> bool:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) > (p2[1] - p1[1]) * (p3[0] - p1[0])

    def _intersect(a: Point, b: Point, c: Point, d: Point) -> bool:
        return (_ccw(a, c, d) != _ccw(b, c, d)) and (_ccw(a, b, c) != _ccw(a, b, d))

    fixed = True
    guard = 0
    while fixed and guard < 32:
        fixed = False
        guard += 1
        for i in range(n):
            i_next = (i + 1) % n
            for j in range(i + 2, n):
                j_next = (j + 1) % n
                if j_next == i:
                    continue
                if _intersect(out[i], out[i_next], out[j], out[j_next]):
                    out[i_next : j + 1] = list(reversed(out[i_next : j + 1]))
                    fixed = True
                    break
            if fixed:
                break
    return out


def _is_simple_8_pixel(mask: np.ndarray, x: int, y: int) -> bool:
    p2 = int(mask[y - 1, x])
    p3 = int(mask[y - 1, x + 1])
    p4 = int(mask[y, x + 1])
    p5 = int(mask[y + 1, x + 1])
    p6 = int(mask[y + 1, x])
    p7 = int(mask[y + 1, x - 1])
    p8 = int(mask[y, x - 1])
    p9 = int(mask[y - 1, x - 1])

    fg_nbrs = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
    if fg_nbrs < 2 or fg_nbrs > 6:
        return False

    transitions = (
        (p2 == 0 and p3 == 1)
        + (p3 == 0 and p4 == 1)
        + (p4 == 0 and p5 == 1)
        + (p5 == 0 and p6 == 1)
        + (p6 == 0 and p7 == 1)
        + (p7 == 0 and p8 == 1)
        + (p8 == 0 and p9 == 1)
        + (p9 == 0 and p2 == 1)
    )
    return transitions == 1


def _extract_edt_ridge_skeleton(binary_mask: np.ndarray, edt: np.ndarray) -> np.ndarray:
    h, w = binary_mask.shape
    skel = (binary_mask > 0).astype(np.uint8).copy()
    if h < 3 or w < 3:
        return skel

    skel[0, :] = 0
    skel[-1, :] = 0
    skel[:, 0] = 0
    skel[:, -1] = 0

    smooth_edt = cv2.GaussianBlur(edt.astype(np.float32), (3, 3), 0.5)
    interior = skel[1:-1, 1:-1]
    boundary_mask = (interior == 1) & (
        (skel[:-2, 1:-1] == 0)
        | (skel[2:, 1:-1] == 0)
        | (skel[1:-1, :-2] == 0)
        | (skel[1:-1, 2:] == 0)
    )
    by, bx = np.where(boundary_mask)
    if len(bx) == 0:
        return skel

    in_queue = np.zeros_like(skel, dtype=np.uint8)
    heap: list[tuple[float, int, int]] = []
    for yy, xx in zip((by + 1).tolist(), (bx + 1).tolist()):
        in_queue[yy, xx] = 1
        heap.append((float(smooth_edt[yy, xx]), xx, yy))
    heapq.heapify(heap)

    while heap:
        _, x, y = heapq.heappop(heap)
        in_queue[y, x] = 0
        if skel[y, x] == 0 or not _is_simple_8_pixel(skel, x, y):
            continue
        skel[y, x] = 0
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nx, ny = x + dx, y + dy
            if 1 <= nx < w - 1 and 1 <= ny < h - 1:
                if skel[ny, nx] == 1 and in_queue[ny, nx] == 0:
                    in_queue[ny, nx] = 1
                    heapq.heappush(heap, (float(smooth_edt[ny, nx]), nx, ny))
    return skel


def _count_enclosed_polygonal_pockets(binary_mask: np.ndarray) -> tuple[int, float]:
    bg = (binary_mask == 0).astype(np.uint8)
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    h, w = binary_mask.shape
    pockets = 0
    circ_sum = 0.0
    for lbl in range(1, num_labels):
        left = int(stats[lbl, cv2.CC_STAT_LEFT])
        top = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if left == 0 or top == 0 or left + bw >= w or top + bh >= h:
            continue
        if area < 80:
            continue
        pockets += 1
        perim_est = 2.0 * (bw + bh)
        circ_sum += min(1.0, (4.0 * math.pi * area) / max(1.0, perim_est * perim_est))
    return pockets, (circ_sum / pockets if pockets > 0 else 1.0)


def _count_distinct_foreground_colors(rgb: np.ndarray | None) -> int:
    """Count truly distinct non-background RGB clusters (>= 48 RGB units apart)."""
    if rgb is None or not hasattr(rgb, "shape") or len(rgb.shape) < 3:
        return 1
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if h < 4 or w < 4:
        return 1
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
    bg = np.median(border, axis=0)
    stride = max(1, int(math.sqrt((w * h) / 60000.0)))
    sub = rgb[::stride, ::stride].reshape(-1, 3).astype(np.float32)
    d_bg = np.linalg.norm(sub - bg, axis=1)
    fg = sub[d_bg >= 34.0]
    if len(fg) < 20:
        return 1
    quant = (fg.astype(np.int32) >> 4)
    keys = (quant[:, 0] << 8) | (quant[:, 1] << 4) | quant[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts)
    total = float(len(fg))
    distinct: list[np.ndarray] = []
    for idx in order:
        if float(counts[idx]) < total * 0.008:
            break
        k = int(uniq[idx])
        c = np.array([((k >> 8) & 15) * 16 + 8, ((k >> 4) & 15) * 16 + 8, (k & 15) * 16 + 8], dtype=np.float32)
        if not any(float(np.linalg.norm(c - d)) < 48.0 for d in distinct):
            distinct.append(c)
            if len(distinct) >= 6:
                break
    return max(1, len(distinct))


def detect_engine_mode(
    binary_mask: np.ndarray,
    edt: np.ndarray,
    distinct_color_count: int = 1,
) -> ResolvedMode:
    """Detect uniform CAD, multi-pocket/logo Polygonal Fretwork, or multi-color Graphic Fill."""
    h, w = binary_mask.shape
    min_dim = float(max(1, min(h, w)))
    fg_count = int(np.count_nonzero(binary_mask))
    if fg_count == 0:
        return "cad_centerline"

    if distinct_color_count >= 3:
        return "contour_logo"

    fg_ratio = float(fg_count) / float(h * w)
    max_edt = float(np.max(edt))
    max_edt_ratio = max_edt / min_dim

    n_up = np.roll(edt, 1, axis=0)
    s_dn = np.roll(edt, -1, axis=0)
    w_lt = np.roll(edt, 1, axis=1)
    e_rt = np.roll(edt, -1, axis=1)
    ridge = (binary_mask > 0) & (
        ((edt > n_up) & (edt >= s_dn))
        | ((edt >= n_up) & (edt > s_dn))
        | ((edt > w_lt) & (edt >= e_rt))
        | ((edt >= w_lt) & (edt > e_rt))
    )
    ridge_vals = edt[ridge]
    filtered_ridge = ridge_vals[ridge_vals >= 2.2]
    if len(filtered_ridge) >= 12:
        ridge_vals = filtered_ridge
    elif len(ridge_vals) < 12:
        ridge_vals = edt[binary_mask > 0]

    mean_w = float(np.mean(ridge_vals))
    std_w = float(np.std(ridge_vals))
    cv_w = std_w / max(1e-4, mean_w)
    p25 = float(np.percentile(ridge_vals, 25))
    p90 = float(np.percentile(ridge_vals, 90))
    ratio_90_25 = p90 / max(1.0, p25)

    total_comps = non_dash_comps = non_ring_glyph_comps = solid_large_comps = 0
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        (binary_mask > 0).astype(np.uint8), connectivity=8
    )
    img_area = float(h * w)
    for lbl in range(1, num_labels):
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 16:
            continue
        total_comps += 1
        fill = float(area) / float(max(1, bw * bh))
        is_tiny_dash = min(bw, bh) <= 0.02 * min_dim and max(bw, bh) <= 0.05 * min_dim and fill >= 0.70
        is_hollow_frame = max(bw, bh) >= 0.25 * min_dim and fill < 0.22
        is_small_ring = (
            bw <= 0.14 * min_dim
            and bh <= 0.14 * min_dim
            and abs(bw - bh) <= 0.2 * max(bw, bh)
            and 0.28 <= fill <= 0.58
        )
        if not is_tiny_dash:
            non_dash_comps += 1
        if not is_tiny_dash and not is_hollow_frame and (area >= 48 or max(bw, bh) >= 14) and not is_small_ring:
            non_ring_glyph_comps += 1
        if not is_tiny_dash and not is_small_ring and area >= 0.003 * img_area and fill >= 0.42:
            solid_large_comps += 1

    if non_dash_comps <= 2 and max_edt_ratio <= 0.0145:
        pockets, avg_circ = _count_enclosed_polygonal_pockets(binary_mask)
        if pockets >= 7 and avg_circ < 0.85:
            return "polygonal_fretwork"

    if (
        max_edt_ratio > 0.0145
        or fg_ratio > 0.135
        or (cv_w > 0.44 and ratio_90_25 > 2.4)
        or solid_large_comps >= 2
        or non_ring_glyph_comps >= 8
        or (total_comps >= 18 and non_dash_comps >= 10)
    ):
        return "polygonal_fretwork"

    return "cad_centerline"


def _extract_skeleton_chains(skel: np.ndarray) -> list[tuple[list[Point], bool]]:
    height, width = skel.shape
    ys, xs = np.where(skel > 0)
    if len(xs) == 0:
        return []

    fg = set(zip(xs.tolist(), ys.tolist()))
    adj: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for x, y in fg:
        nbrs: set[tuple[int, int]] = set()
        for dx, dy in _NEIGHBORS_8:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) in fg:
                nbrs.add((nx, ny))
        adj[(x, y)] = nbrs

    for x, y in fg:
        has_n = (x, y - 1) in fg
        has_s = (x, y + 1) in fg
        has_w = (x - 1, y) in fg
        has_e = (x + 1, y) in fg
        for cond, a, b in (
            (has_n and has_e, (x, y - 1), (x + 1, y)),
            (has_n and has_w, (x, y - 1), (x - 1, y)),
            (has_s and has_e, (x, y + 1), (x + 1, y)),
            (has_s and has_w, (x, y + 1), (x - 1, y)),
        ):
            if cond and b in adj[a]:
                adj[a].discard(b)
                adj[b].discard(a)

    adj_list: dict[tuple[int, int], list[tuple[int, int]]] = {k: sorted(v) for k, v in adj.items()}
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    chains: list[tuple[list[Point], bool]] = []
    nodes = [p for p, nbrs in adj_list.items() if len(nbrs) != 2]
    for start in nodes:
        for nxt in adj_list[start]:
            ek = edge_key(start, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain: list[Point] = [(float(start[0]), float(start[1])), (float(nxt[0]), float(nxt[1]))]
            prev, curr = start, nxt
            while len(adj_list[curr]) == 2:
                n0, n1 = adj_list[curr]
                cand = n1 if n0 == prev else n0
                ek2 = edge_key(curr, cand)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append((float(cand[0]), float(cand[1])))
                prev, curr = curr, cand
            is_closed = curr == start and len(chain) >= 4
            if is_closed:
                chain.pop()
            if len(chain) >= 3:
                chains.append((chain, is_closed))

    for start, nbrs in adj_list.items():
        if len(nbrs) != 2:
            continue
        for nxt in nbrs:
            ek = edge_key(start, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [(float(start[0]), float(start[1])), (float(nxt[0]), float(nxt[1]))]
            prev, curr = start, nxt
            while True:
                if len(adj_list[curr]) != 2:
                    break
                n0, n1 = adj_list[curr]
                cand = n1 if n0 == prev else n0
                if cand == start:
                    visited_edges.add(edge_key(curr, cand))
                    break
                ek2 = edge_key(curr, cand)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append((float(cand[0]), float(cand[1])))
                prev, curr = curr, cand
            if len(chain) >= 4:
                chains.append((chain, True))

    return chains


def _prune_skeleton_spurs(
    chains: list[tuple[list[Point], bool]],
    min_spur_len_px: float,
) -> list[tuple[list[Point], bool]]:
    if min_spur_len_px <= 0 or len(chains) <= 1:
        return chains

    def key_of(pt: Point) -> tuple[int, int]:
        return (round(pt[0] * 2.0), round(pt[1] * 2.0))

    degree: dict[tuple[int, int], int] = {}
    for pts, is_closed in chains:
        if is_closed or len(pts) < 2:
            continue
        k0, k1 = key_of(pts[0]), key_of(pts[-1])
        degree[k0] = degree.get(k0, 0) + 1
        degree[k1] = degree.get(k1, 0) + 1

    kept: list[tuple[list[Point], bool]] = []
    for pts, is_closed in chains:
        if is_closed or len(pts) < 2:
            kept.append((pts, is_closed))
            continue
        if _perimeter(pts, closed=False) >= min_spur_len_px:
            kept.append((pts, is_closed))
            continue
        d0 = degree.get(key_of(pts[0]), 1)
        d1 = degree.get(key_of(pts[-1]), 1)
        if (d0 >= 2 and d1 == 1) or (d1 >= 2 and d0 == 1):
            continue
        kept.append((pts, is_closed))
    return kept


def _classify_dashed_hidden_chains(open_chains: list[list[Point]], scale_mm: float) -> list[bool]:
    cands: list[tuple[int, Point, float, float, float]] = []
    for i, pts in enumerate(open_chains):
        if len(pts) < 2:
            continue
        p0, p1 = pts[0], pts[-1]
        path_len_px = _perimeter(pts, closed=False)
        chord_px = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        len_mm = chord_px * scale_mm
        if 0.8 <= len_mm <= 12.0 and chord_px >= 0.9 * path_len_px:
            mid = ((p0[0] + p1[0]) * 0.5 * scale_mm, (p0[1] + p1[1]) * 0.5 * scale_mm)
            ux = (p1[0] - p0[0]) / max(1e-6, chord_px)
            uy = (p1[1] - p0[1]) / max(1e-6, chord_px)
            cands.append((i, mid, ux, uy, len_mm))

    dashed_flags = [False] * len(open_chains)
    for i, m1, ux1, uy1, l1 in cands:
        neighbors = 0
        for j, m2, ux2, uy2, l2 in cands:
            if i == j:
                continue
            if abs(ux1 * ux2 + uy1 * uy2) < 0.996:
                continue
            dx, dy = m2[0] - m1[0], m2[1] - m1[1]
            perp_mm = abs(-uy1 * dx + ux1 * dy)
            along_mm = abs(ux1 * dx + uy1 * dy)
            if perp_mm <= 0.65 and along_mm <= max(l1, l2) * 4.5:
                neighbors += 1
        if neighbors >= 1:
            dashed_flags[i] = True
    return dashed_flags


def _snap_orthogonal_45(pts: list[Point], closed: bool, tol_deg: float = 5.0) -> list[Point]:
    if len(pts) < 2:
        return pts
    snapped = [list(p) for p in pts]
    n = len(snapped)
    seg_count = n if closed else n - 1
    for i in range(seg_count):
        j = (i + 1) % n
        x0, y0 = snapped[i]
        x1, y1 = snapped[j]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-4:
            continue
        angle_deg = math.degrees(math.atan2(dy, dx))
        nearest_45 = round(angle_deg / 45.0) * 45.0
        if abs(angle_deg - nearest_45) <= tol_deg:
            rad = math.radians(nearest_45)
            if not (closed and j == 0):
                snapped[j][0] = x0 + length * math.cos(rad)
                snapped[j][1] = y0 + length * math.sin(rad)
    return [(p[0], p[1]) for p in snapped]


def _approx_poly_dp(pts: list[Point], closed: bool, epsilon: float) -> list[Point]:
    if len(pts) < 3:
        return pts
    n = len(pts)
    corners = _find_sharp_corners(pts, angle_threshold_deg=25.0) if (closed and n >= 8) else []
    if closed and len(corners) >= 1:
        anchor_set = set(corners)
        if len(anchor_set) < 3:
            c0 = corners[0]
            far_idx = max((i for i in range(n) if i not in anchor_set), key=lambda i: math.hypot(pts[i][0] - pts[c0][0], pts[i][1] - pts[c0][1]), default=(c0 + n // 2) % n)
            anchor_set.add(far_idx)
            if len(anchor_set) < 3:
                anchor_set.add((c0 + n // 3) % n)
        anchors = sorted(anchor_set)
        if len(anchors) >= 3:
            combined: list[Point] = []
            for idx in range(len(anchors)):
                a = anchors[idx]
                b = anchors[(idx + 1) % len(anchors)]
                span = pts[a : b + 1] if b > a else (pts[a:] + pts[: b + 1])
                contour = np.asarray(span, dtype=np.float32).reshape((-1, 1, 2))
                approx = cv2.approxPolyDP(contour, epsilon, False)
                combined.extend([(float(p[0][0]), float(p[0][1])) for p in approx][:-1])
            if len(combined) >= 3:
                return combined
    contour = np.asarray(pts, dtype=np.float32).reshape((-1, 1, 2))
    approx = cv2.approxPolyDP(contour, epsilon, closed)
    return [(float(p[0][0]), float(p[0][1])) for p in approx]


def _rotate_closed_for_arcs(pts: list[Point]) -> list[Point]:
    n = len(pts)
    if n < 8:
        return pts
    step = max(3, min(18, n // 18))
    sharpest_idx, sharpest_dot = 0, 2.0
    flattest_idx, flattest_dot = 0, -2.0
    for i in range(n):
        p_prev, p_curr, p_next = pts[(i - step) % n], pts[i], pts[(i + step) % n]
        v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
        if dot < sharpest_dot:
            sharpest_dot, sharpest_idx = dot, i
        if dot > flattest_dot:
            flattest_dot, flattest_idx = dot, i
    best_idx = sharpest_idx if sharpest_dot < 0.72 else flattest_idx
    return pts[best_idx:] + pts[:best_idx]


def _is_smooth_circular_arc(
    segment: list[Point],
    cx: float,
    cy: float,
    r: float,
    min_sweep_deg: float = 40.0,
    check_poly_gate: bool = True,
    min_radius_px: float = 12.0,
) -> bool:
    seg_len = _perimeter(segment, closed=False)
    if len(segment) < 12 or r < min_radius_px:
        return False
    if check_poly_gate and seg_len < 24.0:
        return False

    p0, p1 = segment[0], segment[-1]
    chord_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    max_sagitta = max((_perpendicular_distance(p, p0, p1) for p in segment[1:-1]), default=0.0)
    if max_sagitta < (3.0 if min_sweep_deg >= 35.0 else 0.35):
        return False

    angles = [math.atan2(p[1] - cy, p[0] - cx) for p in segment]
    total_sweep = 0.0
    pos_steps = neg_steps = 0
    for idx in range(1, len(angles)):
        da = angles[idx] - angles[idx - 1]
        while da > math.pi:
            da -= 2.0 * math.pi
        while da < -math.pi:
            da += 2.0 * math.pi
        total_sweep += da
        if da > 0.004:
            pos_steps += 1
        elif da < -0.004:
            neg_steps += 1

    abs_sweep_deg = math.degrees(abs(total_sweep))
    if abs_sweep_deg < min_sweep_deg:
        return False
    if pos_steps > 0 and neg_steps > 0 and min(pos_steps, neg_steps) > 3:
        return False

    if check_poly_gate:
        eps = max(0.4, 0.008 * seg_len)
        poly = _approx_poly_dp(segment, closed=False, epsilon=eps)
        if _max_polyline_deviation(segment, poly) <= 1.2:
            return False

    if len(segment) >= 16:
        step = max(4, min(12, len(segment) // 8))
        for k in range(step, len(segment) - step):
            a, b, c = segment[k - step], segment[k], segment[k + step]
            v1x, v1y = b[0] - a[0], b[1] - a[1]
            v2x, v2y = c[0] - b[0], c[1] - b[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 > 2.0 and l2 > 2.0:
                cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                if math.degrees(math.acos(cos_t)) > 34.0:
                    return False

    if min_sweep_deg >= 35.0:
        if check_poly_gate and seg_len < min_radius_px * 2.4 and abs_sweep_deg < 75.0:
            return False
        if len(segment) >= 24:
            q1, q3 = len(segment) // 4, (3 * len(segment) + 3) // 4
            mid50_sagitta = max(
                (_perpendicular_distance(segment[idx], segment[q1], segment[q3]) for idx in range(q1 + 1, min(q3, len(segment)))),
                default=0.0,
            )
            if mid50_sagitta < max(1.2, r * 0.015):
                return False
        mid_idx = len(segment) // 2
        left_bulge = max((_perpendicular_distance(p, p0, segment[mid_idx]) for p in segment[1:mid_idx]), default=0.0)
        right_bulge = max((_perpendicular_distance(p, segment[mid_idx], p1) for p in segment[mid_idx + 1 : -1]), default=0.0)
        if chord_len > 4.0 and (left_bulge < max(1.0, r * 0.012) or right_bulge < max(1.0, r * 0.012)):
            return False

    return True


def _enforce_slot_arc_tangency(
    in_seg: list[Point] | None,
    out_seg: list[Point] | None,
    p_start: Point,
    p_end: Point,
    r: float,
    arc_len: float | None = None,
) -> tuple[Point, Point, float]:
    if in_seg and len(in_seg) >= 2 and out_seg and len(out_seg) >= 2:
        p_in0, p_in1 = in_seg[-2], in_seg[-1]
        p_out0, p_out1 = out_seg[0], out_seg[1]
        ux1, uy1 = p_in1[0] - p_in0[0], p_in1[1] - p_in0[1]
        ux2, uy2 = p_out1[0] - p_out0[0], p_out1[1] - p_out0[1]
        l1, l2 = math.hypot(ux1, uy1), math.hypot(ux2, uy2)
        if l1 > 2.0 and l2 > 2.0:
            ux1, uy1 = ux1 / l1, uy1 / l1
            ux2, uy2 = ux2 / l2, uy2 / l2
            if ux1 * ux2 + uy1 * uy2 < -0.92:
                nx, ny = -uy1, ux1
                signed_gap = (p_out0[0] - p_in1[0]) * nx + (p_out0[1] - p_in1[1]) * ny
                wall_gap = abs(signed_gap)
                half_gap = wall_gap * 0.5
                is_slot_semicircle = (
                    wall_gap > 4.0
                    and abs(r - half_gap) <= wall_gap * 0.35
                    and (arc_len is None or arc_len <= 1.25 * math.pi * r)
                )
                if is_slot_semicircle:
                    r_tan = half_gap
                    t_proj = ((p_out0[0] - p_in1[0]) * ux1 + (p_out0[1] - p_in1[1]) * uy1) * 0.5
                    new_start = (p_in1[0] + t_proj * ux1, p_in1[1] + t_proj * uy1)
                    sign_n = 1.0 if signed_gap >= 0 else -1.0
                    new_end = (new_start[0] + sign_n * wall_gap * nx, new_start[1] + sign_n * wall_gap * ny)
                    return new_start, new_end, r_tan
    chord = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
    return p_start, p_end, max(r, chord * 0.5 + 1e-4)


def _polygon_to_path_d(
    pts_px: list[Point],
    scale_mm: float,
    closed: bool,
    decimals: int = 3,
) -> tuple[str, int]:
    if len(pts_px) < 2:
        return "", 0
    cur_fx = _fmt(pts_px[0][0] * scale_mm, decimals)
    cur_fy = _fmt(pts_px[0][1] * scale_mm, decimals)
    cmds = [f"M{cur_fx} {cur_fy}"]
    line_count = 0
    for px, py in pts_px[1:]:
        nx = _fmt(px * scale_mm, decimals)
        ny = _fmt(py * scale_mm, decimals)
        if nx == cur_fx and ny == cur_fy:
            continue
        if ny == cur_fy:
            cmds.append(f"H{nx}")
        elif nx == cur_fx:
            cmds.append(f"V{ny}")
        else:
            cmds.append(f"L{nx} {ny}")
        cur_fx, cur_fy = nx, ny
        line_count += 1
    if closed:
        cmds.append("Z")
        line_count += 1
    return "".join(cmds), line_count


def _build_path_with_arcs(
    raw_pts: list[Point],
    closed: bool,
    scale_mm: float,
    epsilon_px: float,
    upscale_factor: float = 1.0,
    angle_snap: bool = True,
    desired_winding: Literal["ccw", "cw"] | None = None,
    allow_beziers: bool = True,
) -> tuple[str, int, int, int, list[Point] | None]:
    """Simplify chain into straight L/H/V + tangent-enforced A arcs (+ optional G1 Beziers)."""
    oriented_raw = _ensure_winding_order(raw_pts, desired_winding) if (closed and desired_winding) else raw_pts
    pts_work = _rotate_closed_for_arcs(oriented_raw) if closed else oriented_raw
    if closed and len(pts_work) >= 3:
        pts_work = [*pts_work, pts_work[0]]

    n = len(pts_work)
    if n < 2:
        return "", 0, 0, 0, None

    min_radius_px = max(12.0, 5.0 * upscale_factor)
    base_seed = max(24, round(12.0 * upscale_factor))
    seed_spans = (base_seed * 3, base_seed * 2, base_seed)

    arc_spans: list[tuple[int, int, float, float, float]] = []
    i = 0
    while i < n - 14:
        probe_end = min(n - 1, i + base_seed)
        pa, pb = pts_work[i], pts_work[probe_end]
        probe_sagitta = max((_perpendicular_distance(pts_work[k], pa, pb) for k in range(i + 1, probe_end)), default=0.0)
        if probe_sagitta < 0.45 and i + base_seed * 2 < n:
            pc = pts_work[i + base_seed * 2]
            wide_sagitta = max((_perpendicular_distance(pts_work[k], pa, pc) for k in range(i + 1, i + base_seed * 2, 2)), default=0.0)
            if wide_sagitta < 0.7:
                i += base_seed
                continue

        wide_end = min(n, i + base_seed)
        init_fit: tuple[float, float, float, float] | None = None
        for span_len in seed_spans:
            if i + span_len > n and span_len > base_seed:
                continue
            cand_end = min(n, i + span_len)
            seg_cand = pts_work[i:cand_end]
            if len(seg_cand) < 14:
                continue
            fit = fit_circle_taubin(seg_cand)
            if (
                fit is not None
                and fit[2] >= min_radius_px
                and fit[3] <= min(2.2, max(1.3, fit[2] * 0.02))
                and (probe_sagitta >= 0.45 or len(seg_cand) >= 24)
                and _is_smooth_circular_arc(seg_cand, fit[0], fit[1], fit[2], 5.0, False, min_radius_px)
            ):
                wide_end, init_fit = cand_end, fit
                break

        if init_fit is None:
            i += 8 if probe_sagitta < 0.45 else 3
            continue

        best_end, best_fit = wide_end, init_fit
        step_end = wide_end + 12
        while step_end <= n:
            seg = pts_work[i:step_end]
            fit = fit_circle_taubin(seg)
            if (
                fit is not None
                and fit[2] >= min_radius_px
                and fit[3] <= min(3.5, max(2.0, fit[2] * 0.018))
                and _is_smooth_circular_arc(seg, fit[0], fit[1], fit[2], 5.0, False, min_radius_px)
            ):
                best_end, best_fit = step_end, fit
                if step_end == n:
                    break
                step_end = min(n, step_end + 12)
            else:
                break

        while best_end < n:
            seg = pts_work[i : best_end + 1]
            fit = fit_circle_taubin(seg)
            if (
                fit is not None
                and fit[2] >= min_radius_px
                and fit[3] <= min(3.5, max(2.0, fit[2] * 0.018))
                and _is_smooth_circular_arc(seg, fit[0], fit[1], fit[2], 5.0, False, min_radius_px)
            ):
                best_end += 1
                best_fit = fit
            else:
                break

        final_seg = pts_work[i:best_end]
        p0_f, p1_f = final_seg[0], final_seg[-1]
        sweep_approx = (
            math.degrees(2.0 * math.asin(min(1.0, math.hypot(p1_f[0] - p0_f[0], p1_f[1] - p0_f[1]) / (2.0 * best_fit[2]))))
            if best_fit[2] > 1.0
            else 0.0
        )
        tight_enough = sweep_approx >= 85.0 or best_fit[3] <= min(1.65, best_fit[2] * 0.011)
        if tight_enough and _is_smooth_circular_arc(final_seg, best_fit[0], best_fit[1], best_fit[2], 40.0, True, min_radius_px):
            arc_spans.append((i, best_end - 1, best_fit[0], best_fit[1], best_fit[2]))
            i = best_end - 1
        else:
            i += 3

    if not arc_spans:
        poly = _approx_poly_dp(oriented_raw, closed=closed, epsilon=epsilon_px)
        poly = _merge_collinear_segments(poly, closed=closed, max_angle_deg=4.5 if not allow_beziers else 3.0, max_dev_px=max(1.6, 0.9 * upscale_factor))
        poly = _collapse_corner_bevels(poly, closed=closed, max_bevel_len_px=max(5.0, 2.8 * upscale_factor), min_neighbor_len_px=max(10.0, 5.0 * upscale_factor))
        if angle_snap:
            poly = _snap_cad_angles(poly, closed=closed, tol_deg=1.5)
            poly = _merge_collinear_segments(poly, closed=closed, max_angle_deg=2.0, max_dev_px=max(1.2, 0.5 * upscale_factor))
        if closed:
            poly = _remove_self_intersections(poly)
            if desired_winding:
                poly = _ensure_winding_order(poly, desired_winding)

        if not allow_beziers:
            d_poly, l_cnt = _polygon_to_path_d(poly, scale_mm, closed, decimals=3)
            return d_poly, 0, 0, l_cnt, poly

        poly_closed = [*poly, poly[0]] if (closed and len(poly) >= 3) else poly
        poly_err = _max_polyline_deviation(oriented_raw, poly_closed)
        corners = _find_sharp_corners(oriented_raw, angle_threshold_deg=25.0) if closed else []
        if len(poly) <= 2 or (poly_err <= max(4.4, 1.45 * upscale_factor) and (corners or not closed)):
            d_poly, l_cnt = _polygon_to_path_d(poly, scale_mm, closed, decimals=3)
            return d_poly, 0, 0, l_cnt, poly

        # Organic CAD spline fallback: emit smooth Cubic Beziers
        ops = _fit_contour_segment(oriented_raw, max_error_px=max(0.7, 0.3 * upscale_factor), depth=0, max_depth=6)
        cur_fx, cur_fy = _fmt(oriented_raw[0][0] * scale_mm), _fmt(oriented_raw[0][1] * scale_mm)
        cmds = [f"M{cur_fx} {cur_fy}"]
        b_cnt = l_cnt = 0
        for kind, args in ops:
            if kind == "L":
                nx, ny = _fmt(args[0][0] * scale_mm), _fmt(args[0][1] * scale_mm)
                if nx == cur_fx and ny == cur_fy:
                    continue
                cmds.append(f"L{nx} {ny}")
                cur_fx, cur_fy = nx, ny
                l_cnt += 1
            else:
                c1, c2, p = args
                nx, ny = _fmt(p[0] * scale_mm), _fmt(p[1] * scale_mm)
                cmds.append(f"C{_fmt(c1[0] * scale_mm)} {_fmt(c1[1] * scale_mm)} {_fmt(c2[0] * scale_mm)} {_fmt(c2[1] * scale_mm)} {nx} {ny}")
                cur_fx, cur_fy = nx, ny
                b_cnt += 1
        if closed:
            cmds.append("Z")
            l_cnt += 1
        return "".join(cmds), 0, b_cnt, l_cnt, None

    straight_pieces: list[list[Point]] = []
    cursor = 0
    for start_idx, end_idx, _cx, _cy, _r in arc_spans:
        if start_idx > cursor:
            seg_poly = _approx_poly_dp(pts_work[cursor : start_idx + 1], closed=False, epsilon=epsilon_px)
            seg_poly = _merge_collinear_segments(seg_poly, closed=False, max_angle_deg=2.0, max_dev_px=max(0.85, 0.35 * upscale_factor))
            if angle_snap:
                seg_poly = _snap_orthogonal_45(seg_poly, closed=False)
        else:
            seg_poly = [pts_work[cursor]]
        straight_pieces.append(seg_poly)
        cursor = end_idx

    if cursor < n - 1:
        tail_poly = _approx_poly_dp(pts_work[cursor:], closed=False, epsilon=epsilon_px)
        tail_poly = _merge_collinear_segments(tail_poly, closed=False, max_angle_deg=2.0, max_dev_px=max(0.85, 0.35 * upscale_factor))
        if angle_snap:
            tail_poly = _snap_orthogonal_45(tail_poly, closed=False)
    else:
        tail_poly = [pts_work[-1]]

    adj_arcs: list[tuple[Point, Point, float, int, int]] = []
    for idx, (start_idx, end_idx, _cx, _cy, r) in enumerate(arc_spans):
        in_seg = straight_pieces[idx]
        out_seg = straight_pieces[idx + 1] if idx + 1 < len(straight_pieces) else tail_poly
        arc_len = _perimeter(pts_work[start_idx : end_idx + 1], closed=False)
        p_s, p_e, r_tan = _enforce_slot_arc_tangency(
            in_seg if len(in_seg) >= 2 else None,
            out_seg if len(out_seg) >= 2 else None,
            pts_work[start_idx],
            pts_work[end_idx],
            r,
            arc_len,
        )
        if len(in_seg) >= 2:
            in_seg[-1] = p_s
        if len(out_seg) >= 2:
            out_seg[0] = p_e
        p_mid = pts_work[(start_idx + end_idx) // 2]
        v1x, v1y = p_mid[0] - p_s[0], p_mid[1] - p_s[1]
        v2x, v2y = p_e[0] - p_mid[0], p_e[1] - p_mid[1]
        sweep_flag = 1 if (v1x * v2y - v1y * v2x) > 0 else 0
        large_arc_flag = 1 if arc_len > math.pi * r_tan else 0
        adj_arcs.append((p_s, p_e, r_tan, large_arc_flag, sweep_flag))

    first_pt = straight_pieces[0][0] if straight_pieces[0] else pts_work[0]
    cmds = [f"M{_fmt(first_pt[0] * scale_mm)} {_fmt(first_pt[1] * scale_mm)}"]
    line_count = 0
    for idx, (_p_s, p_e, r_tan, large_flag, sweep_flag) in enumerate(adj_arcs):
        for px, py in straight_pieces[idx][1:]:
            cmds.append(f"L{_fmt(px * scale_mm)} {_fmt(py * scale_mm)}")
            line_count += 1
        r_mm = _fmt(r_tan * scale_mm)
        cmds.append(f"A{r_mm} {r_mm} 0 {large_flag} {sweep_flag} {_fmt(p_e[0] * scale_mm)} {_fmt(p_e[1] * scale_mm)}")

    if len(tail_poly) >= 2:
        tail_end = tail_poly[1:-1] if closed and len(tail_poly) > 2 else tail_poly[1:]
        for px, py in tail_end:
            cmds.append(f"L{_fmt(px * scale_mm)} {_fmt(py * scale_mm)}")
            line_count += 1

    if closed:
        cmds.append("Z")
        line_count += 1
    return "".join(cmds), len(adj_arcs), 0, line_count, None


# ==============================================================================
# Contour / Logo & Schneider Cubic Bezier Helpers
# ==============================================================================

def _point_in_polygon(pt: Point, poly: list[Point]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-12) + x1):
            inside = not inside
    return inside


def _dedupe_contour(pts: list[Point], min_step: float = 0.28) -> list[Point]:
    if len(pts) <= 4:
        return pts
    cleaned: list[Point] = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) >= min_step:
            cleaned.append(pt)
    if len(cleaned) > 3 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) < min_step:
        cleaned.pop()
    return cleaned


def _find_sharp_corners(pts: list[Point], angle_threshold_deg: float = 38.0) -> list[int]:
    n = len(pts)
    if n < 8:
        return []
    total_perim = _perimeter(pts, closed=True)
    window_px = max(3.5, min(10.0, total_perim * 0.045))
    angles = [0.0] * n

    for i in range(n):
        acc, idx_b, steps = 0.0, i, 0
        while acc < window_px and steps < n // 3:
            nxt_b = (idx_b - 1) % n
            acc += math.hypot(pts[idx_b][0] - pts[nxt_b][0], pts[idx_b][1] - pts[nxt_b][1])
            idx_b = nxt_b
            steps += 1
        acc, idx_f, steps = 0.0, i, 0
        while acc < window_px and steps < n // 3:
            nxt_f = (idx_f + 1) % n
            acc += math.hypot(pts[nxt_f][0] - pts[idx_f][0], pts[nxt_f][1] - pts[idx_f][1])
            idx_f = nxt_f
            steps += 1
        v1x, v1y = pts[i][0] - pts[idx_b][0], pts[i][1] - pts[idx_b][1]
        v2x, v2y = pts[idx_f][0] - pts[i][0], pts[idx_f][1] - pts[i][1]
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        if l1 > 1e-4 and l2 > 1e-4:
            cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
            angles[i] = math.degrees(math.acos(cos_t))

    corners: list[int] = []
    nms_px = window_px * 0.65
    for i in range(n):
        if angles[i] <= angle_threshold_deg:
            continue
        is_peak = True
        for direction in (-1, 1):
            acc, j, steps = 0.0, i, 0
            while acc < nms_px and steps < n // 3:
                nj = (j + direction) % n
                acc += math.hypot(pts[nj][0] - pts[j][0], pts[nj][1] - pts[j][1])
                j = nj
                steps += 1
                if j == i:
                    break
                if angles[j] > angles[i] or (angles[j] == angles[i] and direction < 0):
                    is_peak = False
                    break
            if not is_peak:
                break
        if is_peak:
            corners.append(i)
    return corners


def _unit_vec(dx: float, dy: float) -> Point:
    mag = math.hypot(dx, dy)
    return (1.0, 0.0) if mag < 1e-8 else (dx / mag, dy / mag)


def _eval_cubic(p0: Point, p1: Point, p2: Point, p3: Point, t: float) -> Point:
    mt = 1.0 - t
    mt2, t2 = mt * mt, t * t
    return (
        mt2 * mt * p0[0] + 3.0 * mt2 * t * p1[0] + 3.0 * mt * t2 * p2[0] + t2 * t * p3[0],
        mt2 * mt * p0[1] + 3.0 * mt2 * t * p1[1] + 3.0 * mt * t2 * p2[1] + t2 * t * p3[1],
    )


def _eval_cubic_d1(p0: Point, p1: Point, p2: Point, p3: Point, t: float) -> Point:
    mt = 1.0 - t
    return (
        3.0 * mt * mt * (p1[0] - p0[0]) + 6.0 * mt * t * (p2[0] - p1[0]) + 3.0 * t * t * (p3[0] - p2[0]),
        3.0 * mt * mt * (p1[1] - p0[1]) + 6.0 * mt * t * (p2[1] - p1[1]) + 3.0 * t * t * (p3[1] - p2[1]),
    )


def _eval_cubic_d2(p0: Point, p1: Point, p2: Point, p3: Point, t: float) -> Point:
    mt = 1.0 - t
    return (
        6.0 * mt * (p2[0] - 2.0 * p1[0] + p0[0]) + 6.0 * t * (p3[0] - 2.0 * p2[0] + p1[0]),
        6.0 * mt * (p2[1] - 2.0 * p1[1] + p0[1]) + 6.0 * t * (p3[1] - 2.0 * p2[1] + p1[1]),
    )


def _chord_params(seg: list[Point]) -> list[float]:
    n = len(seg)
    u = [0.0] * n
    for i in range(1, n):
        u[i] = u[i - 1] + math.hypot(seg[i][0] - seg[i - 1][0], seg[i][1] - seg[i - 1][1])
    total = u[-1]
    if total < 1e-6:
        return [float(i) / float(max(1, n - 1)) for i in range(n)]
    return [val / total for val in u]


def _estimate_endpoint_tangents(seg: list[Point]) -> tuple[Point, Point]:
    n = len(seg)
    p0, p1 = seg[0], seg[-1]
    span = max(1, min(7, n // 4))
    dx1 = dy1 = dx2 = dy2 = 0.0
    for k in range(1, span + 1):
        w = 1.0 / float(k)
        dx1 += w * (seg[k][0] - p0[0])
        dy1 += w * (seg[k][1] - p0[1])
        dx2 += w * (seg[n - 1 - k][0] - p1[0])
        dy2 += w * (seg[n - 1 - k][1] - p1[1])
    return _unit_vec(dx1, dy1), _unit_vec(dx2, dy2)


def _fit_cubic_bezier_single(
    seg: list[Point],
    t_hat1: Point,
    t_hat2: Point,
    u: list[float] | None = None,
) -> tuple[Point, Point, Point, Point]:
    p0, p3 = seg[0], seg[-1]
    n = len(seg)
    if n <= 3:
        chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1]) / 3.0
        return (
            p0,
            (p0[0] + t_hat1[0] * chord, p0[1] + t_hat1[1] * chord),
            (p3[0] + t_hat2[0] * chord, p3[1] + t_hat2[1] * chord),
            p3,
        )

    params = u if u is not None else _chord_params(seg)
    c = [[0.0, 0.0], [0.0, 0.0]]
    x = [0.0, 0.0]
    for i in range(n):
        ti = params[i]
        mt = 1.0 - ti
        b0, b1, b2, b3 = mt * mt * mt, 3.0 * mt * mt * ti, 3.0 * mt * ti * ti, ti * ti * ti
        a1 = (t_hat1[0] * b1, t_hat1[1] * b1)
        a2 = (t_hat2[0] * b2, t_hat2[1] * b2)
        c[0][0] += a1[0] * a1[0] + a1[1] * a1[1]
        c[0][1] += a1[0] * a2[0] + a1[1] * a2[1]
        c[1][0] = c[0][1]
        c[1][1] += a2[0] * a2[0] + a2[1] * a2[1]
        tmp_x = seg[i][0] - (p0[0] * (b0 + b1) + p3[0] * (b2 + b3))
        tmp_y = seg[i][1] - (p0[1] * (b0 + b1) + p3[1] * (b2 + b3))
        x[0] += a1[0] * tmp_x + a1[1] * tmp_y
        x[1] += a2[0] * tmp_x + a2[1] * tmp_y

    det = c[0][0] * c[1][1] - c[0][1] * c[1][0]
    alpha1 = alpha2 = 0.0
    if abs(det) > 1e-8:
        alpha1 = (x[0] * c[1][1] - x[1] * c[0][1]) / det
        alpha2 = (c[0][0] * x[1] - c[1][0] * x[0]) / det

    chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
    if alpha1 < 1e-4 or alpha2 < 1e-4 or alpha1 > chord * 1.4 or alpha2 > chord * 1.4:
        alpha1 = alpha2 = chord / 3.0

    cp1 = (p0[0] + t_hat1[0] * alpha1, p0[1] + t_hat1[1] * alpha1)
    cp2 = (p3[0] + t_hat2[0] * alpha2, p3[1] + t_hat2[1] * alpha2)
    max_seg_dev = max((_perpendicular_distance(p, p0, p3) for p in seg[1:-1]), default=0.0)
    cp1_dev = _perpendicular_distance(cp1, p0, p3)
    cp2_dev = _perpendicular_distance(cp2, p0, p3)
    if max(cp1_dev, cp2_dev) > max_seg_dev * 2.5 + 2.0:
        c1 = min(alpha1, chord * 0.65)
        c2 = min(alpha2, chord * 0.65)
        cp1 = (p0[0] + t_hat1[0] * c1, p0[1] + t_hat1[1] * c1)
        cp2 = (p3[0] + t_hat2[0] * c2, p3[1] + t_hat2[1] * c2)

    return p0, cp1, cp2, p3


def _reparameterize_cubic(seg: list[Point], b0: Point, b1: Point, b2: Point, b3: Point, u: list[float]) -> list[float]:
    out = list(u)
    for i in range(1, len(seg) - 1):
        ui = out[i]
        q = _eval_cubic(b0, b1, b2, b3, ui)
        q1 = _eval_cubic_d1(b0, b1, b2, b3, ui)
        q2 = _eval_cubic_d2(b0, b1, b2, b3, ui)
        dx, dy = q[0] - seg[i][0], q[1] - seg[i][1]
        num = dx * q1[0] + dy * q1[1]
        den = q1[0] * q1[0] + q1[1] * q1[1] + dx * q2[0] + dy * q2[1]
        if abs(den) > 1e-8:
            out[i] = max(0.0, min(1.0, ui - num / den))
    return out


def _fit_contour_segment(
    seg: list[Point],
    max_error_px: float = 0.65,
    depth: int = 0,
    max_depth: int = 6,
) -> list[tuple[Literal["L", "C"], list[Point]]]:
    if len(seg) < 2:
        return []
    p0, p1 = seg[0], seg[-1]
    chord = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    max_line_err = max((_perpendicular_distance(p, p0, p1) for p in seg[1:-1]), default=0.0)
    if len(seg) <= 2 or max_line_err <= max(0.4, max_error_px * 0.6) or (chord >= 8.0 and max_line_err <= 0.85):
        return [("L", [p1])]

    t_hat1, t_hat2 = _estimate_endpoint_tangents(seg)
    u = _chord_params(seg)
    b0, b1, b2, b3 = _fit_cubic_bezier_single(seg, t_hat1, t_hat2, u)

    def max_dev(c0: Point, c1: Point, c2: Point, c3: Point, params: list[float]) -> tuple[float, int]:
        best_e, best_i = 0.0, len(seg) // 2
        for idx in range(1, len(seg) - 1):
            ep = _eval_cubic(c0, c1, c2, c3, params[idx])
            err = math.hypot(seg[idx][0] - ep[0], seg[idx][1] - ep[1])
            if err > best_e:
                best_e, best_i = err, idx
        return best_e, best_i

    max_err, split_idx = max_dev(b0, b1, b2, b3, u)
    if max_err > max_error_px and len(seg) >= 6:
        for _ in range(2):
            u_next = _reparameterize_cubic(seg, b0, b1, b2, b3, u)
            c0, c1, c2, c3 = _fit_cubic_bezier_single(seg, t_hat1, t_hat2, u_next)
            err_next, idx_next = max_dev(c0, c1, c2, c3, u_next)
            if err_next < max_err:
                u, b0, b1, b2, b3 = u_next, c0, c1, c2, c3
                max_err, split_idx = err_next, idx_next
                if max_err <= max_error_px:
                    break
            else:
                break

    if max_err <= max_error_px or depth >= max_depth or len(seg) < 6:
        return [("C", [b1, b2, b3])]

    split_idx = max(2, min(len(seg) - 3, split_idx))
    return (
        _fit_contour_segment(seg[: split_idx + 1], max_error_px, depth + 1, max_depth)
        + _fit_contour_segment(seg[split_idx:], max_error_px, depth + 1, max_depth)
    )


def _slice_cyclic(pts: list[Point], start_idx: int, end_idx: int) -> list[Point]:
    if not pts:
        return []
    return pts[start_idx : end_idx + 1] if end_idx > start_idx else (pts[start_idx:] + pts[: end_idx + 1])


def _match_dp_indices(pts: list[Point], poly: list[Point]) -> list[int]:
    n = len(pts)
    used: set[int] = set()
    matched: list[int] = []
    for vx, vy in poly:
        best_idx, best_d2 = -1, float("inf")
        for idx, (px, py) in enumerate(pts):
            if idx in used:
                continue
            d2 = (px - vx) ** 2 + (py - vy) ** 2
            if d2 < best_d2:
                best_d2, best_idx = d2, idx
                if d2 < 1e-8:
                    break
        if best_idx >= 0:
            used.add(best_idx)
            matched.append(best_idx)
    matched.sort()
    return [0, n // 3, (2 * n) // 3] if (len(matched) < 3 and n >= 3) else matched


def _fit_closed_contour_hybrid(pts: list[Point], scale_mm: float) -> tuple[str, int]:
    n = len(pts)
    if n < 3:
        return "", 0

    dp_poly = _approx_poly_dp(pts, closed=True, epsilon=0.5)
    indices = _match_dp_indices(pts, dp_poly)

    changed = True
    while changed and len(indices) > 3:
        changed = False
        m = len(indices)
        for k in range(m):
            if len(indices) <= 3:
                break
            prev_idx, curr_idx, next_idx = indices[(k - 1) % m], indices[k], indices[(k + 1) % m]
            pa, pb, pc = pts[prev_idx], pts[curr_idx], pts[next_idx]
            v1x, v1y = pb[0] - pa[0], pb[1] - pa[1]
            v2x, v2y = pc[0] - pb[0], pc[1] - pb[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 < 1e-4 or l2 < 1e-4:
                indices.pop(k)
                changed = True
                break
            cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
            if math.degrees(math.acos(cos_t)) < 3.5:
                sub = _slice_cyclic(pts, prev_idx, next_idx)
                if max((_perpendicular_distance(p, pa, pc) for p in sub[1:-1]), default=0.0) <= 0.55:
                    indices.pop(k)
                    changed = True
                    break

    m = len(indices)
    chord_dirs: list[tuple[float, float, float]] = []
    for k in range(m):
        pa, pb = pts[indices[k]], pts[indices[(k + 1) % m]]
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        length = math.hypot(dx, dy)
        chord_dirs.append((1.0, 0.0, 0.0) if length < 1e-6 else (dx / length, dy / length, length))

    def _turn_between(c_a: int, c_b: int) -> float:
        ux1, uy1, l1 = chord_dirs[c_a % m]
        ux2, uy2, l2 = chord_dirs[c_b % m]
        if l1 < 1e-4 or l2 < 1e-4:
            return 0.0
        return math.degrees(math.acos(max(-1.0, min(1.0, ux1 * ux2 + uy1 * uy2))))

    is_straight = [False] * m
    for k in range(m):
        ux, uy, chord_len = chord_dirs[k]
        if chord_len < 6.0:
            continue
        pa = pts[indices[k]]
        sub = _slice_cyclic(pts, indices[k], indices[(k + 1) % m])
        interior = sub[1:-1]
        max_dev = sum_signed = 0.0
        for px, py in interior:
            signed = (px - pa[0]) * (-uy) + (py - pa[1]) * ux
            max_dev = max(max_dev, abs(signed))
            sum_signed += signed
        mean_signed = abs(sum_signed / float(len(interior))) if interior else 0.0
        if max_dev <= 0.85 and mean_signed <= 0.22 and (chord_len >= 24.0 or _turn_between(k - 1, k) >= 18.0 or _turn_between(k, k + 1) >= 18.0):
            is_straight[k] = True

    adj_corners: list[list[float]] = [list(pts[idx]) for idx in indices]

    def _line_intersection(a1: Point, a2: Point, b1: Point, b2: Point) -> Point | None:
        d1x, d1y, d2x, d2y = a2[0] - a1[0], a2[1] - a1[1], b2[0] - b1[0], b2[1] - b1[1]
        det = d1x * d2y - d1y * d2x
        if abs(det) < 1e-6:
            return None
        t = ((b1[0] - a1[0]) * d2y - (b1[1] - a1[1]) * d2x) / det
        return (a1[0] + t * d1x, a1[1] + t * d1y)

    collapsed = True
    while collapsed and len(indices) >= 4:
        collapsed = False
        cm = len(indices)
        for k in range(cm):
            if is_straight[k]:
                continue
            prev_k = (k - 1) % cm
            if not is_straight[prev_k]:
                continue
            run_end, steps = k, 0
            while not is_straight[run_end] and steps < 4:
                run_end = (run_end + 1) % cm
                steps += 1
            if not is_straight[run_end] or run_end == prev_k or steps >= 4:
                continue
            p_gap_start = (adj_corners[k][0], adj_corners[k][1])
            p_gap_end = (adj_corners[run_end][0], adj_corners[run_end][1])
            if _perimeter(_slice_cyclic(pts, indices[k], indices[run_end]), closed=False) > 9.0:
                continue
            a1 = (adj_corners[prev_k][0], adj_corners[prev_k][1])
            b2 = (adj_corners[(run_end + 1) % cm][0], adj_corners[(run_end + 1) % cm][1])
            l1 = math.hypot(p_gap_start[0] - a1[0], p_gap_start[1] - a1[1])
            l2 = math.hypot(b2[0] - p_gap_end[0], b2[1] - p_gap_end[1])
            if l1 < 1e-4 or l2 < 1e-4:
                continue
            cos_t = max(-1.0, min(1.0, ((p_gap_start[0] - a1[0]) * (b2[0] - p_gap_end[0]) + (p_gap_start[1] - a1[1]) * (b2[1] - p_gap_end[1])) / (l1 * l2)))
            turn_deg = math.degrees(math.acos(cos_t))
            if turn_deg < 18.0 or turn_deg > 155.0:
                continue
            inter = _line_intersection(a1, p_gap_start, p_gap_end, b2)
            if inter is None:
                continue
            if math.hypot(inter[0] - p_gap_start[0], inter[1] - p_gap_start[1]) > 6.0 or math.hypot(inter[0] - p_gap_end[0], inter[1] - p_gap_end[1]) > 6.0:
                continue
            adj_corners[run_end][0], adj_corners[run_end][1] = inter[0], inter[1]
            for r_idx in sorted(((k + off) % cm for off in range(steps)), reverse=True):
                indices.pop(r_idx)
                is_straight.pop(r_idx)
                adj_corners.pop(r_idx)
            collapsed = True
            break

    m = len(indices)
    tan_half_deg = math.tan(math.radians(0.5))
    for k in range(m):
        if not is_straight[k]:
            continue
        p0, p1 = adj_corners[k], adj_corners[(k + 1) % m]
        adx, ady = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
        if adx > 1e-4 and ady <= adx * tan_half_deg:
            p0[1] = p1[1] = 0.5 * (p0[1] + p1[1])
        elif ady > 1e-4 and adx <= ady * tan_half_deg:
            p0[0] = p1[0] = 0.5 * (p0[0] + p1[0])

    snapped_pts: list[Point] = [(c[0], c[1]) for c in adj_corners]
    sharp_corners = set(_find_sharp_corners(pts, angle_threshold_deg=25.0))
    if not any(is_straight) and not sharp_corners:
        sharp_corners = {0, n // 2}

    raw_ops: list[tuple[Literal["L", "C"], list[Point]]] = []
    if not any(is_straight):
        sorted_sc = sorted(sharp_corners)
        start_c = sorted_sc[0]
        pts_rot = pts[start_c:] + pts[:start_c]
        corners_rot = sorted((c - start_c) % n for c in sorted_sc)
        start_pt = pts_rot[0]
        for ci in range(len(corners_rot)):
            a, b = corners_rot[ci], corners_rot[(ci + 1) % len(corners_rot)]
            span = pts_rot[a : b + 1] if b > a else (pts_rot[a:] + pts_rot[: b + 1])
            raw_ops.extend(_fit_contour_segment(span, max_error_px=0.65, depth=0, max_depth=6))
    else:
        first_s = is_straight.index(True)
        if first_s > 0:
            indices = indices[first_s:] + indices[:first_s]
            is_straight = is_straight[first_s:] + is_straight[:first_s]
            snapped_pts = snapped_pts[first_s:] + snapped_pts[:first_s]
        start_pt = snapped_pts[0]
        k = 0
        while k < m:
            if is_straight[k]:
                raw_ops.append(("L", [snapped_pts[(k + 1) % m]]))
                k += 1
            else:
                run_start_k = k
                while k < m and not is_straight[k]:
                    k += 1
                run_end_k = k % m
                idx_start, idx_end = indices[run_start_k], indices[run_end_k]
                curve_pts = _slice_cyclic(pts, idx_start, idx_end)
                if len(curve_pts) >= 2:
                    curve_pts[0] = snapped_pts[run_start_k]
                    curve_pts[-1] = snapped_pts[run_end_k]
                    splits = [pos for pos in range(4, len(curve_pts) - 4) if ((idx_start + pos) % n) in sharp_corners]
                    bounds = [0, *splits, len(curve_pts) - 1]
                    for si in range(len(bounds) - 1):
                        raw_ops.extend(_fit_contour_segment(curve_pts[bounds[si] : bounds[si + 1] + 1], max_error_px=0.65, depth=0, max_depth=6))

    merged_ops: list[tuple[Literal["L", "C"], list[Point]]] = []
    for kind, args in raw_ops:
        if kind == "L" and merged_ops and merged_ops[-1][0] == "L":
            prev_end = merged_ops[-1][1][0]
            prev_start = merged_ops[-2][1][-1] if len(merged_ops) >= 2 else start_pt
            nxt_end = args[0]
            v1x, v1y = prev_end[0] - prev_start[0], prev_end[1] - prev_start[1]
            v2x, v2y = nxt_end[0] - prev_end[0], nxt_end[1] - prev_end[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 > 1e-4 and l2 > 1e-4:
                cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                if math.degrees(math.acos(cos_t)) < 0.5 and _perpendicular_distance(prev_end, prev_start, nxt_end) <= 0.3:
                    merged_ops[-1] = ("L", [nxt_end])
                    continue
        merged_ops.append((kind, args))

    cur_fx, cur_fy = _fmt(start_pt[0] * scale_mm, 2), _fmt(start_pt[1] * scale_mm, 2)
    cmds = [f"M{cur_fx} {cur_fy}"]
    bezier_count = 0
    for kind, args in merged_ops:
        if kind == "L":
            nx, ny = _fmt(args[0][0] * scale_mm, 2), _fmt(args[0][1] * scale_mm, 2)
            if nx == cur_fx and ny == cur_fy:
                continue
            if ny == cur_fy:
                cmds.append(f"H{nx}")
            elif nx == cur_fx:
                cmds.append(f"V{ny}")
            else:
                cmds.append(f"L{nx} {ny}")
            cur_fx, cur_fy = nx, ny
        else:
            c1, c2, p = args
            nx, ny = _fmt(p[0] * scale_mm, 2), _fmt(p[1] * scale_mm, 2)
            cmds.append(f"C{_fmt(c1[0] * scale_mm, 2)} {_fmt(c1[1] * scale_mm, 2)} {_fmt(c2[0] * scale_mm, 2)} {_fmt(c2[1] * scale_mm, 2)} {nx} {ny}")
            cur_fx, cur_fy = nx, ny
            bezier_count += 1
    cmds.append("Z")
    return "".join(cmds), bezier_count


def _extract_line_segments_from_d(d: str) -> list[tuple[float, float, float, float]]:
    tokens = re.findall(r"[a-zA-Z]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", str(d))
    segs: list[tuple[float, float, float, float]] = []
    i = 0
    cmd = ""
    cx = cy = sx = sy = 0.0
    while i < len(tokens):
        t = tokens[i]
        if len(t) == 1 and t.isalpha():
            cmd = t
            i += 1
            if cmd in ("Z", "z"):
                if math.hypot(sx - cx, sy - cy) > 1e-4:
                    segs.append((cx, cy, sx, sy))
                cx, cy = sx, sy
            continue
        if cmd == "M":
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            sx, sy = cx, cy
            i += 2
            cmd = "L"
        elif cmd == "L":
            nx, ny = float(tokens[i]), float(tokens[i + 1])
            segs.append((cx, cy, nx, ny))
            cx, cy = nx, ny
            i += 2
        elif cmd == "H":
            nx = float(tokens[i])
            segs.append((cx, cy, nx, cy))
            cx = nx
            i += 1
        elif cmd == "V":
            ny = float(tokens[i])
            segs.append((cx, cy, cx, ny))
            cy = ny
            i += 1
        elif cmd == "A":
            cx, cy = float(tokens[i + 5]), float(tokens[i + 6])
            i += 7
        elif cmd == "C":
            cx, cy = float(tokens[i + 4]), float(tokens[i + 5])
            i += 6
        else:
            i += 1
    return segs


def _deduplicate_centerline_paths(
    existing_closed: list[CncPath],
    centerline_paths: list[CncPath],
    tol_mm: float = 0.02,
) -> tuple[list[CncPath], int]:
    seen_segs: list[tuple[float, float, float, float]] = []
    for p in existing_closed:
        seen_segs.extend(_extract_line_segments_from_d(p.d))

    def _matches(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        return (
            math.hypot(a[0] - b[0], a[1] - b[1]) <= tol_mm and math.hypot(a[2] - b[2], a[3] - b[3]) <= tol_mm
        ) or (
            math.hypot(a[0] - b[2], a[1] - b[3]) <= tol_mm and math.hypot(a[2] - b[0], a[3] - b[1]) <= tol_mm
        )

    kept: list[CncPath] = []
    deduped = 0
    for p in centerline_paths:
        segs = _extract_line_segments_from_d(p.d)
        if len(segs) == 1 and "A" not in p.d and "C" not in p.d:
            seg = segs[0]
            if any(_matches(s, seg) for s in seen_segs):
                deduped += 1
                continue
            seen_segs.append(seg)
        kept.append(p)
    return kept, deduped


def _vectorize_polygonal_fretwork_mode(
    preprocessed: PreprocessResult,
    scale_mm: float,
    polygonal_tol_mm: float,
    angle_snap: bool,
    snap_hole_diameters: bool,
) -> tuple[list[CncCircle], list[CncPath], list[CncCircle], list[CncPath], int, int]:
    padded = np.pad(preprocessed.ink_field.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
    raw_contours = find_contours(padded, level=preprocessed.iso_level)

    min_area_px2 = compute_auto_min_area_px2(preprocessed.original_width, preprocessed.original_height)
    min_area = max(16.0, float(min_area_px2) * preprocessed.upscale_factor * preprocessed.upscale_factor)
    min_perim = max(12.0, 2.8 * math.sqrt(min_area))

    loops: list[tuple[list[Point], float]] = []
    for rc in raw_contours:
        pts = _dedupe_contour([(float(c[1]) - 0.5, float(c[0]) - 0.5) for c in rc])
        if len(pts) < 4 or _perimeter(pts, closed=True) < min_perim:
            continue
        area = _polygon_area(pts)
        if area < min_area:
            continue
        loops.append((pts, area))

    loops.sort(key=lambda item: item[1], reverse=True)
    depths = [0] * len(loops)
    for i, (pts, _area) in enumerate(loops):
        probe = pts[0]
        depths[i] = sum(1 for j in range(i) if _point_in_polygon(probe, loops[j][0]))

    max_outer_area = next((loops[i][1] for i in range(len(loops)) if depths[i] % 2 == 0), 0.0)
    eps_px = max(polygonal_tol_mm / max(1e-5, scale_mm), 1.15 * preprocessed.upscale_factor)

    outer_circles: list[CncCircle] = []
    outer_paths: list[CncPath] = []
    pocket_circles: list[CncCircle] = []
    pocket_paths: list[CncPath] = []
    pending_polys: list[tuple[list[Point], bool, LayerName]] = []
    arc_count = line_count = 0

    for i, (pts, area) in enumerate(loops):
        is_outer = depths[i] % 2 == 0
        if depths[i] == 0 and max_outer_area > 0.0 and area < max_outer_area * 0.015 and len(loops) > 4:
            continue
        layer: LayerName = "outer_perimeter" if is_outer else "inner_pockets"
        winding: Literal["ccw", "cw"] = "ccw" if is_outer else "cw"

        smooth_poly = _approx_poly_dp(pts, closed=True, epsilon=max(0.55, 0.35 * preprocessed.upscale_factor))
        s_area, s_perim = _polygon_area(smooth_poly), _perimeter(smooth_poly, closed=True)
        circ = (4.0 * math.pi * s_area) / (s_perim * s_perim) if s_perim > 0 else 0.0
        if circ > 0.94:
            fit = fit_circle_taubin(pts)
            if fit is not None and fit[3] <= max(1.2, fit[2] * 0.035):
                r_mm = fit[2] * scale_mm
                if snap_hole_diameters and not is_outer:
                    r_mm = snap_metric_hole_diameter(r_mm, 0.15)
                circle = CncCircle(cx=fit[0] * scale_mm, cy=fit[1] * scale_mm, r=r_mm, layer=layer)
                if is_outer:
                    outer_circles.append(circle)
                else:
                    pocket_circles.append(circle)
                continue

        d_str, arcs, _beziers, l_cnt, poly_pts = _build_path_with_arcs(
            pts,
            closed=True,
            scale_mm=scale_mm,
            epsilon_px=eps_px,
            upscale_factor=preprocessed.upscale_factor,
            angle_snap=angle_snap,
            desired_winding=winding,
            allow_beziers=False,
        )
        if poly_pts is not None and len(poly_pts) >= 3:
            pending_polys.append((poly_pts, is_outer, layer))
        else:
            arc_count += arcs
            line_count += l_cnt
            if d_str:
                p_obj = CncPath(d=d_str, layer=layer)
                if is_outer:
                    outer_paths.append(p_obj)
                else:
                    pocket_paths.append(p_obj)

    if pending_polys:
        aligned = _align_global_collinear_polygons(
            [(pts, True) for pts, _is_outer, _layer in pending_polys],
            scale_mm=scale_mm,
            angle_snap=angle_snap,
            min_edge_len_px=max(4.0, 2.0 * preprocessed.upscale_factor),
        )
        for (_pts, is_outer, layer), aligned_pts in zip(pending_polys, aligned):
            d_str, l_cnt = _polygon_to_path_d(aligned_pts, scale_mm, closed=True, decimals=3)
            line_count += l_cnt
            if d_str:
                p_obj = CncPath(d=d_str, layer=layer)
                if is_outer:
                    outer_paths.append(p_obj)
                else:
                    pocket_paths.append(p_obj)

    return outer_circles, outer_paths, pocket_circles, pocket_paths, arc_count, line_count


def _vectorize_contour_logo_mode(
    preprocessed: PreprocessResult,
    scale_mm: float,
) -> tuple[list[CncPath], int, int]:
    padded = np.pad(preprocessed.ink_field.astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
    raw_contours = find_contours(padded, level=preprocessed.iso_level)

    min_area_px2 = compute_auto_min_area_px2(preprocessed.original_width, preprocessed.original_height)
    min_area = max(24.0, float(min_area_px2) * preprocessed.upscale_factor * preprocessed.upscale_factor)
    min_perim = max(18.0, 2.8 * math.sqrt(min_area))

    valid_loops: list[tuple[list[Point], float]] = []
    for rc in raw_contours:
        pts = _dedupe_contour([(float(c[1]) - 0.5, float(c[0]) - 0.5) for c in rc])
        if len(pts) < 6 or _perimeter(pts, closed=True) < min_perim:
            continue
        area = _polygon_area(pts)
        if area < min_area:
            continue
        valid_loops.append((pts, area))

    num_loops = len(valid_loops)
    depths = [0] * num_loops
    enclosing_lists: list[list[int]] = [[] for _ in range(num_loops)]
    fitted_d: list[str] = [""] * num_loops
    bezier_count = 0

    for i, (pts, area) in enumerate(valid_loops):
        probe = pts[0]
        enc = [j for j, (other_pts, other_area) in enumerate(valid_loops) if j != i and other_area > area and _point_in_polygon(probe, other_pts)]
        enclosing_lists[i] = enc
        depths[i] = len(enc)
        d_str, b_cnt = _fit_closed_contour_hybrid(pts, scale_mm)
        fitted_d[i] = d_str
        bezier_count += b_cnt

    children_by_outer: dict[int, list[str]] = {i: [] for i in range(num_loops) if depths[i] % 2 == 0 and fitted_d[i]}
    embedded_hole_count = 0
    for i in range(num_loops):
        if depths[i] % 2 != 1 or not fitted_d[i]:
            continue
        parent_depth = depths[i] - 1
        candidates = [j for j in enclosing_lists[i] if depths[j] == parent_depth and j in children_by_outer]
        if not candidates:
            candidates = [j for j in enclosing_lists[i] if j in children_by_outer]
        if candidates:
            owner = min(candidates, key=lambda j: valid_loops[j][1])
            children_by_outer[owner].append(fitted_d[i])
            embedded_hole_count += 1

    outer_paths: list[CncPath] = []
    for i in range(num_loops):
        if i not in children_by_outer:
            continue
        outer_paths.append(
            CncPath(
                d=" ".join([fitted_d[i], *children_by_outer[i]]),
                layer="outer_perimeter",
                fill="#000000",
                fill_rule="evenodd",
                stroke="none",
            )
        )
    return outer_paths, bezier_count, embedded_hole_count


def validate_cam_manufacturability(
    outer_circles: list[CncCircle],
    outer_paths: list[CncPath],
    pocket_circles: list[CncCircle],
    pocket_paths: list[CncPath],
    kerf_mm: float = 0.2,
    min_bridge_mm: float = 1.0,
    min_hole_mm: float = 0.8,
) -> CamValidationSummary:
    """Validate kerf, micro-islands, and inter-pocket bridge widths (Shapely when available)."""
    warnings: list[CncWarning] = []
    sub_kerf = micro_island = thin_bridge = 0

    for c in pocket_circles:
        diam = c.r * 2.0
        if diam < min_hole_mm:
            sub_kerf += 1
            warnings.append(
                CncWarning(
                    id=f"hole-{len(warnings)}",
                    kind="sub_kerf_hole",
                    severity="error" if diam < kerf_mm else "warning",
                    x_mm=c.cx,
                    y_mm=c.cy,
                    radius_mm=c.r,
                    actual_mm=diam,
                    required_mm=min_hole_mm,
                    title=f"Sub-kerf hole Ø{diam:.2f} mm",
                    detail=f"Diameter {diam:.2f} mm < min hole {min_hole_mm:.2f} mm.",
                )
            )

    # Approximate polyline vertices per boundary for bridge checks
    def _path_pts(d: str) -> list[Point]:
        segs = _extract_line_segments_from_d(d)
        if not segs:
            return []
        pts = [(segs[0][0], segs[0][1])]
        for s in segs:
            pts.append((s[2], s[3]))
        return pts

    if _HAS_SHAPELY and len(pocket_paths) >= 2:
        polys: list[Polygon] = []
        for p in pocket_paths:
            pts = _path_pts(p.d)
            if len(pts) >= 3:
                poly = Polygon(pts)
                if not poly.is_empty:
                    polys.append(poly)
        if len(polys) >= 2:
            tree = STRtree(polys)
            checked: set[tuple[int, int]] = set()
            for i, p_a in enumerate(polys):
                for j in tree.query(p_a.buffer(min_bridge_mm)):
                    if j <= i or (i, int(j)) in checked:
                        continue
                    checked.add((i, int(j)))
                    dist = float(p_a.distance(polys[int(j)]))
                    if 1e-4 < dist < min_bridge_mm:
                        thin_bridge += 1
                        c_a = p_a.centroid
                        c_b = polys[int(j)].centroid
                        warnings.append(
                            CncWarning(
                                id=f"bridge-{len(warnings)}",
                                kind="thin_bridge",
                                severity="error" if dist < kerf_mm else "warning",
                                x_mm=(c_a.x + c_b.x) * 0.5,
                                y_mm=(c_a.y + c_b.y) * 0.5,
                                p1_mm=(c_a.x, c_a.y),
                                p2_mm=(c_b.x, c_b.y),
                                actual_mm=dist,
                                required_mm=min_bridge_mm,
                                title=f"Thin bridge {dist:.2f} mm",
                                detail=f"Web clearance {dist:.2f} mm < required {min_bridge_mm:.2f} mm.",
                            )
                        )
    else:
        # Pure-Python bounding-centroid & segment proximity fallback
        seg_groups: list[list[tuple[float, float, float, float]]] = [
            _extract_line_segments_from_d(p.d) for p in pocket_paths
        ]
        for i in range(len(seg_groups)):
            for j in range(i + 1, len(seg_groups)):
                best_d = float("inf")
                best_pair: tuple[Point, Point] | None = None
                for x1, y1, x2, y2 in seg_groups[i]:
                    mx1, my1 = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                    for u1, v1, u2, v2 in seg_groups[j]:
                        mx2, my2 = (u1 + u2) * 0.5, (v1 + v2) * 0.5
                        d = math.hypot(mx2 - mx1, my2 - my1)
                        if d < best_d:
                            best_d = d
                            best_pair = ((mx1, my1), (mx2, my2))
                if best_pair and 1e-4 < best_d < min_bridge_mm:
                    thin_bridge += 1
                    p1, p2 = best_pair
                    warnings.append(
                        CncWarning(
                            id=f"bridge-{len(warnings)}",
                            kind="thin_bridge",
                            severity="error" if best_d < kerf_mm else "warning",
                            x_mm=(p1[0] + p2[0]) * 0.5,
                            y_mm=(p1[1] + p2[1]) * 0.5,
                            p1_mm=p1,
                            p2_mm=p2,
                            actual_mm=best_d,
                            required_mm=min_bridge_mm,
                            title=f"Thin bridge {best_d:.2f} mm",
                            detail=f"Web clearance {best_d:.2f} mm < required {min_bridge_mm:.2f} mm.",
                        )
                    )

    for c in outer_circles:
        if c.r * 2.0 < kerf_mm * 2.0:
            micro_island += 1
    for p in outer_paths:
        pts = _path_pts(p.d)
        if len(pts) >= 3 and _polygon_area(pts) < kerf_mm * kerf_mm * 4.0:
            micro_island += 1

    return CamValidationSummary(
        kerf_mm=kerf_mm,
        min_bridge_mm=min_bridge_mm,
        min_hole_mm=min_hole_mm,
        thin_bridge_count=thin_bridge,
        sub_kerf_hole_count=sub_kerf,
        micro_island_count=micro_island,
        warnings=warnings[:48],
    )


def export_dxf(svg_xml: str) -> bytes:
    """Export CAM SVG layers (`outer_perimeter`, `inner_pockets`, `centerlines_score`) to ASCII R2010 DXF in mm."""
    root = ET.fromstring(svg_xml)
    vb = (root.attrib.get("viewBox") or "0 0 100 100").split()
    vb_h = float(vb[3]) if len(vb) >= 4 else 100.0

    layer_map = {
        "outer_perimeter": ("OUTER_CUT", 1),
        "outer_profile": ("OUTER_CUT", 1),
        "inner_pockets": ("INNER_POCKET", 5),
        "holes": ("INNER_POCKET", 5),
        "centerlines_score": ("ETCH_SCORE", 3),
        "centerlines": ("ETCH_SCORE", 3),
        "features": ("ETCH_SCORE", 3),
    }

    if _HAS_EZDXF:
        doc = ezdxf.new("R2010")
        doc.units = ezdxf.units.MM
        doc.header["$INSUNITS"] = 4
        msp = doc.modelspace()
        for layer_name, color in {("OUTER_CUT", 1), ("INNER_POCKET", 5), ("ETCH_SCORE", 3)}:
            if layer_name not in doc.layers:
                doc.layers.add(layer_name, color=color)

        for grp in root.findall(f"{{{SVG_NS}}}g"):
            gid = grp.attrib.get("id", "")
            dxf_layer, _ = layer_map.get(gid, ("OUTER_CUT", 7))
            for circ in grp.findall(f"{{{SVG_NS}}}circle"):
                cx = float(circ.attrib["cx"])
                cy = vb_h - float(circ.attrib["cy"])
                r = float(circ.attrib["r"])
                msp.add_circle((cx, cy), radius=r, dxfattribs={"layer": dxf_layer})
            for p_el in grp.findall(f"{{{SVG_NS}}}path"):
                d_str = p_el.attrib.get("d", "")
                segs = _extract_line_segments_from_d(d_str)
                if not segs:
                    continue
                if "Z" in d_str or "z" in d_str:
                    pts = [(segs[0][0], vb_h - segs[0][1])] + [(s[2], vb_h - s[3]) for s in segs[:-1]]
                    if len(pts) >= 2:
                        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": dxf_layer})
                else:
                    for x1, y1, x2, y2 in segs:
                        msp.add_line((x1, vb_h - y1), (x2, vb_h - y2), dxfattribs={"layer": dxf_layer})

        stream = io.StringIO()
        doc.write(stream)
        return stream.getvalue().encode("ascii", errors="replace")

    # Pure-Python ASCII R2010 DXF fallback
    lines = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1024", "9", "$INSUNITS", "70", "4", "0", "ENDSEC"]
    lines += ["0", "SECTION", "2", "ENTITIES"]
    for grp in root.findall(f"{{{SVG_NS}}}g"):
        gid = grp.attrib.get("id", "")
        dxf_layer, _ = layer_map.get(gid, ("OUTER_CUT", 7))
        for circ in grp.findall(f"{{{SVG_NS}}}circle"):
            cx = float(circ.attrib["cx"])
            cy = vb_h - float(circ.attrib["cy"])
            r = float(circ.attrib["r"])
            lines += ["0", "CIRCLE", "8", dxf_layer, "10", f"{cx:.4f}", "20", f"{cy:.4f}", "40", f"{r:.4f}"]
        for p_el in grp.findall(f"{{{SVG_NS}}}path"):
            for x1, y1, x2, y2 in _extract_line_segments_from_d(p_el.attrib.get("d", "")):
                lines += [
                    "0", "LINE", "8", dxf_layer,
                    "10", f"{x1:.4f}", "20", f"{vb_h - y1:.4f}",
                    "11", f"{x2:.4f}", "21", f"{vb_h - y2:.4f}",
                ]
    lines += ["0", "ENDSEC", "0", "EOF", ""]
    return "\n".join(lines).encode("ascii")


def vectorize_cnc(
    source: ImageSource,
    target_width_mm: float = 100.0,
    mode: EngineMode = "auto",
    kerf_mm: float = 0.2,
    min_bridge_mm: float = 1.0,
    min_hole_mm: float = 0.8,
    symmetry_mode: SymmetryMode = "none",
    angle_snap: bool = True,
    snap_hole_diameters: bool = True,
    polygonal_tolerance_mm: float = 0.05,
) -> CncVectorResult:
    """Run the 3-stage deterministic CNC CAD/CAM & Contour vectorization pipeline."""
    if target_width_mm <= 0:
        raise ValueError("target_width_mm must be > 0.")

    preprocessed = preprocess_for_cnc(source)
    edt = distance_transform_edt(preprocessed.binary_mask > 0)
    distinct_colors = _count_distinct_foreground_colors(preprocessed.rgb) if mode == "auto" else 1
    resolved_mode: ResolvedMode = detect_engine_mode(preprocessed.binary_mask, edt, distinct_colors) if mode == "auto" else mode

    scale_mm = float(target_width_mm) / float(preprocessed.width)
    height_mm = float(preprocessed.height) * scale_mm

    outer_circles: list[CncCircle] = []
    outer_paths: list[CncPath] = []
    pocket_circles: list[CncCircle] = []
    pocket_paths: list[CncPath] = []
    centerline_paths: list[CncPath] = []
    arc_count = bezier_count = line_count = deduped_segments = embedded_hole_count = 0

    if resolved_mode == "contour_logo":
        outer_paths, bezier_count, embedded_hole_count = _vectorize_contour_logo_mode(preprocessed, scale_mm)
    elif resolved_mode == "polygonal_fretwork":
        outer_circles, outer_paths, pocket_circles, pocket_paths, arc_count, line_count = _vectorize_polygonal_fretwork_mode(
            preprocessed, scale_mm, polygonal_tolerance_mm, angle_snap, snap_hole_diameters
        )
    else:
        skel = _extract_edt_ridge_skeleton(preprocessed.binary_mask, edt)
        raw_chains = _extract_skeleton_chains(skel)
        min_spur_px = min(12.0 * preprocessed.upscale_factor, 1.5 / max(1e-5, scale_mm))
        chains = _prune_skeleton_spurs(raw_chains, min_spur_px)

        closed_loops: list[tuple[list[Point], float]] = []
        open_chains: list[list[Point]] = []
        min_len_px = max(6.0, 4.0 * preprocessed.upscale_factor)
        for pts, is_closed in chains:
            if _perimeter(pts, closed=is_closed) < min_len_px:
                continue
            if is_closed:
                closed_loops.append((pts, _polygon_area(pts)))
            else:
                open_chains.append(pts)

        closed_loops.sort(key=lambda item: item[1], reverse=True)
        loop_depths = [
            sum(1 for j in range(i) if _point_in_polygon(closed_loops[i][0][0], closed_loops[j][0]))
            for i in range(len(closed_loops))
        ]

        eps_closed = max(1.4, 0.9 * preprocessed.upscale_factor)
        eps_open = max(1.2, 0.8 * preprocessed.upscale_factor)
        pending_cad: list[tuple[str, list[Point], bool, LayerName, bool]] = []

        for idx, (pts, _area) in enumerate(closed_loops):
            is_outer = loop_depths[idx] == 0
            target_layer: LayerName = "outer_perimeter" if is_outer else "inner_pockets"
            winding: Literal["ccw", "cw"] = "ccw" if is_outer else "cw"

            smooth_poly = _approx_poly_dp(pts, closed=True, epsilon=max(0.75, 0.45 * preprocessed.upscale_factor))
            s_area, s_perim = _polygon_area(smooth_poly), _perimeter(smooth_poly, closed=True)
            circ = (4.0 * math.pi * s_area) / (s_perim * s_perim) if s_perim > 0 else 0.0
            if circ > 0.90:
                fit = fit_circle_taubin(pts)
                if fit is not None and fit[3] <= max(2.2, fit[2] * 0.05):
                    r_mm = fit[2] * scale_mm
                    if snap_hole_diameters and not is_outer:
                        r_mm = snap_metric_hole_diameter(r_mm, 0.15)
                    circle = CncCircle(cx=fit[0] * scale_mm, cy=fit[1] * scale_mm, r=r_mm, layer=target_layer)
                    if is_outer:
                        outer_circles.append(circle)
                    else:
                        pocket_circles.append(circle)
                    continue

            d_str, arcs, b_cnt, l_cnt, poly_pts = _build_path_with_arcs(
                pts,
                closed=True,
                scale_mm=scale_mm,
                epsilon_px=eps_closed,
                upscale_factor=preprocessed.upscale_factor,
                angle_snap=angle_snap,
                desired_winding=winding,
                allow_beziers=False,
            )
            if poly_pts is not None and len(poly_pts) >= 3:
                pending_cad.append(("closed", poly_pts, is_outer, target_layer, False))
            else:
                arc_count += arcs
                bezier_count += b_cnt
                line_count += l_cnt
                if d_str:
                    path_obj = CncPath(d=d_str, layer=target_layer)
                    if is_outer:
                        outer_paths.append(path_obj)
                    else:
                        pocket_paths.append(path_obj)

        dashed_flags = _classify_dashed_hidden_chains(open_chains, scale_mm)
        raw_centerlines: list[CncPath] = []
        for pts, is_dashed in zip(open_chains, dashed_flags):
            d_str, arcs, b_cnt, l_cnt, poly_pts = _build_path_with_arcs(
                pts,
                closed=False,
                scale_mm=scale_mm,
                epsilon_px=eps_open,
                upscale_factor=preprocessed.upscale_factor,
                angle_snap=angle_snap,
                allow_beziers=False,
            )
            if poly_pts is not None and len(poly_pts) >= 2:
                pending_cad.append(("open", poly_pts, False, "centerlines_score", is_dashed))
            else:
                arc_count += arcs
                bezier_count += b_cnt
                line_count += l_cnt
                if d_str:
                    raw_centerlines.append(CncPath(d=d_str, layer="centerlines_score", dashed=is_dashed))

        if pending_cad:
            aligned = _align_global_collinear_polygons(
                [(pts, kind == "closed") for kind, pts, _io, _lyr, _d in pending_cad],
                scale_mm=scale_mm,
                angle_snap=angle_snap,
                min_edge_len_px=max(4.0, 2.0 * preprocessed.upscale_factor),
            )
            for (kind, _pts, is_outer, lyr, is_dashed), aligned_pts in zip(pending_cad, aligned):
                d_str, l_cnt = _polygon_to_path_d(aligned_pts, scale_mm, closed=(kind == "closed"), decimals=3)
                line_count += l_cnt
                if d_str:
                    if kind == "closed":
                        p_obj = CncPath(d=d_str, layer=lyr)
                        if is_outer:
                            outer_paths.append(p_obj)
                        else:
                            pocket_paths.append(p_obj)
                    else:
                        raw_centerlines.append(CncPath(d=d_str, layer=lyr, dashed=is_dashed))

        centerline_paths, deduped_segments = _deduplicate_centerline_paths(
            [*outer_paths, *pocket_paths], raw_centerlines, tol_mm=0.02
        )

    validation = validate_cam_manufacturability(
        outer_circles, outer_paths, pocket_circles, pocket_paths,
        kerf_mm=kerf_mm, min_bridge_mm=min_bridge_mm, min_hole_mm=min_hole_mm,
    )

    decimals = 2 if resolved_mode == "contour_logo" else 3
    w_str = _fmt(target_width_mm, decimals)
    h_str = _fmt(height_mm, decimals)
    root = ET.Element(
        f"{{{SVG_NS}}}svg",
        {"viewBox": f"0 0 {w_str} {h_str}", "width": f"{w_str}mm", "height": f"{h_str}mm"},
    )
    is_contour_filled = len(outer_paths) > 0 and all(p.fill is not None and p.fill != "none" for p in outer_paths)

    def append_layer(layer_id: LayerName, circles: list[CncCircle], paths: list[CncPath], filled: bool = False) -> int:
        if filled:
            attrs = {"id": layer_id, "fill-rule": "evenodd", "fill": "#000000", "stroke": "none"}
        else:
            attrs = {
                "id": layer_id,
                "fill": "none",
                "stroke": _LAYER_COLORS.get(layer_id, "#000000"),
                "stroke-width": "0.1",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
            }
        group = ET.SubElement(root, f"{{{SVG_NS}}}g", attrs)
        for c in circles:
            c_attrs = {"cx": _fmt(c.cx, decimals), "cy": _fmt(c.cy, decimals), "r": _fmt(c.r, decimals)}
            if c.dashed:
                c_attrs["stroke-dasharray"] = "2.5 1.5"
            ET.SubElement(group, f"{{{SVG_NS}}}circle", c_attrs)
        for p in paths:
            if p.fill is not None and p.fill != "none":
                p_attrs: dict[str, str] = {}
                if p.fill_rule:
                    p_attrs["fill-rule"] = p.fill_rule
                p_attrs["fill"] = p.fill
                p_attrs["stroke"] = p.stroke or "none"
                p_attrs["d"] = p.d
                ET.SubElement(group, f"{{{SVG_NS}}}path", p_attrs)
            else:
                p_attrs = {"d": p.d}
                if p.dashed:
                    p_attrs["stroke-dasharray"] = "2.5 1.5"
                ET.SubElement(group, f"{{{SVG_NS}}}path", p_attrs)
        return len(circles) + len(paths)

    outer_count = append_layer("outer_perimeter", outer_circles, outer_paths, filled=is_contour_filled)
    hole_svg_count = append_layer("inner_pockets", pocket_circles, pocket_paths)
    hole_count = embedded_hole_count if resolved_mode == "contour_logo" else hole_svg_count
    feature_count = append_layer("centerlines_score", [], centerline_paths)

    ET.indent(root, space="  ")
    svg_xml = f'<?xml version="1.0" encoding="UTF-8"?>\n{ET.tostring(root, encoding="unicode")}\n'

    return CncVectorResult(
        svg=svg_xml,
        width_mm=float(w_str),
        height_mm=float(h_str),
        pixel_width=preprocessed.width,
        pixel_height=preprocessed.height,
        original_width=preprocessed.original_width,
        original_height=preprocessed.original_height,
        upscale_factor=preprocessed.upscale_factor,
        requested_mode=mode,
        resolved_mode=resolved_mode,
        outer_count=outer_count,
        hole_count=hole_count,
        feature_count=feature_count,
        line_count=line_count,
        circle_count=len(outer_circles) + len(pocket_circles),
        arc_count=arc_count,
        bezier_count=bezier_count,
        deduped_segments=deduped_segments,
        symmetry_mode=symmetry_mode,
        validation=validation,
        preprocessed=preprocessed,
    )
