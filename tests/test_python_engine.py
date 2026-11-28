"""Unit tests for CNC CAD/CAM EDT ridge extraction, Taubin/metric snap, CAM validation, and DXF export."""

from __future__ import annotations

import math
import sys
import types
import unittest
import xml.etree.ElementTree as ET


def _install_c_ext_stubs_if_missing() -> None:
    """Provide minimal stdlib fallbacks when C-extensions aren't installed."""
    for mod_name in (
        "cv2",
        "numpy",
        "scipy",
        "scipy.ndimage",
        "skimage",
        "skimage.measure",
        "PIL",
        "PIL.Image",
        "PIL.ImageOps",
    ):
        if mod_name in sys.modules:
            continue
        try:
            __import__(mod_name)
        except ImportError:
            stub = types.ModuleType(mod_name)
            if mod_name == "numpy":
                class _FakeCoords:
                    def __init__(self, vals: list[int]) -> None:
                        self._vals = vals

                    def __len__(self) -> int:
                        return len(self._vals)

                    def tolist(self) -> list[int]:
                        return list(self._vals)

                class _FakeArray:
                    def __init__(self, rows: list[list[int]]) -> None:
                        self._rows = rows
                        self.shape = (len(rows), len(rows[0]) if rows else 0)

                def _where(cond):  # type: ignore[no-untyped-def]
                    ys: list[int] = []
                    xs: list[int] = []
                    for y, row in enumerate(cond._rows):
                        for x, v in enumerate(row):
                            if v:
                                ys.append(y)
                                xs.append(x)
                    return _FakeCoords(ys), _FakeCoords(xs)

                class _FakeReshaped:
                    def __init__(self, pts: list[list[list[float]]]) -> None:
                        self._pts = pts

                    def __iter__(self):  # type: ignore[no-untyped-def]
                        return iter(self._pts)

                    def __len__(self) -> int:
                        return len(self._pts)

                class _FakePointsArray:
                    def __init__(self, pts: list[tuple[float, float]]) -> None:
                        self._pts = pts

                    def reshape(self, _shape):  # type: ignore[no-untyped-def]
                        return _FakeReshaped([[[float(p[0]), float(p[1])]] for p in self._pts])

                stub.ndarray = _FakeArray  # type: ignore[attr-defined]
                stub.uint8 = int  # type: ignore[attr-defined]
                stub.float32 = float  # type: ignore[attr-defined]
                stub.float64 = float  # type: ignore[attr-defined]
                stub.where = _where  # type: ignore[attr-defined]
                stub.asarray = lambda data, dtype=None: _FakePointsArray(list(data))  # type: ignore[attr-defined]
            elif mod_name == "cv2":
                def _fallback_approx(contour, epsilon, closed):  # type: ignore[no-untyped-def]
                    pts = [(float(p[0][0]), float(p[0][1])) for p in contour]
                    if len(pts) <= 2:
                        return [[[p[0], p[1]]] for p in pts]
                    if closed:
                        n = len(pts)
                        best_d = -1.0
                        split_a, split_b = 0, n // 2
                        for i in range(n):
                            opp = (i + n // 2) % n
                            d = math.hypot(pts[opp][0] - pts[i][0], pts[opp][1] - pts[i][1])
                            if d > best_d:
                                best_d, split_a, split_b = d, i, opp
                        rotated = pts[split_a:] + pts[:split_a]
                        b_idx = (split_b - split_a) % n
                        half1 = _fallback_approx([[[p[0], p[1]]] for p in rotated[: b_idx + 1]], epsilon, False)
                        half2 = _fallback_approx([[[p[0], p[1]]] for p in (rotated[b_idx:] + [rotated[0]])], epsilon, False)
                        combined = half1[:-1] + half2[:-1]
                        return combined if len(combined) >= 3 else [[[p[0], p[1]]] for p in pts[:3]]
                    first, last = pts[0], pts[-1]
                    dx, dy = last[0] - first[0], last[1] - first[1]
                    l2 = dx * dx + dy * dy
                    best_i, best_d = 0, -1.0
                    for i in range(1, len(pts) - 1):
                        d = (
                            math.hypot(pts[i][0] - first[0], pts[i][1] - first[1])
                            if l2 < 1e-8
                            else abs(dy * pts[i][0] - dx * pts[i][1] + last[0] * first[1] - last[1] * first[0]) / math.sqrt(l2)
                        )
                        if d > best_d:
                            best_d, best_i = d, i
                    if best_d > epsilon:
                        left = _fallback_approx([[[p[0], p[1]]] for p in pts[: best_i + 1]], epsilon, False)
                        right = _fallback_approx([[[p[0], p[1]]] for p in pts[best_i:]], epsilon, False)
                        return left[:-1] + right
                    return [[[first[0], first[1]]], [[last[0], last[1]]]]

                stub.approxPolyDP = _fallback_approx  # type: ignore[attr-defined]
                stub.CC_STAT_LEFT = 0  # type: ignore[attr-defined]
                stub.CC_STAT_TOP = 1  # type: ignore[attr-defined]
                stub.CC_STAT_WIDTH = 2  # type: ignore[attr-defined]
                stub.CC_STAT_HEIGHT = 3  # type: ignore[attr-defined]
                stub.CC_STAT_AREA = 4  # type: ignore[attr-defined]
                stub.connectedComponentsWithStats = lambda m, connectivity=8: (1, m, [[0, 0, 0, 0, 0]], [[0.0, 0.0]])  # type: ignore[attr-defined]
            elif mod_name == "scipy":
                stub.ndimage = types.ModuleType("scipy.ndimage")  # type: ignore[attr-defined]
            elif mod_name == "scipy.ndimage":
                stub.distance_transform_edt = lambda m: m  # type: ignore[attr-defined]
            elif mod_name == "skimage":
                stub.measure = types.ModuleType("skimage.measure")  # type: ignore[attr-defined]
            elif mod_name == "skimage.measure":
                stub.find_contours = lambda m, level=0.5: []  # type: ignore[attr-defined]
            elif mod_name == "PIL":
                stub.Image = types.ModuleType("PIL.Image")  # type: ignore[attr-defined]
                stub.ImageOps = types.ModuleType("PIL.ImageOps")  # type: ignore[attr-defined]
            elif mod_name == "PIL.Image":
                stub.Image = type("Image", (), {})  # type: ignore[attr-defined]
            sys.modules[mod_name] = stub


_install_c_ext_stubs_if_missing()

import numpy as np  # noqa: E402
from preprocessor import compute_auto_min_area_px2  # noqa: E402
from vectorizer import (  # noqa: E402
    SVG_NS,
    CncCircle,
    CncPath,
    _align_global_collinear_polygons,
    _enforce_slot_arc_tangency,
    _ensure_winding_order,
    _extract_skeleton_chains,
    _find_sharp_corners,
    _fit_closed_contour_hybrid,
    _fit_contour_segment,
    _fmt,
    _is_smooth_circular_arc,
    _signed_polygon_area,
    _snap_orthogonal_45,
    detect_engine_mode,
    export_dxf,
    fit_circle_taubin,
    snap_metric_hole_diameter,
    validate_cam_manufacturability,
    vectorize_cnc,
)


class _MaskWrapper:
    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = rows
        self.shape = (len(rows), len(rows[0]))

    def __gt__(self, other: int) -> "_MaskWrapper":
        return _MaskWrapper([[1 if v > other else 0 for v in r] for r in self._rows])


class TestCncUpgrades(unittest.TestCase):
    def test_fmt_and_orthogonal_snap(self) -> None:
        self.assertEqual(_fmt(-0.0001), "0")
        snapped = _snap_orthogonal_45([(0.0, 0.0), (100.0, 2.0), (100.5, 90.0)], closed=False)
        self.assertAlmostEqual(snapped[1][1], 0.0, places=4)
        self.assertAlmostEqual(snapped[2][0], snapped[1][0], places=4)

    def test_arc_gate_rejects_short_segments_under_24px(self) -> None:
        short_arc = [
            (50.0 + 14.0 * math.cos(t), 50.0 + 14.0 * math.sin(t))
            for t in [i * 0.1 for i in range(14)]
        ]
        self.assertFalse(_is_smooth_circular_arc(short_arc, 50.0, 50.0, 14.0, 40.0, True))

    def test_slot_arc_tangency_matches_parallel_wall_radius(self) -> None:
        in_seg = [(100.0, 40.0), (200.0, 40.0)]
        out_seg = [(200.0, 100.0), (100.0, 100.0)]
        p_s, p_e, r_tan = _enforce_slot_arc_tangency(
            in_seg, out_seg, (200.0, 40.0), (200.0, 100.0), 34.5
        )
        self.assertAlmostEqual(r_tan, 30.0, places=4)
        self.assertAlmostEqual(math.hypot(p_e[0] - p_s[0], p_e[1] - p_s[1]), 60.0, places=4)

    def test_find_sharp_corners_splits_at_over_38_degrees(self) -> None:
        pts = (
            [(10.0, float(y)) for y in range(20, 100, 4)]
            + [(float(x), 100.0) for x in range(14, 50, 4)]
            + [(50.0 + 40.0 * math.cos(t), 60.0 + 40.0 * math.sin(t)) for t in [math.pi / 2 - i * 0.15 for i in range(1, 21)]]
            + [(float(x), 20.0) for x in range(46, 10, -4)]
        )
        corners = _find_sharp_corners(pts, angle_threshold_deg=38.0)
        self.assertGreaterEqual(len(corners), 2)

    def test_fit_contour_segment_emits_L_for_straight_and_C_for_curve(self) -> None:
        straight = [(0.0, float(y)) for y in range(0, 60, 5)]
        res_line = _fit_contour_segment(straight)
        self.assertEqual(len(res_line), 1)
        self.assertEqual(res_line[0][0], "L")

        curve = [(40.0 * math.cos(t), 40.0 * math.sin(t)) for t in [i * 0.08 for i in range(20)]]
        res_curve = _fit_contour_segment(curve)
        self.assertGreaterEqual(len(res_curve), 1)
        self.assertEqual(res_curve[0][0], "C")

    def test_extract_skeleton_chains_closed_rect(self) -> None:
        grid = [[0 for _ in range(8)] for _ in range(8)]
        for x in range(1, 7):
            grid[1][x] = 1
            grid[6][x] = 1
        for y in range(1, 7):
            grid[y][1] = 1
            grid[y][6] = 1
        arr = np.array(grid) if hasattr(np, "array") else _MaskWrapper(grid)
        chains = _extract_skeleton_chains(arr)  # type: ignore[arg-type]
        self.assertEqual(len(chains), 1)
        self.assertTrue(chains[0][1])

    def test_vectorize_cnc_rejects_non_positive_width(self) -> None:
        with self.assertRaises(ValueError):
            vectorize_cnc(b"fake", target_width_mm=-5.0)

    def test_svg_namespace_clean(self) -> None:
        root = ET.Element(f"{{{SVG_NS}}}svg", {"width": "100mm", "height": "50mm", "viewBox": "0 0 100 50"})
        xml = ET.tostring(root, encoding="unicode")
        self.assertIn('width="100mm"', xml)

    def test_hybrid_contour_merges_collinear_edges_and_snaps_tilted_rect(self) -> None:
        tilt = math.tan(math.radians(0.3))
        rect_pts = (
            [(100.0 + (i / 40.0) * 800.0, 100.0 + (i / 40.0) * 800.0 * tilt) for i in range(40)]
            + [(900.0 - (i / 30.0) * 400.0 * tilt, 104.0 + (i / 30.0) * 400.0) for i in range(30)]
            + [(898.0 - (i / 40.0) * 800.0, 504.0 - (i / 40.0) * 800.0 * tilt) for i in range(40)]
            + [(98.0 + (i / 30.0) * 400.0 * tilt, 500.0 - (i / 30.0) * 400.0) for i in range(30)]
        )
        d_str, b_cnt = _fit_closed_contour_hybrid(rect_pts, scale_mm=0.1)
        self.assertEqual(b_cnt, 0)
        self.assertNotIn("C", d_str)
        hv_count = sum(1 for ch in d_str if ch in ("H", "V", "L"))
        self.assertGreaterEqual(hv_count, 3)
        self.assertLessEqual(hv_count, 4)

    def test_hybrid_contour_preserves_smooth_circle_beziers(self) -> None:
        circle_pts = [
            (300.0 + 200.0 * math.cos(2.0 * math.pi * i / 120.0), 300.0 + 200.0 * math.sin(2.0 * math.pi * i / 120.0))
            for i in range(120)
        ]
        d_str, b_cnt = _fit_closed_contour_hybrid(circle_pts, scale_mm=0.1)
        self.assertGreaterEqual(b_cnt, 2)
        self.assertIn("C", d_str)

    def test_taubin_metric_snap_winding_validator_and_dxf_export(self) -> None:
        arc = [(50.0 + 25.0 * math.cos(i * 0.1), 50.0 + 25.0 * math.sin(i * 0.1)) for i in range(16)]
        fit = fit_circle_taubin(arc)
        self.assertIsNotNone(fit)
        assert fit is not None
        self.assertAlmostEqual(fit[2], 25.0, places=2)
        self.assertAlmostEqual(snap_metric_hole_diameter(2.95, 0.15), 3.0, places=4)

        ccw = _ensure_winding_order([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], "ccw")
        self.assertLess(_signed_polygon_area(ccw), 0.0)

        cam = validate_cam_manufacturability(
            [], [CncPath(d="M0 0H100V100H0Z", layer="outer_perimeter")],
            [CncCircle(cx=20.0, cy=20.0, r=0.35, layer="inner_pockets")],
            [CncPath(d="M10 40H30V60H10Z", layer="inner_pockets"), CncPath(d="M30.5 40H50V60H30.5Z", layer="inner_pockets")],
            kerf_mm=0.2, min_bridge_mm=1.0, min_hole_mm=0.8,
        )
        self.assertEqual(cam.sub_kerf_hole_count, 1)
        self.assertGreaterEqual(cam.thin_bridge_count, 1)

        sample_svg = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50" width="100mm" height="50mm">'
            '<g id="outer_perimeter"><path d="M5 5H95V45H5Z" /></g>'
            '<g id="inner_pockets"><circle cx="25" cy="25" r="5" /></g>'
            '<g id="centerlines_score"><path d="M10 25H90" /></g>'
            '</svg>'
        )
        dxf_text = export_dxf(sample_svg).decode("ascii")
        self.assertIn("OUTER_CUT", dxf_text)
        self.assertIn("INNER_POCKET", dxf_text)
        self.assertIn("ETCH_SCORE", dxf_text)
        self.assertIn("CIRCLE", dxf_text)

    def test_global_collinear_alignment_and_auto_mode_rules(self) -> None:
        aligned = _align_global_collinear_polygons(
            [
                ([(100.0, 100.0), (300.0, 100.4), (300.3, 200.0), (100.1, 199.7)], True),
                ([(400.0, 100.6), (600.0, 100.2), (599.8, 200.1), (400.2, 199.9)], True),
            ],
            scale_mm=0.1,
            angle_snap=True,
        )
        self.assertAlmostEqual(aligned[0][0][1], aligned[0][1][1], places=5)
        self.assertAlmostEqual(aligned[1][0][1], aligned[1][1][1], places=5)
        self.assertAlmostEqual(aligned[0][0][1], aligned[1][0][1], places=5)
        self.assertAlmostEqual(aligned[0][1][0], aligned[0][2][0], places=5)

        self.assertGreaterEqual(compute_auto_min_area_px2(900, 520), 4)
        if hasattr(np, "zeros"):
            mask = np.zeros((40, 40), dtype=np.uint8)
            mask[5:35, 5:35] = 1
            edt = np.ones((40, 40), dtype=np.float32) * 3.0
            self.assertEqual(
                detect_engine_mode(mask, edt, distinct_color_count=3),
                "contour_logo",
            )
            self.assertEqual(
                detect_engine_mode(mask, edt, distinct_color_count=1),
                "polygonal_fretwork",
            )


if __name__ == "__main__":
    unittest.main()
