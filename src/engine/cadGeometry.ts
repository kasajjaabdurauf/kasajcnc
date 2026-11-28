import { formatCoord } from './svgPostprocess';
import { CncCircle, CncLayerName, CncPath, Point, SymmetryMode } from './types';

export const STANDARD_METRIC_DIAMETERS_MM: readonly number[] = [
  1, 1.5, 2, 2.5, 3, 3.2, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10,
  11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 25, 28, 30, 32, 35, 36, 40, 45, 50,
];

const CAD_SNAP_ANGLES_DEG: readonly number[] = [
  -180, -157.5, -150, -135, -120, -112.5, -90, -67.5, -60, -45, -30, -22.5,
  0, 22.5, 30, 45, 60, 67.5, 90, 112.5, 120, 135, 150, 157.5, 180,
];

export function signedPolygonArea(pts: Point[]): number {
  if (pts.length < 3) return 0;
  let area = 0;
  for (let i = 0; i < pts.length; i++) {
    const p1 = pts[i];
    const p2 = pts[(i + 1) % pts.length];
    area += p1.x * p2.y - p2.x * p1.y;
  }
  return area * 0.5;
}

/**
 * Enforces deterministic SVG winding order:
 * - `'ccw'` (screen counter-clockwise in SVG Y-down coords -> signedArea < 0) for outer_perimeter
 * - `'cw'`  (screen clockwise in SVG Y-down coords -> signedArea > 0) for inner_pockets
 */
export function ensureWindingOrder(pts: Point[], desired: 'ccw' | 'cw'): Point[] {
  if (pts.length < 3) return pts;
  const s = signedPolygonArea(pts);
  if (Math.abs(s) < 1e-9) return pts;
  const isCcw = s < 0;
  if ((desired === 'ccw' && !isCcw) || (desired === 'cw' && isCcw)) {
    return [...pts].reverse();
  }
  return pts;
}

/**
 * Taubin algebraic circle fit (more accurate and bias-free than Kasa on partial arcs).
 */
export function fitCircleTaubin(
  pts: Point[],
): { cx: number; cy: number; r: number; maxError: number; rmsError: number } | null {
  const n = pts.length;
  if (n < 6) return null;

  let meanX = 0;
  let meanY = 0;
  for (let i = 0; i < n; i++) {
    meanX += pts[i].x;
    meanY += pts[i].y;
  }
  meanX /= n;
  meanY /= n;

  let Mxx = 0;
  let Myy = 0;
  let Mxy = 0;
  let Mxz = 0;
  let Myz = 0;
  let Mzz = 0;

  for (let i = 0; i < n; i++) {
    const xi = pts[i].x - meanX;
    const yi = pts[i].y - meanY;
    const zi = xi * xi + yi * yi;
    Mxy += xi * yi;
    Mxx += xi * xi;
    Myy += yi * yi;
    Mxz += xi * zi;
    Myz += yi * zi;
    Mzz += zi * zi;
  }

  Mxx /= n;
  Myy /= n;
  Mxy /= n;
  Mxz /= n;
  Myz /= n;
  Mzz /= n;

  const Mz = Mxx + Myy;
  const Cov_xy = Mxx * Myy - Mxy * Mxy;
  const Var_z = Mzz - Mz * Mz;
  const A3 = 4 * Mz;
  const A2 = -3 * Mz * Mz - Mzz;
  const A1 = Var_z * Mz + 4 * Cov_xy * Mz - Mxz * Mxz - Myz * Myz;
  const A0 = Mxz * (Mxz * Myy - Myz * Mxy) + Myz * (Myz * Mxx - Mxz * Mxy) - Var_z * Cov_xy;
  const A22 = A2 + A2;
  const A33 = A3 + A3 + A3;

  let xNew = 0;
  let yNew = A0;
  for (let iter = 0; iter < 99; iter++) {
    const yOld = yNew;
    const Dy = A1 + xNew * (A22 + A33 * xNew);
    if (Math.abs(Dy) < 1e-14) break;
    xNew = xNew - yOld / Dy;
    yNew = A0 + xNew * (A1 + xNew * (A2 + xNew * A3));
    if (Math.abs(yNew - yOld) < 1e-12) break;
  }

  const DET = xNew * xNew - xNew * Mz + Cov_xy;
  if (Math.abs(DET) < 1e-12) return null;

  const ucx = (Mxz * (Myy - xNew) - Myz * Mxy) / (2 * DET);
  const ucy = (Myz * (Mxx - xNew) - Mxz * Mxy) / (2 * DET);
  const radSq = ucx * ucx + ucy * ucy + Mz - xNew - xNew;
  if (!(radSq > 0)) return null;

  const r = Math.sqrt(radSq);
  const cx = ucx + meanX;
  const cy = ucy + meanY;

  let maxError = 0;
  let sumSqErr = 0;
  for (let i = 0; i < n; i++) {
    const err = Math.abs(Math.hypot(pts[i].x - cx, pts[i].y - cy) - r);
    if (err > maxError) maxError = err;
    sumSqErr += err * err;
  }
  return { cx, cy, r, maxError, rmsError: Math.sqrt(sumSqErr / n) };
}

/**
 * Snap circular bore diameters within ±toleranceMm (default 0.15mm) to standard metric sizes.
 */
export function snapMetricHoleDiameter(
  radiusMm: number,
  toleranceMm = 0.15,
): { radiusMm: number; snappedDiameterMm: number | null } {
  const diam = radiusMm * 2;
  let bestStd: number | null = null;
  let bestDiff = toleranceMm;
  for (const stdDiam of STANDARD_METRIC_DIAMETERS_MM) {
    const diff = Math.abs(diam - stdDiam);
    if (diff <= bestDiff) {
      bestDiff = diff;
      bestStd = stdDiam;
    }
  }
  if (bestStd !== null) {
    return { radiusMm: bestStd * 0.5, snappedDiameterMm: bestStd };
  }
  return { radiusMm, snappedDiameterMm: null };
}

function perpDist(pt: Point, a: Point, b: Point): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-8) return Math.hypot(pt.x - a.x, pt.y - a.y);
  return Math.abs(dy * pt.x - dx * pt.y + b.x * a.y - b.y * a.x) / Math.sqrt(lenSq);
}

/**
 * Merges consecutive segments whose turning angle is < maxAngleDeg (default 2.0°)
 * and whose chord deviation stays within maxDevPx.
 */
export function mergeCollinearSegments(
  pts: Point[],
  closed: boolean,
  maxAngleDeg = 2.0,
  maxDevPx = 0.85,
): Point[] {
  if (pts.length < 3) return pts;
  const out = pts.map((p) => ({ x: p.x, y: p.y }));
  let changed = true;

  while (changed && out.length >= (closed ? 4 : 3)) {
    changed = false;
    const n = out.length;
    const startIdx = closed ? 0 : 1;
    const endIdx = closed ? n : n - 1;
    for (let i = startIdx; i < endIdx; i++) {
      if (out.length < (closed ? 4 : 3)) break;
      const a = out[(i - 1 + n) % n];
      const b = out[i];
      const c = out[(i + 1) % n];
      const v1x = b.x - a.x;
      const v1y = b.y - a.y;
      const v2x = c.x - b.x;
      const v2y = c.y - b.y;
      const l1 = Math.hypot(v1x, v1y);
      const l2 = Math.hypot(v2x, v2y);
      if (l1 < 1e-5 || l2 < 1e-5) {
        out.splice(i, 1);
        changed = true;
        break;
      }
      const cosT = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (l1 * l2)));
      const turnDeg = (Math.acos(cosT) * 180) / Math.PI;
      if (turnDeg < maxAngleDeg && perpDist(b, a, c) <= maxDevPx) {
        out.splice(i, 1);
        changed = true;
        break;
      }
    }
  }
  return out;
}

/**
 * Collapses tiny corner bevel chords (<= maxBevelLenPx) sandwiched between two longer
 * edges meeting at a sharp corner (>= 20 deg) to their exact line intersection.
 */
export function collapseCornerBevels(
  pts: Point[],
  closed: boolean,
  maxBevelLenPx: number,
  minNeighborLenPx: number,
): Point[] {
  if (pts.length < (closed ? 4 : 4)) return pts;
  const out = pts.map((p) => ({ x: p.x, y: p.y }));
  let changed = true;

  const lineIntersect = (a1: Point, a2: Point, b1: Point, b2: Point): Point | null => {
    const d1x = a2.x - a1.x;
    const d1y = a2.y - a1.y;
    const d2x = b2.x - b1.x;
    const d2y = b2.y - b1.y;
    const det = d1x * d2y - d1y * d2x;
    if (Math.abs(det) < 1e-6) return null;
    const rx = b1.x - a1.x;
    const ry = b1.y - a1.y;
    const t = (rx * d2y - ry * d2x) / det;
    return { x: a1.x + t * d1x, y: a1.y + t * d1y };
  };

  while (changed && out.length >= (closed ? 4 : 4)) {
    changed = false;
    const n = out.length;
    const startIdx = closed ? 0 : 1;
    const endIdx = closed ? n : n - 2;
    for (let i = startIdx; i < endIdx; i++) {
      const iPrev = (i - 1 + n) % n;
      const iNext = (i + 1) % n;
      const iNext2 = (i + 2) % n;
      if (!closed && (iPrev < 0 || iNext2 >= n)) continue;

      const pPrev = out[iPrev];
      const p0 = out[i];
      const p1 = out[iNext];
      const pNext2 = out[iNext2];

      const bevLen = Math.hypot(p1.x - p0.x, p1.y - p0.y);
      if (bevLen > maxBevelLenPx) continue;
      const len1 = Math.hypot(p0.x - pPrev.x, p0.y - pPrev.y);
      const len2 = Math.hypot(pNext2.x - p1.x, pNext2.y - p1.y);
      if (len1 < minNeighborLenPx || len2 < minNeighborLenPx) continue;

      const v1x = (p0.x - pPrev.x) / len1;
      const v1y = (p0.y - pPrev.y) / len1;
      const v2x = (pNext2.x - p1.x) / len2;
      const v2y = (pNext2.y - p1.y) / len2;
      const dot = Math.max(-1, Math.min(1, v1x * v2x + v1y * v2y));
      const turnDeg = (Math.acos(dot) * 180) / Math.PI;
      if (turnDeg < 22 || turnDeg > 155) continue;

      const inter = lineIntersect(pPrev, p0, p1, pNext2);
      if (!inter) continue;
      if (
        Math.hypot(inter.x - p0.x, inter.y - p0.y) <= maxBevelLenPx * 1.6 &&
        Math.hypot(inter.x - p1.x, inter.y - p1.y) <= maxBevelLenPx * 1.6
      ) {
        out[i] = inter;
        out.splice(iNext, 1);
        changed = true;
        break;
      }
    }
  }
  return out;
}

/**
 * Snaps polygon/polyline edge angles within ±tolDeg (default ±1.5°) to standard CAD/isometric angles:
 * 0°, 22.5°, 30°, 45°, 60°, 67.5°, 90° (+ reflections), then intersects adjacent snapped rays
 * so closed corners remain crisp and leak-free.
 */
export function snapCadAngles(
  pts: Point[],
  closed: boolean,
  tolDeg = 1.5,
): Point[] {
  if (pts.length < 2) return pts;
  const n = pts.length;
  const segCount = closed ? n : n - 1;
  const dirs: Point[] = [];
  const mids: Point[] = [];

  for (let i = 0; i < segCount; i++) {
    const p0 = pts[i];
    const p1 = pts[(i + 1) % n];
    const dx = p1.x - p0.x;
    const dy = p1.y - p0.y;
    const len = Math.hypot(dx, dy);
    let angDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
    let bestTarget = angDeg;
    let bestDiff = tolDeg;
    for (const target of CAD_SNAP_ANGLES_DEG) {
      const diff = Math.abs(angDeg - target);
      if (diff <= bestDiff) {
        bestDiff = diff;
        bestTarget = target;
      }
    }
    const rad = (bestTarget * Math.PI) / 180;
    dirs.push(len < 1e-6 ? { x: 1, y: 0 } : { x: Math.cos(rad), y: Math.sin(rad) });
    mids.push({ x: (p0.x + p1.x) * 0.5, y: (p0.y + p1.y) * 0.5 });
  }

  const intersectLines = (m1: Point, d1: Point, m2: Point, d2: Point): Point | null => {
    const det = d1.x * d2.y - d1.y * d2.x;
    if (Math.abs(det) < 1e-4) return null;
    const rx = m2.x - m1.x;
    const ry = m2.y - m1.y;
    const t = (rx * d2.y - ry * d2.x) / det;
    return { x: m1.x + t * d1.x, y: m1.y + t * d1.y };
  };

  const out: Point[] = [];
  for (let i = 0; i < n; i++) {
    if (!closed && i === 0) {
      const d = dirs[0];
      const m = mids[0];
      const len = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) * 0.5;
      out.push({ x: m.x - d.x * len, y: m.y - d.y * len });
      continue;
    }
    if (!closed && i === n - 1) {
      const d = dirs[segCount - 1];
      const m = mids[segCount - 1];
      const len = Math.hypot(pts[n - 1].x - pts[n - 2].x, pts[n - 1].y - pts[n - 2].y) * 0.5;
      out.push({ x: m.x + d.x * len, y: m.y + d.y * len });
      continue;
    }
    const prevIdx = (i - 1 + segCount) % segCount;
    const nextIdx = i % segCount;
    const inter = intersectLines(mids[prevIdx], dirs[prevIdx], mids[nextIdx], dirs[nextIdx]);
    if (inter && Math.hypot(inter.x - pts[i].x, inter.y - pts[i].y) <= 4.0) {
      out.push(inter);
    } else {
      out.push({ x: pts[i].x, y: pts[i].y });
    }
  }
  return out;
}

/**
 * Global Collinear Line Alignment:
 * Clusters segments across the entire drawing whose angular difference < 1.8°
 * and perpendicular offset < 0.12 mm onto shared infinite mathematical lines
 * (ax + by + c = 0, with ±2.0° H/V and optional ±1.5° CAD angle locking), then
 * recomputes corner vertices as exact line-line intersections.
 */
export function alignGlobalCollinearPolygons(
  items: Array<{ pts: Point[]; closed: boolean }>,
  scaleMm: number,
  angleSnap = true,
  minEdgeLenPx = 4.0,
): Point[][] {
  if (items.length === 0) return [];
  const offsetTolPx = Math.max(0.8, 0.12 / Math.max(1e-5, scaleMm));
  const cosMaxDiff = Math.cos((1.8 * Math.PI) / 180);
  const sinMinCross = Math.sin((3.0 * Math.PI) / 180);

  interface LineEq {
    nx: number;
    ny: number;
    c: number;
  }

  interface SegRecord {
    itemIdx: number;
    segIdx: number;
    p0: Point;
    p1: Point;
    mid: Point;
    len: number;
    nx: number;
    ny: number;
    line: LineEq | null;
  }

  const canonicalNormal = (ux: number, uy: number): { nx: number; ny: number } => {
    let nx = -uy;
    let ny = ux;
    if (nx < -1e-6 || (Math.abs(nx) <= 1e-6 && ny < 0)) {
      nx = -nx;
      ny = -ny;
    }
    return { nx, ny };
  };

  const snapDirection = (dx: number, dy: number): { ux: number; uy: number } => {
    const angDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
    // Always lock near-horizontal/vertical within ±2.0°
    let bestTarget = angDeg;
    let bestDiff = Infinity;
    for (const axisDeg of [-180, -90, 0, 90, 180]) {
      const d = Math.abs(angDeg - axisDeg);
      if (d <= 2.0 && d < bestDiff) {
        bestDiff = d;
        bestTarget = axisDeg;
      }
    }
    if (bestDiff > 2.0 && angleSnap) {
      let cadBestDiff = 1.5;
      for (const target of CAD_SNAP_ANGLES_DEG) {
        const d = Math.abs(angDeg - target);
        if (d <= cadBestDiff) {
          cadBestDiff = d;
          bestTarget = target;
        }
      }
    }
    const rad = (bestTarget * Math.PI) / 180;
    return { ux: Math.cos(rad), uy: Math.sin(rad) };
  };

  const allSegs: SegRecord[] = [];
  const itemSegRefs: Array<Array<SegRecord | null>> = items.map((item) => {
    const n = item.pts.length;
    const segCount = item.closed ? n : Math.max(0, n - 1);
    return new Array<SegRecord | null>(segCount).fill(null);
  });

  for (let itemIdx = 0; itemIdx < items.length; itemIdx++) {
    const { pts, closed } = items[itemIdx];
    const n = pts.length;
    const segCount = closed ? n : Math.max(0, n - 1);
    for (let segIdx = 0; segIdx < segCount; segIdx++) {
      const p0 = pts[segIdx];
      const p1 = pts[(segIdx + 1) % n];
      const dx = p1.x - p0.x;
      const dy = p1.y - p0.y;
      const len = Math.hypot(dx, dy);
      if (len < minEdgeLenPx) continue;
      const { ux, uy } = snapDirection(dx, dy);
      const { nx, ny } = canonicalNormal(ux, uy);
      const rec: SegRecord = {
        itemIdx,
        segIdx,
        p0,
        p1,
        mid: { x: (p0.x + p1.x) * 0.5, y: (p0.y + p1.y) * 0.5 },
        len,
        nx,
        ny,
        line: null,
      };
      allSegs.push(rec);
      itemSegRefs[itemIdx][segIdx] = rec;
    }
  }

  const byLen = [...allSegs].sort((a, b) => b.len - a.len);
  for (let sIdx = 0; sIdx < byLen.length; sIdx++) {
    const seed = byLen[sIdx];
    if (seed.line !== null) continue;

    const cluster: SegRecord[] = [seed];
    const seedC = -(seed.nx * seed.mid.x + seed.ny * seed.mid.y);

    for (let j = sIdx + 1; j < byLen.length; j++) {
      const cand = byLen[j];
      if (cand.line !== null) continue;
      const dot = seed.nx * cand.nx + seed.ny * cand.ny;
      if (Math.abs(dot) < cosMaxDiff) continue;
      const midOff = Math.abs(seed.nx * cand.mid.x + seed.ny * cand.mid.y + seedC);
      if (midOff > offsetTolPx) continue;
      const end0Off = Math.abs(seed.nx * cand.p0.x + seed.ny * cand.p0.y + seedC);
      const end1Off = Math.abs(seed.nx * cand.p1.x + seed.ny * cand.p1.y + seedC);
      if (Math.max(end0Off, end1Off) > offsetTolPx * 2.2) continue;
      cluster.push(cand);
    }

    let wSum = 0;
    let nxSum = 0;
    let nySum = 0;
    let mxSum = 0;
    let mySum = 0;
    for (const seg of cluster) {
      const sign = seed.nx * seg.nx + seed.ny * seg.ny >= 0 ? 1 : -1;
      wSum += seg.len;
      nxSum += seg.len * seg.nx * sign;
      nySum += seg.len * seg.ny * sign;
      mxSum += seg.len * seg.mid.x;
      mySum += seg.len * seg.mid.y;
    }
    const nMag = Math.hypot(nxSum, nySum);
    let nxG = nMag > 1e-8 ? nxSum / nMag : seed.nx;
    let nyG = nMag > 1e-8 ? nySum / nMag : seed.ny;
    // Re-snap cluster normal direction to exact H/V or CAD angles
    const { ux: snappedUx, uy: snappedUy } = snapDirection(nyG, -nxG);
    const canonG = canonicalNormal(snappedUx, snappedUy);
    nxG = canonG.nx;
    nyG = canonG.ny;
    const meanMx = mxSum / Math.max(1e-8, wSum);
    const meanMy = mySum / Math.max(1e-8, wSum);
    const lineEq: LineEq = {
      nx: nxG,
      ny: nyG,
      c: -(nxG * meanMx + nyG * meanMy),
    };
    for (const seg of cluster) {
      seg.line = lineEq;
    }
  }

  const maxJump = Math.max(8.0, offsetTolPx * 4.0);
  const projectOntoLine = (pt: Point, eq: LineEq): Point => {
    const signed = eq.nx * pt.x + eq.ny * pt.y + eq.c;
    return { x: pt.x - signed * eq.nx, y: pt.y - signed * eq.ny };
  };

  return items.map((item, itemIdx) => {
    const { pts, closed } = item;
    const n = pts.length;
    if (n < 2) return pts;
    const refs = itemSegRefs[itemIdx];
    const segCount = refs.length;
    const out: Point[] = [];

    for (let i = 0; i < n; i++) {
      const orig = pts[i];
      if (!closed && i === 0) {
        const eq = refs[0]?.line ?? null;
        out.push(eq ? projectOntoLine(orig, eq) : { x: orig.x, y: orig.y });
        continue;
      }
      if (!closed && i === n - 1) {
        const eq = refs[segCount - 1]?.line ?? null;
        out.push(eq ? projectOntoLine(orig, eq) : { x: orig.x, y: orig.y });
        continue;
      }

      const prevEq = refs[(i - 1 + segCount) % segCount]?.line ?? null;
      const nextEq = refs[i % segCount]?.line ?? null;

      if (prevEq && nextEq) {
        const det = prevEq.nx * nextEq.ny - prevEq.ny * nextEq.nx;
        if (Math.abs(det) >= sinMinCross) {
          const ix = (prevEq.ny * nextEq.c - nextEq.ny * prevEq.c) / det;
          const iy = (nextEq.nx * prevEq.c - prevEq.nx * nextEq.c) / det;
          if (Math.hypot(ix - orig.x, iy - orig.y) <= maxJump) {
            out.push({ x: ix, y: iy });
            continue;
          }
        }
        out.push(projectOntoLine(orig, prevEq));
      } else if (prevEq) {
        out.push(projectOntoLine(orig, prevEq));
      } else if (nextEq) {
        out.push(projectOntoLine(orig, nextEq));
      } else {
        out.push({ x: orig.x, y: orig.y });
      }
    }

    const cleaned = mergeCollinearSegments(out, closed, 0.5, 0.25);
    if (closed && cleaned.length >= 3) {
      const origSign = signedPolygonArea(pts);
      if (Math.abs(origSign) > 1e-6) {
        return ensureWindingOrder(cleaned, origSign < 0 ? 'ccw' : 'cw');
      }
    }
    return cleaned;
  });
}

function segmentsProperlyIntersect(a: Point, b: Point, c: Point, d: Point): boolean {
  const ccw = (p1: Point, p2: Point, p3: Point) =>
    (p3.y - p1.y) * (p2.x - p1.x) > (p2.y - p1.y) * (p3.x - p1.x);
  const cross1 = ccw(a, c, d) !== ccw(b, c, d);
  const cross2 = ccw(a, b, c) !== ccw(a, b, d);
  return cross1 && cross2;
}

/**
 * Uncrosses self-intersecting edge crossings (2-opt flip) on closed loops.
 */
export function removeSelfIntersections(pts: Point[]): Point[] {
  const n = pts.length;
  if (n < 4) return pts;
  const out = pts.map((p) => ({ x: p.x, y: p.y }));
  let fixed = true;
  let guard = 0;

  while (fixed && guard < 32) {
    fixed = false;
    guard++;
    for (let i = 0; i < n; i++) {
      const iNext = (i + 1) % n;
      for (let j = i + 2; j < n; j++) {
        const jNext = (j + 1) % n;
        if (jNext === i) continue;
        if (segmentsProperlyIntersect(out[i], out[iNext], out[j], out[jNext])) {
          // Reverse subchain [iNext .. j]
          let l = iNext;
          let r = j;
          while (l < r) {
            const tmp = out[l];
            out[l] = out[r];
            out[r] = tmp;
            l++;
            r--;
          }
          fixed = true;
          break;
        }
      }
      if (fixed) break;
    }
  }
  return out;
}

export interface SkeletonChainItem {
  points: Point[];
  closed: boolean;
}

/**
 * Prunes short open spurs (< minSpurLenPx) connected to higher-degree junctions
 * so skeletonized thin-line logos & CAD corners have zero tiny whisker artifacts.
 */
export function pruneSkeletonSpurs(
  chains: SkeletonChainItem[],
  minSpurLenPx: number,
): SkeletonChainItem[] {
  if (minSpurLenPx <= 0 || chains.length <= 1) return chains;

  const keyOf = (p: Point) => `${Math.round(p.x * 2)}:${Math.round(p.y * 2)}`;
  const degree = new Map<string, number>();
  for (const ch of chains) {
    if (ch.closed || ch.points.length < 2) continue;
    const k0 = keyOf(ch.points[0]);
    const k1 = keyOf(ch.points[ch.points.length - 1]);
    degree.set(k0, (degree.get(k0) ?? 0) + 1);
    degree.set(k1, (degree.get(k1) ?? 0) + 1);
  }

  return chains.filter((ch) => {
    if (ch.closed) return true;
    let len = 0;
    for (let i = 1; i < ch.points.length; i++) {
      len += Math.hypot(ch.points[i].x - ch.points[i - 1].x, ch.points[i].y - ch.points[i - 1].y);
    }
    if (len >= minSpurLenPx) return true;
    const d0 = degree.get(keyOf(ch.points[0])) ?? 1;
    const d1 = degree.get(keyOf(ch.points[ch.points.length - 1])) ?? 1;
    // Prune if attached as a spur (one end is a junction deg>=3 and the other is a free tip deg==1)
    if ((d0 >= 2 && d1 === 1) || (d1 >= 2 && d0 === 1)) {
      return false;
    }
    return true;
  });
}

export interface OpenChainClassified {
  pointsPx: Point[];
  dashed: boolean;
}

/**
 * Identifies collinear sequences of short dashes (e.g., hidden feature lines in orthographic views)
 * and marks them dashed so they serialize into `centerlines_score` with `stroke-dasharray`.
 */
export function classifyDashedHiddenChains(
  openChainsPx: Point[][],
  scaleMm: number,
): OpenChainClassified[] {
  interface DashCand {
    idx: number;
    p0: Point;
    p1: Point;
    midMm: Point;
    ux: number;
    uy: number;
    lenMm: number;
  }

  const cands: DashCand[] = [];
  for (let i = 0; i < openChainsPx.length; i++) {
    const pts = openChainsPx[i];
    if (pts.length < 2) continue;
    const p0 = pts[0];
    const p1 = pts[pts.length - 1];
    let pathLenPx = 0;
    for (let k = 1; k < pts.length; k++) {
      pathLenPx += Math.hypot(pts[k].x - pts[k - 1].x, pts[k].y - pts[k - 1].y);
    }
    const chordPx = Math.hypot(p1.x - p0.x, p1.y - p0.y);
    const lenMm = chordPx * scaleMm;
    if (lenMm >= 0.8 && lenMm <= 12.0 && chordPx >= 0.9 * pathLenPx) {
      cands.push({
        idx: i,
        p0,
        p1,
        midMm: { x: (p0.x + p1.x) * 0.5 * scaleMm, y: (p0.y + p1.y) * 0.5 * scaleMm },
        ux: (p1.x - p0.x) / Math.max(1e-6, chordPx),
        uy: (p1.y - p0.y) / Math.max(1e-6, chordPx),
        lenMm,
      });
    }
  }

  const isDashedIdx = new Set<number>();
  for (let i = 0; i < cands.length; i++) {
    const a = cands[i];
    let collinearNeighbors = 0;
    for (let j = 0; j < cands.length; j++) {
      if (i === j) continue;
      const b = cands[j];
      const dot = Math.abs(a.ux * b.ux + a.uy * b.uy);
      if (dot < 0.996) continue; // ~5 deg
      const dx = b.midMm.x - a.midMm.x;
      const dy = b.midMm.y - a.midMm.y;
      const perpMm = Math.abs(-a.uy * dx + a.ux * dy);
      const alongMm = Math.abs(a.ux * dx + a.uy * dy);
      if (perpMm <= 0.65 && alongMm <= Math.max(a.lenMm, b.lenMm) * 4.5) {
        collinearNeighbors++;
      }
    }
    if (collinearNeighbors >= 1) {
      isDashedIdx.add(a.idx);
    }
  }

  return openChainsPx.map((pts, idx) => ({
    pointsPx: pts,
    dashed: isDashedIdx.has(idx),
  }));
}

export interface SegmentMm {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/**
 * Parses straight segments from SVG path `d` commands in mm space for deduplication.
 */
export function extractLineSegmentsFromD(d: string): SegmentMm[] {
  const tokens = d.match(/[a-zA-Z]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?/g);
  if (!tokens) return [];
  const segs: SegmentMm[] = [];
  let i = 0;
  let cmd = '';
  let cx = 0;
  let cy = 0;
  let sx = 0;
  let sy = 0;

  const nextNum = () => Number(tokens[i++]);
  while (i < tokens.length) {
    const t = tokens[i];
    if (/^[a-zA-Z]$/.test(t)) {
      cmd = t;
      i++;
      if (cmd === 'Z' || cmd === 'z') {
        if (Math.hypot(sx - cx, sy - cy) > 1e-4) {
          segs.push({ x1: cx, y1: cy, x2: sx, y2: sy });
        }
        cx = sx;
        cy = sy;
      }
      continue;
    }
    switch (cmd) {
      case 'M': {
        cx = nextNum();
        cy = nextNum();
        sx = cx;
        sy = cy;
        cmd = 'L';
        break;
      }
      case 'L': {
        const nx = nextNum();
        const ny = nextNum();
        segs.push({ x1: cx, y1: cy, x2: nx, y2: ny });
        cx = nx;
        cy = ny;
        break;
      }
      case 'H': {
        const nx = nextNum();
        segs.push({ x1: cx, y1: cy, x2: nx, y2: cy });
        cx = nx;
        break;
      }
      case 'V': {
        const ny = nextNum();
        segs.push({ x1: cx, y1: cy, x2: cx, y2: ny });
        cy = ny;
        break;
      }
      case 'A': {
        nextNum();
        nextNum();
        nextNum();
        nextNum();
        nextNum();
        cx = nextNum();
        cy = nextNum();
        break;
      }
      case 'C': {
        nextNum();
        nextNum();
        nextNum();
        nextNum();
        cx = nextNum();
        cy = nextNum();
        break;
      }
      default:
        i++;
        break;
    }
  }
  return segs;
}

export function segmentsMatchWithinTol(a: SegmentMm, b: SegmentMm, tolMm = 0.02): boolean {
  const sameDir =
    Math.hypot(a.x1 - b.x1, a.y1 - b.y1) <= tolMm &&
    Math.hypot(a.x2 - b.x2, a.y2 - b.y2) <= tolMm;
  if (sameDir) return true;
  const revDir =
    Math.hypot(a.x1 - b.x2, a.y1 - b.y2) <= tolMm &&
    Math.hypot(a.x2 - b.x1, a.y2 - b.y1) <= tolMm;
  return revDir;
}

/**
 * Deduplicates open centerline/score segments against already-cut perimeter/pocket edges within tolMm (0.02mm).
 */
export function deduplicateCenterlinePaths(
  existingClosedPaths: CncPath[],
  centerlinePaths: CncPath[],
  tolMm = 0.02,
): { paths: CncPath[]; dedupedCount: number } {
  const seenSegs: SegmentMm[] = [];
  for (const p of existingClosedPaths) {
    seenSegs.push(...extractLineSegmentsFromD(p.d));
  }

  const kept: CncPath[] = [];
  let dedupedCount = 0;

  for (const p of centerlinePaths) {
    const segs = extractLineSegmentsFromD(p.d);
    if (segs.length === 1 && !p.d.includes('A') && !p.d.includes('C')) {
      const seg = segs[0];
      const dup = seenSegs.some((s) => segmentsMatchWithinTol(s, seg, tolMm));
      if (dup) {
        dedupedCount++;
        continue;
      }
      seenSegs.push(seg);
    }
    kept.push(p);
  }
  return { paths: kept, dedupedCount };
}

/**
 * Transforms an SVG path string by reflecting across x = widthMm/2 and/or y = heightMm/2
 * (adjusting A sweepFlag parity when an odd number of axis reflections occur).
 */
function mirrorSvgPathD(
  d: string,
  widthMm: number,
  heightMm: number,
  flipX: boolean,
  flipY: boolean,
  decimals: number,
): string {
  const tokens = d.match(/[a-zA-Z]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?/g);
  if (!tokens) return d;

  const tx = (x: number) => (flipX ? widthMm - x : x);
  const ty = (y: number) => (flipY ? heightMm - y : y);
  const oddFlip = flipX !== flipY;

  let i = 0;
  let cmd = '';
  const out: string[] = [];
  const nextNum = () => Number(tokens[i++]);

  while (i < tokens.length) {
    const t = tokens[i];
    if (/^[a-zA-Z]$/.test(t)) {
      cmd = t;
      i++;
      if (cmd === 'Z' || cmd === 'z') {
        out.push('Z');
      }
      continue;
    }
    switch (cmd) {
      case 'M': {
        const x = tx(nextNum());
        const y = ty(nextNum());
        out.push(`M${formatCoord(x, decimals)} ${formatCoord(y, decimals)}`);
        cmd = 'L';
        break;
      }
      case 'L': {
        const x = tx(nextNum());
        const y = ty(nextNum());
        out.push(`L${formatCoord(x, decimals)} ${formatCoord(y, decimals)}`);
        break;
      }
      case 'H': {
        const x = tx(nextNum());
        out.push(`H${formatCoord(x, decimals)}`);
        break;
      }
      case 'V': {
        const y = ty(nextNum());
        out.push(`V${formatCoord(y, decimals)}`);
        break;
      }
      case 'A': {
        const rx = nextNum();
        const ry = nextNum();
        const rot = nextNum();
        const large = nextNum();
        let sweep = nextNum();
        if (oddFlip) sweep = sweep === 1 ? 0 : 1;
        const x = tx(nextNum());
        const y = ty(nextNum());
        out.push(
          `A${formatCoord(rx, decimals)} ${formatCoord(ry, decimals)} ${formatCoord(rot, decimals)} ${large} ${sweep} ${formatCoord(x, decimals)} ${formatCoord(y, decimals)}`,
        );
        break;
      }
      case 'C': {
        const x1 = tx(nextNum());
        const y1 = ty(nextNum());
        const x2 = tx(nextNum());
        const y2 = ty(nextNum());
        const x = tx(nextNum());
        const y = ty(nextNum());
        out.push(
          `C${formatCoord(x1, decimals)} ${formatCoord(y1, decimals)} ${formatCoord(x2, decimals)} ${formatCoord(y2, decimals)} ${formatCoord(x, decimals)} ${formatCoord(y, decimals)}`,
        );
        break;
      }
      default:
        i++;
        break;
    }
  }
  return out.join('');
}

function getPathCenterMm(d: string): Point | null {
  const segs = extractLineSegmentsFromD(d);
  if (segs.length === 0) return null;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const s of segs) {
    minX = Math.min(minX, s.x1, s.x2);
    maxX = Math.max(maxX, s.x1, s.x2);
    minY = Math.min(minY, s.y1, s.y2);
    maxY = Math.max(maxY, s.y1, s.y2);
  }
  return { x: (minX + maxX) * 0.5, y: (minY + maxY) * 0.5 };
}

/**
 * Applies horizontal, vertical, or quad symmetry across the part centerlines,
 * filtering primary features from the source half/quadrant and mirroring deterministically
 * (welding any shared seam vertices within 0.05mm).
 */
export function applySymmetryMode(params: {
  symmetryMode: SymmetryMode;
  widthMm: number;
  heightMm: number;
  decimals: number;
  outerCircles: CncCircle[];
  outerPaths: CncPath[];
  pocketCircles: CncCircle[];
  pocketPaths: CncPath[];
  centerlinePaths: CncPath[];
}): {
  outerCircles: CncCircle[];
  outerPaths: CncPath[];
  pocketCircles: CncCircle[];
  pocketPaths: CncPath[];
  centerlinePaths: CncPath[];
} {
  if (params.symmetryMode === 'none') {
    return {
      outerCircles: params.outerCircles,
      outerPaths: params.outerPaths,
      pocketCircles: params.pocketCircles,
      pocketPaths: params.pocketPaths,
      centerlinePaths: params.centerlinePaths,
    };
  }

  const midX = params.widthMm * 0.5;
  const midY = params.heightMm * 0.5;
  const mirrorX = params.symmetryMode === 'mirror_x' || params.symmetryMode === 'quad_mirror';
  const mirrorY = params.symmetryMode === 'mirror_y' || params.symmetryMode === 'quad_mirror';
  const seamTol = 0.05;

  const mirrorCircles = (circles: CncCircle[]): CncCircle[] => {
    const primary = circles.filter(
      (c) => (!mirrorX || c.cx <= midX + seamTol) && (!mirrorY || c.cy <= midY + seamTol),
    );
    const out: CncCircle[] = [];
    const seen = new Set<string>();
    const addUnique = (c: CncCircle) => {
      const k = `${Math.round(c.cx * 20)}:${Math.round(c.cy * 20)}:${Math.round(c.r * 20)}`;
      if (!seen.has(k)) {
        seen.add(k);
        out.push(c);
      }
    };
    for (const c of primary) {
      const cx = mirrorX && Math.abs(c.cx - midX) <= seamTol ? midX : c.cx;
      const cy = mirrorY && Math.abs(c.cy - midY) <= seamTol ? midY : c.cy;
      addUnique({ ...c, cx, cy });
      if (mirrorX && Math.abs(cx - midX) > seamTol) {
        addUnique({ ...c, cx: params.widthMm - cx, cy });
      }
      if (mirrorY && Math.abs(cy - midY) > seamTol) {
        addUnique({ ...c, cx, cy: params.heightMm - cy });
      }
      if (mirrorX && mirrorY && Math.abs(cx - midX) > seamTol && Math.abs(cy - midY) > seamTol) {
        addUnique({ ...c, cx: params.widthMm - cx, cy: params.heightMm - cy });
      }
    }
    return out;
  };

  const mirrorPaths = (paths: CncPath[], keepSpanningAll = false): CncPath[] => {
    const out: CncPath[] = [];
    const seen = new Set<string>();
    const addPath = (p: CncPath) => {
      if (!seen.has(p.d)) {
        seen.add(p.d);
        out.push(p);
      }
    };

    for (const p of paths) {
      const center = getPathCenterMm(p.d);
      const inX = !center || !mirrorX || center.x <= midX + seamTol;
      const inY = !center || !mirrorY || center.y <= midY + seamTol;
      const spansCenter =
        keepSpanningAll &&
        center &&
        (!mirrorX || Math.abs(center.x - midX) <= params.widthMm * 0.12) &&
        (!mirrorY || Math.abs(center.y - midY) <= params.heightMm * 0.12);

      if (spansCenter) {
        // Reflect full outer contour onto itself for exact bilateral symmetry
        addPath(p);
        continue;
      }

      if (!(inX && inY)) continue;
      addPath(p);

      const nearMidX = center ? Math.abs(center.x - midX) <= 0.15 : false;
      const nearMidY = center ? Math.abs(center.y - midY) <= 0.15 : false;

      if (mirrorX && !nearMidX) {
        addPath({
          ...p,
          d: mirrorSvgPathD(p.d, params.widthMm, params.heightMm, true, false, params.decimals),
        });
      }
      if (mirrorY && !nearMidY) {
        addPath({
          ...p,
          d: mirrorSvgPathD(p.d, params.widthMm, params.heightMm, false, true, params.decimals),
        });
      }
      if (mirrorX && mirrorY && !nearMidX && !nearMidY) {
        addPath({
          ...p,
          d: mirrorSvgPathD(p.d, params.widthMm, params.heightMm, true, true, params.decimals),
        });
      }
    }
    return out;
  };

  return {
    outerCircles: mirrorCircles(params.outerCircles),
    outerPaths: mirrorPaths(params.outerPaths, true),
    pocketCircles: mirrorCircles(params.pocketCircles),
    pocketPaths: mirrorPaths(params.pocketPaths, false),
    centerlinePaths: mirrorPaths(params.centerlinePaths, false),
  };
}

export function polygonToPathD(
  ptsPx: Point[],
  scaleMm: number,
  closed: boolean,
  decimals = 3,
): { d: string; lineCount: number } {
  if (ptsPx.length < 2) return { d: '', lineCount: 0 };
  let curFx = formatCoord(ptsPx[0].x * scaleMm, decimals);
  let curFy = formatCoord(ptsPx[0].y * scaleMm, decimals);
  const cmds: string[] = [`M${curFx} ${curFy}`];
  let lineCount = 0;

  for (let i = 1; i < ptsPx.length; i++) {
    const nx = formatCoord(ptsPx[i].x * scaleMm, decimals);
    const ny = formatCoord(ptsPx[i].y * scaleMm, decimals);
    if (nx === curFx && ny === curFy) continue;
    if (ny === curFy) cmds.push(`H${nx}`);
    else if (nx === curFx) cmds.push(`V${ny}`);
    else cmds.push(`L${nx} ${ny}`);
    curFx = nx;
    curFy = ny;
    lineCount++;
  }
  if (closed) {
    cmds.push('Z');
    lineCount++;
  }
  return { d: cmds.join(''), lineCount };
}

export function countPathLineCommands(d: string): number {
  const matches = d.match(/[LHV]/g);
  return matches ? matches.length : 0;
}

export function isOuterLayer(layer: CncLayerName): boolean {
  return layer === 'outer_perimeter' || layer === 'outer_profile';
}

export function isPocketLayer(layer: CncLayerName): boolean {
  return layer === 'inner_pockets' || layer === 'holes';
}
