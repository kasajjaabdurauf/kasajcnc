import {
  alignGlobalCollinearPolygons,
  applySymmetryMode,
  classifyDashedHiddenChains,
  collapseCornerBevels,
  countPathLineCommands,
  deduplicateCenterlinePaths,
  ensureWindingOrder,
  fitCircleTaubin,
  mergeCollinearSegments,
  polygonToPathD,
  pruneSkeletonSpurs,
  removeSelfIntersections,
  snapCadAngles,
  snapMetricHoleDiameter,
} from './cadGeometry';
import { validateCamManufacturability } from './camValidator';
import {
  buildColorDistanceField,
  countDistinctForegroundColors,
  findSubpixelContours,
  quantizeDominantColors,
} from './colorQuantizer';
import {
  computeAutoMinAreaPx2,
  extractEdtRidgeSkeleton,
  preprocessForCnc,
} from './preprocessor';
import { formatCoord, serializeCncSvg } from './svgPostprocess';
import {
  CncCircle,
  CncLayerName,
  CncPath,
  CncPreprocessResult,
  CncVectorResult,
  EngineMode,
  Point,
  RasterBuffer,
  ResolvedMode,
  SymmetryMode,
  VectorizeOptions,
} from './types';

const NEIGHBORS_8: ReadonlyArray<readonly [number, number]> = [
  [-1, -1],
  [0, -1],
  [1, -1],
  [-1, 0],
  [1, 0],
  [-1, 1],
  [0, 1],
  [1, 1],
];

export function polygonArea(pts: Point[]): number {
  if (pts.length < 3) return 0;
  let area = 0;
  for (let i = 0; i < pts.length; i++) {
    const p1 = pts[i];
    const p2 = pts[(i + 1) % pts.length];
    area += p1.x * p2.y - p2.x * p1.y;
  }
  return Math.abs(area) * 0.5;
}

export function perimeter(pts: Point[], closed: boolean): number {
  if (pts.length < 2) return 0;
  let total = 0;
  const limit = closed ? pts.length : pts.length - 1;
  for (let i = 0; i < limit; i++) {
    const p1 = pts[i];
    const p2 = pts[(i + 1) % pts.length];
    total += Math.hypot(p2.x - p1.x, p2.y - p1.y);
  }
  return total;
}

function perpendicularDistance(pt: Point, a: Point, b: Point): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-8) return Math.hypot(pt.x - a.x, pt.y - a.y);
  return Math.abs(dy * pt.x - dx * pt.y + b.x * a.y - b.y * a.x) / Math.sqrt(lenSq);
}

function pointToSegmentDist(pt: Point, a: Point, b: Point): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-8) return Math.hypot(pt.x - a.x, pt.y - a.y);
  const t = Math.max(0, Math.min(1, ((pt.x - a.x) * dx + (pt.y - a.y) * dy) / lenSq));
  return Math.hypot(pt.x - (a.x + t * dx), pt.y - (a.y + t * dy));
}

function maxPolylineDeviation(pts: Point[], poly: Point[]): number {
  if (poly.length < 2) return Infinity;
  let maxErr = 0;
  for (let i = 0; i < pts.length; i++) {
    let best = Infinity;
    for (let j = 0; j < poly.length - 1; j++) {
      const d = pointToSegmentDist(pts[i], poly[j], poly[j + 1]);
      if (d < best) best = d;
    }
    if (best > maxErr) maxErr = best;
  }
  return maxErr;
}

export function fitCircleKasa(
  pts: Point[],
): { cx: number; cy: number; r: number; maxError: number } | null {
  const fit = fitCircleTaubin(pts);
  if (!fit) return null;
  return { cx: fit.cx, cy: fit.cy, r: fit.r, maxError: fit.maxError };
}

/**
 * Counts enclosed interior background pockets (not touching image border) to distinguish
 * multi-pocket geometric fretwork/lattices from open mechanical drawings.
 */
function countEnclosedPolygonalPockets(
  binaryMask: Uint8Array,
  width: number,
  height: number,
): { enclosedPockets: number; avgCircularity: number } {
  const total = width * height;
  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  let enclosedPockets = 0;
  let circularitySum = 0;

  for (let start = 0; start < total; start++) {
    if (binaryMask[start] !== 0 || visited[start] === 1) continue;
    visited[start] = 1;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = start;
    let touchesBorder = false;
    let area = 0;
    let perimEdges = 0;

    while (qHead < qTail) {
      const idx = queue[qHead++];
      area++;
      const x = idx % width;
      const y = (idx - x) / width;
      if (x === 0 || x === width - 1 || y === 0 || y === height - 1) {
        touchesBorder = true;
      }
      const nbrs = [
        x > 0 ? idx - 1 : -1,
        x + 1 < width ? idx + 1 : -1,
        y > 0 ? idx - width : -1,
        y + 1 < height ? idx + width : -1,
      ];
      for (let k = 0; k < 4; k++) {
        const nIdx = nbrs[k];
        if (nIdx < 0 || binaryMask[nIdx] !== 0) {
          perimEdges++;
        } else if (visited[nIdx] === 0) {
          visited[nIdx] = 1;
          queue[qTail++] = nIdx;
        }
      }
    }

    if (!touchesBorder && area >= 80 && perimEdges > 0) {
      enclosedPockets++;
      const circ = Math.min(1, (4 * Math.PI * area) / (perimEdges * perimEdges));
      circularitySum += circ;
    }
  }

  return {
    enclosedPockets,
    avgCircularity: enclosedPockets > 0 ? circularitySum / enclosedPockets : 1,
  };
}

export function detectEngineMode(
  binaryMask: Uint8Array,
  edt: Float32Array,
  width: number,
  height: number,
  isColorImage = false,
  distinctColorCount = 1,
): ResolvedMode {
  const minDim = Math.max(1, Math.min(width, height));
  let fgCount = 0;
  let maxEdt = 0;
  for (let i = 0; i < binaryMask.length; i++) {
    if (binaryMask[i] > 0) {
      fgCount++;
      if (edt[i] > maxEdt) maxEdt = edt[i];
    }
  }
  if (fgCount === 0) return 'cad_centerline';

  const fgRatio = fgCount / (width * height);
  const maxEdtRatio = maxEdt / minDim;

  const ridgeVals: number[] = [];
  const filteredRidgeVals: number[] = [];
  for (let y = 1; y < height - 1; y++) {
    const row = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = row + x;
      if (binaryMask[idx] === 0) continue;
      const e = edt[idx];
      const vPeak =
        (e > edt[idx - width] && e >= edt[idx + width]) ||
        (e >= edt[idx - width] && e > edt[idx + width]);
      const hPeak =
        (e > edt[idx - 1] && e >= edt[idx + 1]) ||
        (e >= edt[idx - 1] && e > edt[idx + 1]);
      if (vPeak || hPeak) {
        ridgeVals.push(e);
        if (e >= 2.2) filteredRidgeVals.push(e);
      }
    }
  }

  let samples = filteredRidgeVals.length >= 12 ? filteredRidgeVals : ridgeVals;
  if (samples.length < 12) {
    samples = [];
    for (let i = 0; i < binaryMask.length; i++) {
      if (binaryMask[i] > 0) samples.push(edt[i]);
    }
  }
  samples.sort((a, b) => a - b);

  let sum = 0;
  for (let i = 0; i < samples.length; i++) sum += samples[i];
  const mean = sum / samples.length;
  let sq = 0;
  for (let i = 0; i < samples.length; i++) {
    const d = samples[i] - mean;
    sq += d * d;
  }
  const cvW = Math.sqrt(sq / samples.length) / Math.max(1e-4, mean);
  const p25 = samples[Math.floor(samples.length * 0.25)];
  const p90 = samples[Math.min(samples.length - 1, Math.floor(samples.length * 0.9))];
  const ratio90_25 = p90 / Math.max(1, p25);

  const totalPixels = width * height;
  const visited = new Uint8Array(totalPixels);
  const queue = new Int32Array(totalPixels);
  let totalComps = 0;
  let nonDashComps = 0;
  let nonRingGlyphComps = 0;
  let solidLargeComps = 0;

  for (let start = 0; start < totalPixels; start++) {
    if (binaryMask[start] === 0 || visited[start] === 1) continue;
    visited[start] = 1;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = start;

    let minX = start % width;
    let maxX = minX;
    let minY = (start - minX) / width;
    let maxY = minY;
    let area = 0;

    while (qHead < qTail) {
      const idx = queue[qHead++];
      area++;
      const cx = idx % width;
      const cy = (idx - cx) / width;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      for (let k = 0; k < 8; k++) {
        const nx = cx + NEIGHBORS_8[k][0];
        const ny = cy + NEIGHBORS_8[k][1];
        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
          const nIdx = ny * width + nx;
          if (binaryMask[nIdx] > 0 && visited[nIdx] === 0) {
            visited[nIdx] = 1;
            queue[qTail++] = nIdx;
          }
        }
      }
    }

    if (area < 16) continue;
    totalComps++;
    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const fill = area / Math.max(1, bw * bh);
    const isTinyDash =
      Math.min(bw, bh) <= 0.02 * minDim &&
      Math.max(bw, bh) <= 0.05 * minDim &&
      fill >= 0.7;
    const isHollowFrame = Math.max(bw, bh) >= 0.25 * minDim && fill < 0.22;
    const isSmallRing =
      bw <= 0.14 * minDim &&
      bh <= 0.14 * minDim &&
      Math.abs(bw - bh) <= 0.2 * Math.max(bw, bh) &&
      fill >= 0.28 &&
      fill <= 0.58;

    if (!isTinyDash) nonDashComps++;
    if (!isTinyDash && !isHollowFrame && (area >= 48 || Math.max(bw, bh) >= 14) && !isSmallRing) {
      nonRingGlyphComps++;
    }
    if (!isTinyDash && !isSmallRing && area >= 0.003 * totalPixels && fill >= 0.42) {
      solidLargeComps++;
    }
  }

  // Strictly reserve Graphic / Illustration Fill for multi-color artwork (>= 3 distinct non-bg colors)
  if (isColorImage && distinctColorCount >= 3) {
    return 'contour_logo';
  }

  // Classify geometric fretwork / lattice panels (single connected frame with >= 7 polygonal pockets)
  if (nonDashComps <= 2 && maxEdtRatio <= 0.0145) {
    const pocketInfo = countEnclosedPolygonalPockets(binaryMask, width, height);
    if (pocketInfo.enclosedPockets >= 7 && pocketInfo.avgCircularity < 0.85) {
      return 'polygonal_fretwork';
    }
  }

  // Monochrome / 2-tone closed-pocket logos & high-contrast varied-stroke artwork -> Polygonal / Fretwork (zero Beziers)
  if (
    maxEdtRatio > 0.0145 ||
    fgRatio > 0.135 ||
    (cvW > 0.44 && ratio90_25 > 2.4) ||
    solidLargeComps >= 2 ||
    nonRingGlyphComps >= 8 ||
    (totalComps >= 18 && nonDashComps >= 10)
  ) {
    return 'polygonal_fretwork';
  }

  return 'cad_centerline';
}

export function extractSkeletonChains(
  skel: Uint8Array,
  width: number,
  height: number,
): Array<{ points: Point[]; closed: boolean }> {
  const fg = new Set<number>();
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (skel[row + x] > 0) fg.add(row + x);
    }
  }
  if (fg.size === 0) return [];

  const adj = new Map<number, Set<number>>();
  for (const key of fg) {
    const x = key % width;
    const y = (key - x) / width;
    const nbrs = new Set<number>();
    for (const [dx, dy] of NEIGHBORS_8) {
      const nx = x + dx;
      const ny = y + dy;
      if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
        const nKey = ny * width + nx;
        if (fg.has(nKey)) nbrs.add(nKey);
      }
    }
    adj.set(key, nbrs);
  }

  for (const key of fg) {
    const x = key % width;
    const y = (key - x) / width;
    const nKey = y > 0 ? (y - 1) * width + x : -1;
    const sKey = y + 1 < height ? (y + 1) * width + x : -1;
    const wKey = x > 0 ? y * width + (x - 1) : -1;
    const eKey = x + 1 < width ? y * width + (x + 1) : -1;
    const pairs: Array<[boolean, number, number]> = [
      [fg.has(nKey) && fg.has(eKey), nKey, eKey],
      [fg.has(nKey) && fg.has(wKey), nKey, wKey],
      [fg.has(sKey) && fg.has(eKey), sKey, eKey],
      [fg.has(sKey) && fg.has(wKey), sKey, wKey],
    ];
    for (const [cond, a, b] of pairs) {
      if (cond) {
        adj.get(a)?.delete(b);
        adj.get(b)?.delete(a);
      }
    }
  }

  const adjList = new Map<number, number[]>();
  for (const [k, set] of adj.entries()) {
    adjList.set(k, Array.from(set).sort((a, b) => a - b));
  }

  const visitedEdges = new Set<string>();
  const edgeKey = (a: number, b: number) => (a <= b ? `${a}:${b}` : `${b}:${a}`);
  const toPoint = (k: number): Point => {
    const x = k % width;
    return { x, y: (k - x) / width };
  };

  const chains: Array<{ points: Point[]; closed: boolean }> = [];
  const nodes: number[] = [];
  for (const [k, nbrs] of adjList.entries()) {
    if (nbrs.length !== 2) nodes.push(k);
  }

  for (const start of nodes) {
    for (const nxt of adjList.get(start) || []) {
      const ek = edgeKey(start, nxt);
      if (visitedEdges.has(ek)) continue;
      visitedEdges.add(ek);
      const chain: Point[] = [toPoint(start), toPoint(nxt)];
      let prev = start;
      let curr = nxt;
      while ((adjList.get(curr)?.length ?? 0) === 2) {
        const [n0, n1] = adjList.get(curr)!;
        const cand = n0 === prev ? n1 : n0;
        const ek2 = edgeKey(curr, cand);
        if (visitedEdges.has(ek2)) break;
        visitedEdges.add(ek2);
        chain.push(toPoint(cand));
        prev = curr;
        curr = cand;
      }
      const closed = curr === start && chain.length >= 4;
      if (closed) chain.pop();
      if (chain.length >= 3) chains.push({ points: chain, closed });
    }
  }

  for (const [start, nbrs] of adjList.entries()) {
    if (nbrs.length !== 2) continue;
    for (const nxt of nbrs) {
      const ek = edgeKey(start, nxt);
      if (visitedEdges.has(ek)) continue;
      visitedEdges.add(ek);
      const chain: Point[] = [toPoint(start), toPoint(nxt)];
      let prev = start;
      let curr = nxt;
      while (true) {
        const curNbrs = adjList.get(curr);
        if (!curNbrs || curNbrs.length !== 2) break;
        const cand = curNbrs[0] === prev ? curNbrs[1] : curNbrs[0];
        if (cand === start) {
          visitedEdges.add(edgeKey(curr, cand));
          break;
        }
        const ek2 = edgeKey(curr, cand);
        if (visitedEdges.has(ek2)) break;
        visitedEdges.add(ek2);
        chain.push(toPoint(cand));
        prev = curr;
        curr = cand;
      }
      if (chain.length >= 4) chains.push({ points: chain, closed: true });
    }
  }
  return chains;
}

function refineSkeletonChainSubpixel(
  pts: Point[],
  closed: boolean,
  edt: Float32Array,
  inkField: Float32Array,
  width: number,
  height: number,
): Point[] {
  if (pts.length < 5) return pts;
  const startIdx = closed ? 0 : 1;
  const endIdx = closed ? pts.length : pts.length - 1;
  const out = pts.map((p) => ({ x: p.x, y: p.y }));

  for (let i = startIdx; i < endIdx; i++) {
    const ix = Math.round(pts[i].x);
    const iy = Math.round(pts[i].y);
    if (ix < 1 || ix >= width - 1 || iy < 1 || iy >= height - 1) continue;
    let wSum = 0;
    let xSum = 0;
    let ySum = 0;
    for (let dy = -1; dy <= 1; dy++) {
      const row = (iy + dy) * width;
      for (let dx = -1; dx <= 1; dx++) {
        const idx = row + (ix + dx);
        const e = edt[idx];
        if (e <= 0) continue;
        const w = e * e * (0.4 + 0.6 * (inkField[idx] / 255));
        wSum += w;
        xSum += w * (ix + dx);
        ySum += w * (iy + dy);
      }
    }
    if (wSum > 1e-6) {
      const dx = Math.max(-0.42, Math.min(0.42, xSum / wSum - ix));
      const dy = Math.max(-0.42, Math.min(0.42, ySum / wSum - iy));
      out[i].x = ix + dx;
      out[i].y = iy + dy;
    }
  }
  return out;
}

function rdpOpen(pts: Point[], epsilon: number): Point[] {
  if (pts.length <= 2) return pts;
  let maxDist = -1;
  let splitIdx = 0;
  const first = pts[0];
  const last = pts[pts.length - 1];
  for (let i = 1; i < pts.length - 1; i++) {
    const d = perpendicularDistance(pts[i], first, last);
    if (d > maxDist) {
      maxDist = d;
      splitIdx = i;
    }
  }
  if (maxDist > epsilon) {
    const left = rdpOpen(pts.slice(0, splitIdx + 1), epsilon);
    const right = rdpOpen(pts.slice(splitIdx), epsilon);
    return [...left.slice(0, -1), ...right];
  }
  return [first, last];
}

export function approxPolyDp(pts: Point[], closed: boolean, epsilon: number): Point[] {
  if (pts.length < 3) return pts;
  const n = pts.length;
  const cornerWin = Math.max(3.0, Math.min(9.0, perimeter(pts, closed) * 0.035));
  const corners = n >= 8 ? findSharpCorners(pts, 25, closed, cornerWin) : [];

  if (!closed) {
    if (corners.length === 0) return rdpOpen(pts, epsilon);
    const anchors = Array.from(new Set([0, ...corners, n - 1])).sort((a, b) => a - b);
    const out: Point[] = [];
    for (let i = 0; i < anchors.length - 1; i++) {
      const span = rdpOpen(pts.slice(anchors[i], anchors[i + 1] + 1), epsilon);
      out.push(...(i === 0 ? span : span.slice(1)));
    }
    return out.length >= 2 ? out : rdpOpen(pts, epsilon);
  }

  if (corners.length >= 1) {
    const anchorSet = new Set<number>(corners);
    if (anchorSet.size < 3) {
      const c0 = corners[0];
      let farIdx = (c0 + Math.floor(n / 2)) % n;
      let bestD = -1;
      for (let i = 0; i < n; i++) {
        if (anchorSet.has(i)) continue;
        const d = Math.hypot(pts[i].x - pts[c0].x, pts[i].y - pts[c0].y);
        if (d > bestD) {
          bestD = d;
          farIdx = i;
        }
      }
      anchorSet.add(farIdx);
      if (anchorSet.size < 3) {
        anchorSet.add((c0 + Math.floor(n / 3)) % n);
      }
    }
    const anchors = Array.from(anchorSet).sort((a, b) => a - b);
    if (anchors.length >= 3) {
      const combined: Point[] = [];
      for (let i = 0; i < anchors.length; i++) {
        const a = anchors[i];
        const b = anchors[(i + 1) % anchors.length];
        const slice = b > a ? pts.slice(a, b + 1) : [...pts.slice(a), ...pts.slice(0, b + 1)];
        const simplified = rdpOpen(slice, epsilon);
        combined.push(...simplified.slice(0, -1));
      }
      if (combined.length >= 3) return combined;
    }
  }

  let maxDist = -1;
  let splitA = 0;
  let splitB = Math.floor(n / 2);
  for (let i = 0; i < n; i++) {
    const opp = (i + Math.floor(n / 2)) % n;
    const d = Math.hypot(pts[opp].x - pts[i].x, pts[opp].y - pts[i].y);
    if (d > maxDist) {
      maxDist = d;
      splitA = i;
      splitB = opp;
    }
  }
  const rotated = [...pts.slice(splitA), ...pts.slice(0, splitA)];
  const bIdx = (splitB - splitA + n) % n;
  const half1 = rdpOpen(rotated.slice(0, bIdx + 1), epsilon);
  const half2 = rdpOpen([...rotated.slice(bIdx), rotated[0]], epsilon);
  const combined = [...half1.slice(0, -1), ...half2.slice(0, -1)];
  return combined.length >= 3 ? combined : pts.slice(0, 3);
}

export function snapOrthogonal45(
  pts: Point[],
  closed: boolean,
  tolDeg = 5.0,
): Point[] {
  if (pts.length < 2) return pts;
  const snapped = pts.map((p) => ({ x: p.x, y: p.y }));
  const n = snapped.length;
  const segCount = closed ? n : n - 1;
  for (let i = 0; i < segCount; i++) {
    const j = (i + 1) % n;
    const p0 = snapped[i];
    const p1 = snapped[j];
    const dx = p1.x - p0.x;
    const dy = p1.y - p0.y;
    const len = Math.hypot(dx, dy);
    if (len < 1e-4) continue;
    const angleDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
    const nearest45 = Math.round(angleDeg / 45) * 45;
    if (Math.abs(angleDeg - nearest45) <= tolDeg) {
      const rad = (nearest45 * Math.PI) / 180;
      if (!(closed && j === 0)) {
        snapped[j].x = p0.x + len * Math.cos(rad);
        snapped[j].y = p0.y + len * Math.sin(rad);
      }
    }
  }
  return snapped;
}

function rotateClosedForArcs(pts: Point[]): Point[] {
  const n = pts.length;
  if (n < 8) return pts;
  const step = Math.max(3, Math.min(18, Math.floor(n / 18)));
  let sharpestIdx = 0;
  let sharpestDot = 2;
  let flattestIdx = 0;
  let flattestDot = -2;
  for (let i = 0; i < n; i++) {
    const prev = pts[(i - step + n) % n];
    const curr = pts[i];
    const next = pts[(i + step) % n];
    const v1x = curr.x - prev.x;
    const v1y = curr.y - prev.y;
    const v2x = next.x - curr.x;
    const v2y = next.y - curr.y;
    const l1 = Math.hypot(v1x, v1y);
    const l2 = Math.hypot(v2x, v2y);
    if (l1 < 1e-4 || l2 < 1e-4) continue;
    const dot = (v1x * v2x + v1y * v2y) / (l1 * l2);
    if (dot < sharpestDot) {
      sharpestDot = dot;
      sharpestIdx = i;
    }
    if (dot > flattestDot) {
      flattestDot = dot;
      flattestIdx = i;
    }
  }
  const bestIdx = sharpestDot < 0.72 ? sharpestIdx : flattestIdx;
  return [...pts.slice(bestIdx), ...pts.slice(0, bestIdx)];
}

export function isSmoothCircularArc(
  segment: Point[],
  cx: number,
  cy: number,
  r: number,
  minSweepDeg = 40,
  checkPolyGate = true,
  minRadiusPx = 12,
): boolean {
  const segLen = perimeter(segment, false);
  if (segment.length < 12 || r < minRadiusPx) return false;
  if (checkPolyGate && segLen < 24) return false;

  const p0 = segment[0];
  const p1 = segment[segment.length - 1];
  const chordLen = Math.hypot(p1.x - p0.x, p1.y - p0.y);
  let maxSagitta = 0;
  for (let i = 1; i < segment.length - 1; i++) {
    const d = perpendicularDistance(segment[i], p0, p1);
    if (d > maxSagitta) maxSagitta = d;
  }
  if (maxSagitta < (minSweepDeg >= 35 ? 3.0 : 0.35)) return false;

  const angles: number[] = [];
  for (let i = 0; i < segment.length; i++) {
    angles.push(Math.atan2(segment[i].y - cy, segment[i].x - cx));
  }
  let totalSweep = 0;
  let posSteps = 0;
  let negSteps = 0;
  for (let i = 1; i < angles.length; i++) {
    let da = angles[i] - angles[i - 1];
    while (da > Math.PI) da -= 2 * Math.PI;
    while (da < -Math.PI) da += 2 * Math.PI;
    totalSweep += da;
    if (da > 0.004) posSteps++;
    if (da < -0.004) negSteps++;
  }
  const absSweepDeg = (Math.abs(totalSweep) * 180) / Math.PI;
  if (absSweepDeg < minSweepDeg) return false;
  if (posSteps > 0 && negSteps > 0 && Math.min(posSteps, negSteps) > 3) return false;

  if (checkPolyGate) {
    const eps = Math.max(0.4, 0.008 * segLen);
    const poly = approxPolyDp(segment, false, eps);
    const polyErr = maxPolylineDeviation(segment, poly);
    if (polyErr <= 1.2) return false;
  }

  if (segment.length >= 16) {
    const step = Math.max(4, Math.min(12, Math.floor(segment.length / 8)));
    for (let k = step; k < segment.length - step; k++) {
      const a = segment[k - step];
      const b = segment[k];
      const c = segment[k + step];
      const v1x = b.x - a.x;
      const v1y = b.y - a.y;
      const v2x = c.x - b.x;
      const v2y = c.y - b.y;
      const l1 = Math.hypot(v1x, v1y);
      const l2 = Math.hypot(v2x, v2y);
      if (l1 > 2 && l2 > 2) {
        const cosT = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (l1 * l2)));
        if ((Math.acos(cosT) * 180) / Math.PI > 34) return false;
      }
    }
  }

  if (minSweepDeg >= 35) {
    if (checkPolyGate && segLen < minRadiusPx * 2.4 && absSweepDeg < 75) return false;

    if (segment.length >= 24) {
      const q1 = Math.floor(segment.length * 0.25);
      const q3 = Math.ceil(segment.length * 0.75);
      let mid50Sagitta = 0;
      for (let i = q1 + 1; i < Math.min(q3, segment.length); i++) {
        mid50Sagitta = Math.max(
          mid50Sagitta,
          perpendicularDistance(segment[i], segment[q1], segment[q3]),
        );
      }
      if (mid50Sagitta < Math.max(1.2, r * 0.015)) return false;
    }

    const midIdx = Math.floor(segment.length / 2);
    let leftBulge = 0;
    for (let i = 1; i < midIdx; i++) {
      leftBulge = Math.max(leftBulge, perpendicularDistance(segment[i], p0, segment[midIdx]));
    }
    let rightBulge = 0;
    for (let i = midIdx + 1; i < segment.length - 1; i++) {
      rightBulge = Math.max(rightBulge, perpendicularDistance(segment[i], segment[midIdx], p1));
    }
    if (
      chordLen > 4 &&
      (leftBulge < Math.max(1.0, r * 0.012) || rightBulge < Math.max(1.0, r * 0.012))
    ) {
      return false;
    }
  }
  return true;
}

export function enforceSlotArcTangency(
  inSeg: Point[] | null,
  outSeg: Point[] | null,
  pStart: Point,
  pEnd: Point,
  r: number,
  arcLen?: number,
): { pStart: Point; pEnd: Point; rTan: number } {
  if (inSeg && inSeg.length >= 2 && outSeg && outSeg.length >= 2) {
    const pIn0 = inSeg[inSeg.length - 2];
    const pIn1 = inSeg[inSeg.length - 1];
    const pOut0 = outSeg[0];
    const pOut1 = outSeg[1];
    let ux1 = pIn1.x - pIn0.x;
    let uy1 = pIn1.y - pIn0.y;
    let ux2 = pOut1.x - pOut0.x;
    let uy2 = pOut1.y - pOut0.y;
    const l1 = Math.hypot(ux1, uy1);
    const l2 = Math.hypot(ux2, uy2);
    if (l1 > 2 && l2 > 2) {
      ux1 /= l1;
      uy1 /= l1;
      ux2 /= l2;
      uy2 /= l2;
      if (ux1 * ux2 + uy1 * uy2 < -0.92) {
        const nx = -uy1;
        const ny = ux1;
        const signedGap = (pOut0.x - pIn1.x) * nx + (pOut0.y - pIn1.y) * ny;
        const wallGap = Math.abs(signedGap);
        const halfGap = wallGap * 0.5;
        const isSlotSemicircle =
          wallGap > 4 &&
          Math.abs(r - halfGap) <= wallGap * 0.35 &&
          (arcLen === undefined || arcLen <= 1.25 * Math.PI * r);
        if (isSlotSemicircle) {
          const rTan = halfGap;
          const tProj = ((pOut0.x - pIn1.x) * ux1 + (pOut0.y - pIn1.y) * uy1) * 0.5;
          const newStart: Point = { x: pIn1.x + tProj * ux1, y: pIn1.y + tProj * uy1 };
          const signN = signedGap >= 0 ? 1 : -1;
          const newEnd: Point = {
            x: newStart.x + signN * wallGap * nx,
            y: newStart.y + signN * wallGap * ny,
          };
          return { pStart: newStart, pEnd: newEnd, rTan };
        }
      }
    }
  }
  const chord = Math.hypot(pEnd.x - pStart.x, pEnd.y - pStart.y);
  return { pStart, pEnd, rTan: Math.max(r, chord * 0.5 + 1e-4) };
}

export function findSharpCorners(
  pts: Point[],
  angleThresholdDeg = 38,
  closed = true,
  windowPxOverride?: number,
): number[] {
  const n = pts.length;
  if (n < 8) return [];
  const totalPerim = perimeter(pts, closed);
  const windowPx =
    windowPxOverride ?? Math.max(3.5, Math.min(10.0, totalPerim * 0.045));
  const angles = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    if (!closed && (i === 0 || i === n - 1)) continue;
    let acc = 0;
    let idxB = i;
    let steps = 0;
    while (acc < windowPx && steps < n / 3) {
      if (!closed && idxB === 0) break;
      const nxtB = (idxB - 1 + n) % n;
      acc += Math.hypot(pts[idxB].x - pts[nxtB].x, pts[idxB].y - pts[nxtB].y);
      idxB = nxtB;
      steps++;
    }

    acc = 0;
    let idxF = i;
    steps = 0;
    while (acc < windowPx && steps < n / 3) {
      if (!closed && idxF === n - 1) break;
      const nxtF = (idxF + 1) % n;
      acc += Math.hypot(pts[nxtF].x - pts[idxF].x, pts[nxtF].y - pts[idxF].y);
      idxF = nxtF;
      steps++;
    }

    const prev = pts[idxB];
    const curr = pts[i];
    const next = pts[idxF];
    const v1x = curr.x - prev.x;
    const v1y = curr.y - prev.y;
    const v2x = next.x - curr.x;
    const v2y = next.y - curr.y;
    const l1 = Math.hypot(v1x, v1y);
    const l2 = Math.hypot(v2x, v2y);
    if (l1 > 1e-4 && l2 > 1e-4) {
      const cosT = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (l1 * l2)));
      angles[i] = (Math.acos(cosT) * 180) / Math.PI;
    }
  }

  const corners: number[] = [];
  const nmsPx = windowPx * 0.65;
  for (let i = 0; i < n; i++) {
    if (angles[i] <= angleThresholdDeg) continue;
    let isPeak = true;
    for (const dir of [-1, 1] as const) {
      let acc = 0;
      let j = i;
      let steps = 0;
      while (acc < nmsPx && steps < n / 3) {
        if (!closed && ((dir < 0 && j === 0) || (dir > 0 && j === n - 1))) break;
        const nj = (j + dir + n) % n;
        acc += Math.hypot(pts[nj].x - pts[j].x, pts[nj].y - pts[j].y);
        j = nj;
        steps++;
        if (j === i) break;
        if (angles[j] > angles[i] || (angles[j] === angles[i] && dir < 0)) {
          isPeak = false;
          break;
        }
      }
      if (!isPeak) break;
    }
    if (isPeak) corners.push(i);
  }
  return corners;
}

function unitVec(dx: number, dy: number): Point {
  const mag = Math.hypot(dx, dy);
  return mag < 1e-8 ? { x: 1, y: 0 } : { x: dx / mag, y: dy / mag };
}

function evalCubic(p0: Point, p1: Point, p2: Point, p3: Point, t: number): Point {
  const mt = 1 - t;
  const mt2 = mt * mt;
  const t2 = t * t;
  return {
    x: mt2 * mt * p0.x + 3 * mt2 * t * p1.x + 3 * mt * t2 * p2.x + t2 * t * p3.x,
    y: mt2 * mt * p0.y + 3 * mt2 * t * p1.y + 3 * mt * t2 * p2.y + t2 * t * p3.y,
  };
}

function evalCubicD1(p0: Point, p1: Point, p2: Point, p3: Point, t: number): Point {
  const mt = 1 - t;
  return {
    x: 3 * mt * mt * (p1.x - p0.x) + 6 * mt * t * (p2.x - p1.x) + 3 * t * t * (p3.x - p2.x),
    y: 3 * mt * mt * (p1.y - p0.y) + 6 * mt * t * (p2.y - p1.y) + 3 * t * t * (p3.y - p2.y),
  };
}

function evalCubicD2(p0: Point, p1: Point, p2: Point, p3: Point, t: number): Point {
  const mt = 1 - t;
  return {
    x: 6 * mt * (p2.x - 2 * p1.x + p0.x) + 6 * t * (p3.x - 2 * p2.x + p1.x),
    y: 6 * mt * (p2.y - 2 * p1.y + p0.y) + 6 * t * (p3.y - 2 * p2.y + p1.y),
  };
}

function chordParams(seg: Point[]): Float64Array {
  const n = seg.length;
  const u = new Float64Array(n);
  for (let i = 1; i < n; i++) {
    u[i] = u[i - 1] + Math.hypot(seg[i].x - seg[i - 1].x, seg[i].y - seg[i - 1].y);
  }
  const totalLen = u[n - 1];
  if (totalLen < 1e-6) {
    for (let i = 0; i < n; i++) u[i] = i / Math.max(1, n - 1);
  } else {
    for (let i = 0; i < n; i++) u[i] /= totalLen;
  }
  return u;
}

function estimateEndpointTangents(seg: Point[]): [Point, Point] {
  const n = seg.length;
  const p0 = seg[0];
  const p1 = seg[n - 1];
  const span = Math.max(1, Math.min(7, Math.floor(n / 4)));
  let dx1 = 0;
  let dy1 = 0;
  let dx2 = 0;
  let dy2 = 0;
  for (let k = 1; k <= span; k++) {
    const w = 1 / k;
    dx1 += w * (seg[k].x - p0.x);
    dy1 += w * (seg[k].y - p0.y);
    dx2 += w * (seg[n - 1 - k].x - p1.x);
    dy2 += w * (seg[n - 1 - k].y - p1.y);
  }
  return [unitVec(dx1, dy1), unitVec(dx2, dy2)];
}

function fitCubicBezierSingle(
  seg: Point[],
  tHat1: Point,
  tHat2: Point,
  u?: Float64Array,
): [Point, Point, Point, Point] {
  const p0 = seg[0];
  const p3 = seg[seg.length - 1];
  const n = seg.length;
  if (n <= 3) {
    const chord = Math.hypot(p3.x - p0.x, p3.y - p0.y) / 3;
    return [
      p0,
      { x: p0.x + tHat1.x * chord, y: p0.y + tHat1.y * chord },
      { x: p3.x + tHat2.x * chord, y: p3.y + tHat2.y * chord },
      p3,
    ];
  }

  const params = u ?? chordParams(seg);
  let c00 = 0;
  let c01 = 0;
  let c11 = 0;
  let x0 = 0;
  let x1 = 0;
  for (let i = 0; i < n; i++) {
    const ti = params[i];
    const mt = 1 - ti;
    const b0 = mt * mt * mt;
    const b1 = 3 * mt * mt * ti;
    const b2 = 3 * mt * ti * ti;
    const b3 = ti * ti * ti;

    const a1x = tHat1.x * b1;
    const a1y = tHat1.y * b1;
    const a2x = tHat2.x * b2;
    const a2y = tHat2.y * b2;

    c00 += a1x * a1x + a1y * a1y;
    c01 += a1x * a2x + a1y * a2y;
    c11 += a2x * a2x + a2y * a2y;

    const tx = seg[i].x - (p0.x * (b0 + b1) + p3.x * (b2 + b3));
    const ty = seg[i].y - (p0.y * (b0 + b1) + p3.y * (b2 + b3));
    x0 += a1x * tx + a1y * ty;
    x1 += a2x * tx + a2y * ty;
  }

  const det = c00 * c11 - c01 * c01;
  let alpha1 = 0;
  let alpha2 = 0;
  if (Math.abs(det) > 1e-8) {
    alpha1 = (x0 * c11 - x1 * c01) / det;
    alpha2 = (c00 * x1 - c01 * x0) / det;
  }

  const chord = Math.hypot(p3.x - p0.x, p3.y - p0.y);
  const eps = 1e-6 * chord;
  if (alpha1 < eps || alpha2 < eps || alpha1 > chord * 1.4 || alpha2 > chord * 1.4) {
    const fallback = chord / 3;
    alpha1 = fallback;
    alpha2 = fallback;
  }

  let cp1 = { x: p0.x + tHat1.x * alpha1, y: p0.y + tHat1.y * alpha1 };
  let cp2 = { x: p3.x + tHat2.x * alpha2, y: p3.y + tHat2.y * alpha2 };

  // Prevent Bezier overshoot blobs on nearly flat spans by clamping lateral control bulge
  let maxSegDev = 0;
  for (let i = 1; i < n - 1; i++) {
    const d = perpendicularDistance(seg[i], p0, p3);
    if (d > maxSegDev) maxSegDev = d;
  }
  const cp1Dev = perpendicularDistance(cp1, p0, p3);
  const cp2Dev = perpendicularDistance(cp2, p0, p3);
  const devLimit = maxSegDev * 2.5 + 2.0;
  if (Math.max(cp1Dev, cp2Dev) > devLimit) {
    const clamped1 = Math.min(alpha1, chord * 0.65);
    const clamped2 = Math.min(alpha2, chord * 0.65);
    cp1 = { x: p0.x + tHat1.x * clamped1, y: p0.y + tHat1.y * clamped1 };
    cp2 = { x: p3.x + tHat2.x * clamped2, y: p3.y + tHat2.y * clamped2 };
  }

  return [p0, cp1, cp2, p3];
}

function reparameterizeCubic(
  seg: Point[],
  b0: Point,
  b1: Point,
  b2: Point,
  b3: Point,
  u: Float64Array,
): Float64Array {
  const out = new Float64Array(u);
  for (let i = 1; i < seg.length - 1; i++) {
    const ui = out[i];
    const q = evalCubic(b0, b1, b2, b3, ui);
    const q1 = evalCubicD1(b0, b1, b2, b3, ui);
    const q2 = evalCubicD2(b0, b1, b2, b3, ui);
    const dx = q.x - seg[i].x;
    const dy = q.y - seg[i].y;
    const num = dx * q1.x + dy * q1.y;
    const den = q1.x * q1.x + q1.y * q1.y + dx * q2.x + dy * q2.y;
    if (Math.abs(den) > 1e-8) {
      out[i] = Math.max(0, Math.min(1, ui - num / den));
    }
  }
  return out;
}

export type FittedCurveOp =
  | { kind: 'L'; p: Point }
  | { kind: 'C'; cp1: Point; cp2: Point; p: Point };

function fitCubicSchneiderG1(
  seg: Point[],
  tHat1: Point,
  tHat2: Point,
  maxErrorPx: number,
  depth: number,
  maxDepth: number,
): FittedCurveOp[] {
  if (seg.length < 2) return [];
  if (seg.length === 2) return [{ kind: 'L', p: seg[1] }];

  let u = chordParams(seg);
  let [b0, b1, b2, b3] = fitCubicBezierSingle(seg, tHat1, tHat2, u);

  const measureDev = (c0: Point, c1: Point, c2: Point, c3: Point, params: Float64Array) => {
    let bestErr = 0;
    let bestIdx = Math.floor(seg.length / 2);
    for (let i = 1; i < seg.length - 1; i++) {
      const ep = evalCubic(c0, c1, c2, c3, params[i]);
      const err = Math.hypot(seg[i].x - ep.x, seg[i].y - ep.y);
      if (err > bestErr) {
        bestErr = err;
        bestIdx = i;
      }
    }
    return { bestErr, bestIdx };
  };

  let { bestErr: maxErr, bestIdx: splitIdx } = measureDev(b0, b1, b2, b3, u);
  if (maxErr > maxErrorPx && seg.length >= 6) {
    for (let iter = 0; iter < 3; iter++) {
      const uNext = reparameterizeCubic(seg, b0, b1, b2, b3, u);
      const [c0, c1, c2, c3] = fitCubicBezierSingle(seg, tHat1, tHat2, uNext);
      const devNext = measureDev(c0, c1, c2, c3, uNext);
      if (devNext.bestErr < maxErr) {
        u = uNext;
        b0 = c0;
        b1 = c1;
        b2 = c2;
        b3 = c3;
        maxErr = devNext.bestErr;
        splitIdx = devNext.bestIdx;
        if (maxErr <= maxErrorPx) break;
      } else {
        break;
      }
    }
  }

  if (maxErr <= maxErrorPx || depth >= maxDepth || seg.length < 5) {
    return [{ kind: 'C', cp1: b1, cp2: b2, p: b3 }];
  }

  splitIdx = Math.max(2, Math.min(seg.length - 3, splitIdx));
  const kSpan = Math.min(3, splitIdx, seg.length - 1 - splitIdx);
  const tCenter = unitVec(
    seg[splitIdx + kSpan].x - seg[splitIdx - kSpan].x,
    seg[splitIdx + kSpan].y - seg[splitIdx - kSpan].y,
  );
  const tCenterNeg = { x: -tCenter.x, y: -tCenter.y };

  return [
    ...fitCubicSchneiderG1(seg.slice(0, splitIdx + 1), tHat1, tCenterNeg, maxErrorPx, depth + 1, maxDepth),
    ...fitCubicSchneiderG1(seg.slice(splitIdx), tCenter, tHat2, maxErrorPx, depth + 1, maxDepth),
  ];
}

export function fitContourSegment(
  seg: Point[],
  maxErrorPx = 0.65,
  depth = 0,
  maxDepth = 6,
  overrideTangents?: [Point, Point],
): FittedCurveOp[] {
  if (seg.length < 2) return [];
  const p0 = seg[0];
  const p1 = seg[seg.length - 1];
  const chord = Math.hypot(p1.x - p0.x, p1.y - p0.y);
  let maxLineErr = 0;
  for (let i = 1; i < seg.length - 1; i++) {
    maxLineErr = Math.max(maxLineErr, perpendicularDistance(seg[i], p0, p1));
  }
  if (
    seg.length <= 2 ||
    maxLineErr <= Math.max(0.4, maxErrorPx * 0.6) ||
    (chord >= 8 && maxLineErr <= 0.85)
  ) {
    return [{ kind: 'L', p: p1 }];
  }

  const cleanSeg = seg.length > 10 ? rdpOpen(seg, Math.min(0.22, maxErrorPx * 0.3)) : seg;
  const workSeg = cleanSeg.length >= 4 ? cleanSeg : seg;

  const [tHat1, tHat2] = overrideTangents ?? estimateEndpointTangents(workSeg);
  return fitCubicSchneiderG1(workSeg, tHat1, tHat2, maxErrorPx, depth, maxDepth);
}

/**
 * Fits a non-arc CAD centerline span: strongly favors crisp L segments with collinear
 * merging (< 2.0°) and CAD multi-angle snapping (±1.5°) on straight edges, emitting C Beziers
 * strictly when true smooth curvature deviates beyond tolerance.
 */
function fitCadNonArcSpan(
  seg: Point[],
  closed: boolean,
  epsilonPx: number,
  upscaleFactor: number,
  angleSnap: boolean,
  desiredWinding?: 'ccw' | 'cw',
): { ops: FittedCurveOp[]; startPt: Point } {
  if (seg.length < 2) return { ops: [], startPt: seg[0] ?? { x: 0, y: 0 } };

  const straightTol = Math.max(2.6, 1.05 * upscaleFactor);
  const bezierErrPx = Math.max(0.7, 0.3 * upscaleFactor);
  const cadCornerWin = Math.max(4, Math.min(22, 4.5 * upscaleFactor));
  const corners = findSharpCorners(seg, 26, closed, cadCornerWin);

  let dpPoly = approxPolyDp(seg, closed, epsilonPx);
  dpPoly = mergeCollinearSegments(dpPoly, closed, 3.0, Math.max(1.6, 0.7 * upscaleFactor));
  dpPoly = collapseCornerBevels(
    dpPoly,
    closed,
    Math.max(4.0, 2.5 * upscaleFactor),
    Math.max(8.0, 5.0 * upscaleFactor),
  );
  if (closed) {
    dpPoly = removeSelfIntersections(dpPoly);
    if (desiredWinding) dpPoly = ensureWindingOrder(dpPoly, desiredWinding);
  }

  const dpVertCount = dpPoly.length;
  if (dpVertCount >= 2 && dpVertCount <= Math.max(24, Math.round(seg.length * 0.25))) {
    const snappedPoly = angleSnap
      ? snapCadAngles(snapOrthogonal45(dpPoly, closed), closed, 1.5)
      : dpPoly;
    const polyClosed =
      closed && snappedPoly.length >= 3 ? [...snappedPoly, snappedPoly[0]] : snappedPoly;
    const polyErr = maxPolylineDeviation(seg, polyClosed);
    let minTurn = 180;
    let maxTurn = 0;
    const vCount = snappedPoly.length;
    const limit = closed ? vCount : vCount - 1;
    for (let k = closed ? 0 : 1; k < limit; k++) {
      const pa = snappedPoly[(k - 1 + vCount) % vCount];
      const pb = snappedPoly[k];
      const pc = snappedPoly[(k + 1) % vCount];
      const v1x = pb.x - pa.x;
      const v1y = pb.y - pa.y;
      const v2x = pc.x - pb.x;
      const v2y = pc.y - pb.y;
      const l1 = Math.hypot(v1x, v1y);
      const l2 = Math.hypot(v2x, v2y);
      if (l1 > 1e-4 && l2 > 1e-4) {
        const cosT = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (l1 * l2)));
        const turn = (Math.acos(cosT) * 180) / Math.PI;
        if (turn < minTurn) minTurn = turn;
        if (turn > maxTurn) maxTurn = turn;
      }
    }
    const isMechanicalPolygon =
      dpVertCount <= 2 || (corners.length >= 1 && maxTurn >= 30 && minTurn >= 10);
    if (polyErr <= Math.max(4.4, 1.45 * upscaleFactor) && isMechanicalPolygon) {
      return {
        startPt: snappedPoly[0],
        ops: snappedPoly.slice(1).map((p) => ({ kind: 'L' as const, p })),
      };
    }
  }

  const cornersArr = closed ? corners : [0, ...corners, seg.length - 1];
  const dedupCorners = Array.from(new Set(cornersArr)).sort((a, b) => a - b);

  if (closed && dedupCorners.length === 0) {
    const ordered = desiredWinding ? ensureWindingOrder(seg, desiredWinding) : seg;
    const n = ordered.length;
    const half = Math.floor(n / 2);
    const kSpan = Math.max(1, Math.min(4, Math.floor(n / 12)));
    const t0 = unitVec(ordered[kSpan].x - ordered[n - kSpan].x, ordered[kSpan].y - ordered[n - kSpan].y);
    const tHalf = unitVec(
      ordered[(half + kSpan) % n].x - ordered[(half - kSpan + n) % n].x,
      ordered[(half + kSpan) % n].y - ordered[(half - kSpan + n) % n].y,
    );
    const h1 = ordered.slice(0, half + 1);
    const h2 = [...ordered.slice(half), ordered[0]];
    return {
      startPt: ordered[0],
      ops: [
        ...fitContourSegment(h1, bezierErrPx, 0, 6, [t0, { x: -tHalf.x, y: -tHalf.y }]),
        ...fitContourSegment(h2, bezierErrPx, 0, 6, [tHalf, { x: -t0.x, y: -t0.y }]),
      ],
    };
  }

  const spanCount = closed ? dedupCorners.length : dedupCorners.length - 1;
  let allSpansStraight = true;
  for (let s = 0; s < spanCount; s++) {
    const a = dedupCorners[s];
    const b = dedupCorners[(s + 1) % dedupCorners.length];
    const sub = closed && b <= a ? [...seg.slice(a), ...seg.slice(0, b + 1)] : seg.slice(a, b + 1);
    if (sub.length > 2) {
      let maxD = 0;
      for (let i = 1; i < sub.length - 1; i++) {
        maxD = Math.max(maxD, perpendicularDistance(sub[i], sub[0], sub[sub.length - 1]));
      }
      if (maxD > straightTol) {
        allSpansStraight = false;
        break;
      }
    }
  }

  if (allSpansStraight && dpPoly.length >= 2) {
    const snapped = angleSnap
      ? snapCadAngles(snapOrthogonal45(dpPoly, closed), closed, 1.5)
      : dpPoly;
    return {
      startPt: snapped[0],
      ops: snapped.slice(1).map((p) => ({ kind: 'L' as const, p })),
    };
  }

  const ops: FittedCurveOp[] = [];
  const startPt = seg[dedupCorners[0]];
  for (let s = 0; s < spanCount; s++) {
    const a = dedupCorners[s];
    const b = dedupCorners[(s + 1) % dedupCorners.length];
    const sub = closed && b <= a ? [...seg.slice(a), ...seg.slice(0, b + 1)] : seg.slice(a, b + 1);
    if (sub.length < 2) continue;

    let maxD = 0;
    for (let i = 1; i < sub.length - 1; i++) {
      maxD = Math.max(maxD, perpendicularDistance(sub[i], sub[0], sub[sub.length - 1]));
    }
    if (maxD <= straightTol) {
      const snapped = angleSnap
        ? snapOrthogonal45([sub[0], sub[sub.length - 1]], false)
        : [sub[0], sub[sub.length - 1]];
      ops.push({ kind: 'L', p: snapped[1] });
    } else {
      ops.push(...fitContourSegment(sub, bezierErrPx, 0, 6));
    }
  }

  return { startPt, ops };
}

function buildPathWithArcs(
  rawPts: Point[],
  closed: boolean,
  scaleMm: number,
  epsilonPx: number,
  upscaleFactor = 1,
  decimals = 3,
  angleSnap = true,
  desiredWinding?: 'ccw' | 'cw',
  allowBeziers = true,
): { d: string; arcCount: number; bezierCount: number; lineCount: number; polyPoints?: Point[] } {
  const orientedRaw = closed && desiredWinding ? ensureWindingOrder(rawPts, desiredWinding) : rawPts;
  let ptsWork = closed ? rotateClosedForArcs(orientedRaw) : orientedRaw;
  if (closed && ptsWork.length >= 3) {
    ptsWork = [...ptsWork, ptsWork[0]];
  }
  const n = ptsWork.length;
  if (n < 2) return { d: '', arcCount: 0, bezierCount: 0, lineCount: 0 };

  const minRadiusPx = Math.max(12, 5 * upscaleFactor);
  const baseSeed = Math.max(24, Math.round(12 * upscaleFactor));
  const seedSpans = [baseSeed * 3, baseSeed * 2, baseSeed];

  const arcSpans: Array<{ startIdx: number; endIdx: number; cx: number; cy: number; r: number }> = [];
  let i = 0;
  while (i < n - 14) {
    const probeEnd = Math.min(n - 1, i + baseSeed);
    const pA = ptsWork[i];
    const pB = ptsWork[probeEnd];
    let probeSagitta = 0;
    for (let k = i + 1; k < probeEnd; k++) {
      probeSagitta = Math.max(probeSagitta, perpendicularDistance(ptsWork[k], pA, pB));
    }

    if (probeSagitta < 0.45 && i + baseSeed * 2 < n) {
      const pC = ptsWork[i + baseSeed * 2];
      let wideSagitta = 0;
      for (let k = i + 1; k < i + baseSeed * 2; k += 2) {
        wideSagitta = Math.max(wideSagitta, perpendicularDistance(ptsWork[k], pA, pC));
      }
      if (wideSagitta < 0.7) {
        i += baseSeed;
        continue;
      }
    }

    let wideEnd = Math.min(n, i + baseSeed);
    let initFit: { cx: number; cy: number; r: number; maxError: number } | null = null;
    for (const spanLen of seedSpans) {
      if (i + spanLen > n && spanLen > baseSeed) continue;
      const candEnd = Math.min(n, i + spanLen);
      const segCand = ptsWork.slice(i, candEnd);
      if (segCand.length < 14) continue;
      const fit = fitCircleTaubin(segCand);
      if (
        fit !== null &&
        fit.r >= minRadiusPx &&
        fit.maxError <= Math.min(2.2, Math.max(1.3, fit.r * 0.02)) &&
        (probeSagitta >= 0.45 || segCand.length >= 24) &&
        isSmoothCircularArc(segCand, fit.cx, fit.cy, fit.r, 5, false, minRadiusPx)
      ) {
        wideEnd = candEnd;
        initFit = fit;
        break;
      }
    }

    if (!initFit) {
      i += probeSagitta < 0.45 ? 8 : 3;
      continue;
    }

    let bestEnd = wideEnd;
    let bestFit = initFit;
    let stepEnd = wideEnd + 12;
    while (stepEnd <= n) {
      const seg = ptsWork.slice(i, stepEnd);
      const fit = fitCircleTaubin(seg);
      if (
        fit &&
        fit.r >= minRadiusPx &&
        fit.maxError <= Math.min(3.5, Math.max(2.0, fit.r * 0.018)) &&
        isSmoothCircularArc(seg, fit.cx, fit.cy, fit.r, 5, false, minRadiusPx)
      ) {
        bestEnd = stepEnd;
        bestFit = fit;
        if (stepEnd === n) break;
        stepEnd = Math.min(n, stepEnd + 12);
      } else {
        break;
      }
    }

    while (bestEnd < n) {
      const seg = ptsWork.slice(i, bestEnd + 1);
      const fit = fitCircleTaubin(seg);
      if (
        fit &&
        fit.r >= minRadiusPx &&
        fit.maxError <= Math.min(3.5, Math.max(2.0, fit.r * 0.018)) &&
        isSmoothCircularArc(seg, fit.cx, fit.cy, fit.r, 5, false, minRadiusPx)
      ) {
        bestEnd += 1;
        bestFit = fit;
      } else {
        break;
      }
    }

    const finalSeg = ptsWork.slice(i, bestEnd);
    const p0 = finalSeg[0];
    const p1 = finalSeg[finalSeg.length - 1];
    const sweepApprox =
      bestFit.r > 1
        ? (2 * Math.asin(Math.min(1, Math.hypot(p1.x - p0.x, p1.y - p0.y) / (2 * bestFit.r))) * 180) /
          Math.PI
        : 0;
    const tightEnough =
      sweepApprox >= 85 || bestFit.maxError <= Math.min(1.65, bestFit.r * 0.011);
    if (
      tightEnough &&
      isSmoothCircularArc(finalSeg, bestFit.cx, bestFit.cy, bestFit.r, 40, true, minRadiusPx)
    ) {
      arcSpans.push({
        startIdx: i,
        endIdx: bestEnd - 1,
        cx: bestFit.cx,
        cy: bestFit.cy,
        r: bestFit.r,
      });
      i = bestEnd - 1;
    } else {
      i += 3;
    }
  }

  if (arcSpans.length === 0) {
    if (!allowBeziers) {
      let poly = approxPolyDp(orientedRaw, closed, epsilonPx);
      poly = mergeCollinearSegments(poly, closed, 4.5, Math.max(2.0, 1.0 * upscaleFactor));
      poly = collapseCornerBevels(
        poly,
        closed,
        Math.max(5.0, 3.0 * upscaleFactor),
        Math.max(10.0, 5.0 * upscaleFactor),
      );
      if (angleSnap) {
        poly = snapCadAngles(poly, closed, 1.5);
        poly = mergeCollinearSegments(poly, closed, 2.0, Math.max(1.2, 0.5 * upscaleFactor));
      }
      if (closed) {
        poly = removeSelfIntersections(poly);
        if (desiredWinding) poly = ensureWindingOrder(poly, desiredWinding);
      }
      const resPoly = polygonToPathD(poly, scaleMm, closed, decimals);
      return { d: resPoly.d, arcCount: 0, bezierCount: 0, lineCount: resPoly.lineCount, polyPoints: poly };
    }

    const fitted = fitCadNonArcSpan(
      orientedRaw,
      closed,
      epsilonPx,
      upscaleFactor,
      angleSnap,
      desiredWinding,
    );
    if (fitted.ops.length === 0) return { d: '', arcCount: 0, bezierCount: 0, lineCount: 0 };
    let curFx = formatCoord(fitted.startPt.x * scaleMm, decimals);
    let curFy = formatCoord(fitted.startPt.y * scaleMm, decimals);
    const cmds = [`M${curFx} ${curFy}`];
    let bezierCount = 0;
    let lineCount = 0;
    for (const op of fitted.ops) {
      if (op.kind === 'L') {
        const nx = formatCoord(op.p.x * scaleMm, decimals);
        const ny = formatCoord(op.p.y * scaleMm, decimals);
        if (nx === curFx && ny === curFy) continue;
        if (ny === curFy) cmds.push(`H${nx}`);
        else if (nx === curFx) cmds.push(`V${ny}`);
        else cmds.push(`L${nx} ${ny}`);
        curFx = nx;
        curFy = ny;
        lineCount++;
      } else {
        const nx = formatCoord(op.p.x * scaleMm, decimals);
        const ny = formatCoord(op.p.y * scaleMm, decimals);
        cmds.push(
          `C${formatCoord(op.cp1.x * scaleMm, decimals)} ${formatCoord(op.cp1.y * scaleMm, decimals)} ` +
            `${formatCoord(op.cp2.x * scaleMm, decimals)} ${formatCoord(op.cp2.y * scaleMm, decimals)} ` +
            `${nx} ${ny}`,
        );
        curFx = nx;
        curFy = ny;
        bezierCount++;
      }
    }
    if (closed) {
      cmds.push('Z');
      lineCount++;
    }
    return { d: cmds.join(''), arcCount: 0, bezierCount, lineCount };
  }

  const straightPieces: Point[][] = [];
  const rawPieces: Point[][] = [];
  let cursor = 0;
  for (const span of arcSpans) {
    if (span.startIdx > cursor) {
      const slice = ptsWork.slice(cursor, span.startIdx + 1);
      rawPieces.push(slice);
      let segPoly = approxPolyDp(slice, false, epsilonPx);
      segPoly = mergeCollinearSegments(segPoly, false, 2.0, Math.max(0.85, 0.35 * upscaleFactor));
      if (angleSnap) segPoly = snapOrthogonal45(segPoly, false);
      straightPieces.push(segPoly);
    } else {
      rawPieces.push([ptsWork[cursor]]);
      straightPieces.push([ptsWork[cursor]]);
    }
    cursor = span.endIdx;
  }
  const rawTail = cursor < n - 1 ? ptsWork.slice(cursor) : [ptsWork[n - 1]];
  let tailPoly =
    cursor < n - 1
      ? mergeCollinearSegments(
          approxPolyDp(rawTail, false, epsilonPx),
          false,
          2.0,
          Math.max(0.85, 0.35 * upscaleFactor),
        )
      : [ptsWork[n - 1]];
  if (angleSnap && tailPoly.length >= 2) {
    tailPoly = snapOrthogonal45(tailPoly, false);
  }

  const adjArcs: Array<{
    pStart: Point;
    pEnd: Point;
    rTan: number;
    largeFlag: number;
    sweepFlag: number;
  }> = [];

  for (let idx = 0; idx < arcSpans.length; idx++) {
    const span = arcSpans[idx];
    const inSeg = straightPieces[idx];
    const outSeg = idx + 1 < straightPieces.length ? straightPieces[idx + 1] : tailPoly;
    const arcLen = perimeter(ptsWork.slice(span.startIdx, span.endIdx + 1), false);
    const tan = enforceSlotArcTangency(
      inSeg.length >= 2 ? inSeg : null,
      outSeg.length >= 2 ? outSeg : null,
      ptsWork[span.startIdx],
      ptsWork[span.endIdx],
      span.r,
      arcLen,
    );
    if (inSeg.length >= 2) {
      inSeg[inSeg.length - 1] = tan.pStart;
      rawPieces[idx][rawPieces[idx].length - 1] = tan.pStart;
    }
    if (outSeg.length >= 2) {
      outSeg[0] = tan.pEnd;
      if (idx + 1 < rawPieces.length) rawPieces[idx + 1][0] = tan.pEnd;
      else rawTail[0] = tan.pEnd;
    }

    const pMid = ptsWork[Math.floor((span.startIdx + span.endIdx) / 2)];
    const v1x = pMid.x - tan.pStart.x;
    const v1y = pMid.y - tan.pStart.y;
    const v2x = tan.pEnd.x - pMid.x;
    const v2y = tan.pEnd.y - pMid.y;
    const sweepFlag = v1x * v2y - v1y * v2x > 0 ? 1 : 0;
    const largeFlag = arcLen > Math.PI * tan.rTan ? 1 : 0;
    adjArcs.push({ ...tan, largeFlag, sweepFlag });
  }

  let bezierCount = 0;
  let lineCount = 0;
  const emitNonArcPiece = (rawPiece: Point[], polyPiece: Point[], cmds: string[], skipLast = false) => {
    if (!allowBeziers || polyPiece.length <= 2) {
      const limit = skipLast && polyPiece.length > 2 ? polyPiece.length - 1 : polyPiece.length;
      for (let k = 1; k < limit; k++) {
        cmds.push(
          `L${formatCoord(polyPiece[k].x * scaleMm, decimals)} ${formatCoord(polyPiece[k].y * scaleMm, decimals)}`,
        );
        lineCount++;
      }
      return;
    }
    const fitted = fitCadNonArcSpan(rawPiece, false, epsilonPx, upscaleFactor, angleSnap);
    if (fitted.ops.some((o) => o.kind === 'C') && !skipLast) {
      for (const op of fitted.ops) {
        if (op.kind === 'L') {
          cmds.push(
            `L${formatCoord(op.p.x * scaleMm, decimals)} ${formatCoord(op.p.y * scaleMm, decimals)}`,
          );
          lineCount++;
        } else {
          cmds.push(
            `C${formatCoord(op.cp1.x * scaleMm, decimals)} ${formatCoord(op.cp1.y * scaleMm, decimals)} ` +
              `${formatCoord(op.cp2.x * scaleMm, decimals)} ${formatCoord(op.cp2.y * scaleMm, decimals)} ` +
              `${formatCoord(op.p.x * scaleMm, decimals)} ${formatCoord(op.p.y * scaleMm, decimals)}`,
          );
          bezierCount++;
        }
      }
    } else {
      const limit = skipLast && polyPiece.length > 2 ? polyPiece.length - 1 : polyPiece.length;
      for (let k = 1; k < limit; k++) {
        cmds.push(
          `L${formatCoord(polyPiece[k].x * scaleMm, decimals)} ${formatCoord(polyPiece[k].y * scaleMm, decimals)}`,
        );
        lineCount++;
      }
    }
  };

  const firstPt = straightPieces[0][0] ?? ptsWork[0];
  const cmds: string[] = [
    `M${formatCoord(firstPt.x * scaleMm, decimals)} ${formatCoord(firstPt.y * scaleMm, decimals)}`,
  ];
  for (let idx = 0; idx < adjArcs.length; idx++) {
    emitNonArcPiece(rawPieces[idx], straightPieces[idx], cmds, false);
    const a = adjArcs[idx];
    const rMm = formatCoord(a.rTan * scaleMm, decimals);
    cmds.push(
      `A${rMm} ${rMm} 0 ${a.largeFlag} ${a.sweepFlag} ${formatCoord(a.pEnd.x * scaleMm, decimals)} ${formatCoord(a.pEnd.y * scaleMm, decimals)}`,
    );
  }
  if (tailPoly.length >= 2) {
    emitNonArcPiece(rawTail, tailPoly, cmds, closed && tailPoly.length > 2);
  }
  if (closed) {
    cmds.push('Z');
    lineCount++;
  }
  return { d: cmds.join(''), arcCount: adjArcs.length, bezierCount, lineCount };
}

// ==============================================================================
// Polygonal / Architectural Fretwork Mode (Zero Beziers, Crisp Straight + Arcs)
// ==============================================================================

function vectorizePolygonalFretworkMode(
  preprocessed: CncPreprocessResult,
  scaleMm: number,
  minAreaPx2: number,
  decimals: number,
  polygonalTolMm: number,
  angleSnap: boolean,
  snapHoleDiameters: boolean,
): {
  outerCircles: CncCircle[];
  outerPaths: CncPath[];
  pocketCircles: CncCircle[];
  pocketPaths: CncPath[];
  arcCount: number;
  lineCount: number;
  filteredNoiseCount: number;
} {
  const rawContours = findSubpixelContours(
    preprocessed.inkField,
    preprocessed.width,
    preprocessed.height,
    preprocessed.isoLevel,
    0,
  );

  const minAreaUpscaled = Math.max(4, minAreaPx2 * preprocessed.upscaleFactor * preprocessed.upscaleFactor);
  const minPerimUpscaled = Math.max(8, 2.8 * Math.sqrt(minAreaUpscaled));

  interface LoopItem {
    pts: Point[];
    area: number;
    minX: number;
    maxX: number;
    minY: number;
    maxY: number;
  }

  let filteredNoiseCount = 0;
  const loops: LoopItem[] = [];
  for (const pts of rawContours) {
    const perim = perimeter(pts, true);
    const area = polygonArea(pts);
    if (pts.length < 4 || area < minAreaUpscaled || perim < minPerimUpscaled) {
      filteredNoiseCount++;
      continue;
    }
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const p of pts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    loops.push({ pts, area, minX, maxX, minY, maxY });
  }

  // Classify hierarchical depth: depth % 2 === 0 -> outer_perimeter, depth % 2 === 1 -> inner_pockets
  loops.sort((a, b) => b.area - a.area);
  const depths = new Int32Array(loops.length);
  for (let i = 0; i < loops.length; i++) {
    const probe = loops[i].pts[0];
    let depth = 0;
    for (let j = 0; j < i; j++) {
      const cand = loops[j];
      if (
        probe.x < cand.minX ||
        probe.x > cand.maxX ||
        probe.y < cand.minY ||
        probe.y > cand.maxY
      ) {
        continue;
      }
      if (pointInPolygon(probe, cand.pts)) depth++;
    }
    depths[i] = depth;
  }

  const maxOuterArea = loops.find((_, idx) => depths[idx] % 2 === 0)?.area ?? 0;

  const outerCircles: CncCircle[] = [];
  const outerPaths: CncPath[] = [];
  const pocketCircles: CncCircle[] = [];
  const pocketPaths: CncPath[] = [];
  let arcCount = 0;
  let lineCount = 0;

  const epsPx = Math.max(
    polygonalTolMm / Math.max(1e-5, scaleMm),
    1.15 * preprocessed.upscaleFactor,
  );

  interface PendingPoly {
    pts: Point[];
    isOuter: boolean;
    layer: CncLayerName;
  }
  const pendingPolys: PendingPoly[] = [];

  for (let i = 0; i < loops.length; i++) {
    const isOuter = depths[i] % 2 === 0;
    const item = loops[i];
    // Prune tiny detached outermost border specks beside a dominant fretwork perimeter (never delete interior depth>=2 glyphs)
    if (depths[i] === 0 && maxOuterArea > 0 && item.area < maxOuterArea * 0.015 && loops.length > 4) {
      filteredNoiseCount++;
      continue;
    }

    const layer: CncLayerName = isOuter ? 'outer_perimeter' : 'inner_pockets';
    const winding: 'ccw' | 'cw' = isOuter ? 'ccw' : 'cw';

    const smoothPoly = approxPolyDp(item.pts, true, Math.max(0.55, 0.35 * preprocessed.upscaleFactor));
    const smoothArea = polygonArea(smoothPoly);
    const smoothPerim = perimeter(smoothPoly, true);
    const circularity =
      smoothPerim > 0 ? (4 * Math.PI * smoothArea) / (smoothPerim * smoothPerim) : 0;

    if (circularity > 0.94) {
      const fit = fitCircleTaubin(item.pts);
      if (fit && fit.maxError <= Math.max(1.2, fit.r * 0.035)) {
        let rMm = fit.r * scaleMm;
        if (snapHoleDiameters && !isOuter) {
          rMm = snapMetricHoleDiameter(rMm, 0.15).radiusMm;
        }
        const circle: CncCircle = {
          cx: fit.cx * scaleMm,
          cy: fit.cy * scaleMm,
          r: rMm,
          layer,
        };
        if (isOuter) outerCircles.push(circle);
        else pocketCircles.push(circle);
        continue;
      }
    }

    const built = buildPathWithArcs(
      item.pts,
      true,
      scaleMm,
      epsPx,
      preprocessed.upscaleFactor,
      decimals,
      angleSnap,
      winding,
      false, // Strictly zero Beziers in Polygonal / Fretwork mode
    );
    if (built.polyPoints && built.polyPoints.length >= 3) {
      pendingPolys.push({ pts: built.polyPoints, isOuter, layer });
    } else {
      arcCount += built.arcCount;
      lineCount += built.lineCount;
      if (built.d) {
        if (isOuter) outerPaths.push({ d: built.d, layer });
        else pocketPaths.push({ d: built.d, layer });
      }
    }
  }

  if (pendingPolys.length > 0) {
    const aligned = alignGlobalCollinearPolygons(
      pendingPolys.map((p) => ({ pts: p.pts, closed: true })),
      scaleMm,
      angleSnap,
      Math.max(4.0, 2.0 * preprocessed.upscaleFactor),
    );
    for (let i = 0; i < pendingPolys.length; i++) {
      const meta = pendingPolys[i];
      const resPoly = polygonToPathD(aligned[i], scaleMm, true, decimals);
      lineCount += resPoly.lineCount;
      if (resPoly.d) {
        if (meta.isOuter) outerPaths.push({ d: resPoly.d, layer: meta.layer });
        else pocketPaths.push({ d: resPoly.d, layer: meta.layer });
      }
    }
  }

  return {
    outerCircles,
    outerPaths,
    pocketCircles,
    pocketPaths,
    arcCount,
    lineCount,
    filteredNoiseCount,
  };
}

// ==============================================================================
// Graphic / Illustration Fill Mode (Sub-pixel Marching Squares -> Hybrid A/C/L)
// ==============================================================================

function pointInPolygon(pt: Point, poly: Point[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    if (yi > pt.y !== yj > pt.y && pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-12) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function sliceCyclic(pts: Point[], startIdx: number, endIdx: number): Point[] {
  const n = pts.length;
  if (n === 0) return [];
  if (endIdx > startIdx) return pts.slice(startIdx, endIdx + 1);
  return [...pts.slice(startIdx), ...pts.slice(0, endIdx + 1)];
}

function matchDpIndices(pts: Point[], poly: Point[]): number[] {
  const n = pts.length;
  const used = new Set<number>();
  const matched: number[] = [];
  for (const v of poly) {
    let bestIdx = -1;
    let bestD2 = Infinity;
    for (let idx = 0; idx < n; idx++) {
      if (used.has(idx)) continue;
      const dx = pts[idx].x - v.x;
      const dy = pts[idx].y - v.y;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = idx;
        if (d2 < 1e-8) break;
      }
    }
    if (bestIdx >= 0) {
      used.add(bestIdx);
      matched.push(bestIdx);
    }
  }
  matched.sort((a, b) => a - b);
  if (matched.length < 3 && n >= 3) {
    return [0, Math.floor(n / 3), Math.floor((2 * n) / 3)];
  }
  return matched;
}

export function fitClosedContourHybrid(
  pts: Point[],
  scaleMm: number,
  decimals = 2,
  upscaleFactor = 1,
): { d: string; bezierCount: number; arcCount: number; lineCount: number } {
  const n = pts.length;
  if (n < 3) return { d: '', bezierCount: 0, arcCount: 0, lineCount: 0 };

  const smoothPoly = approxPolyDp(pts, true, Math.max(0.65, 0.35 * upscaleFactor));
  const smoothArea = polygonArea(smoothPoly);
  const smoothPerim = perimeter(smoothPoly, true);
  const circularity =
    smoothPerim > 0 ? (4 * Math.PI * smoothArea) / (smoothPerim * smoothPerim) : 0;

  if (circularity > 0.935 && findSharpCorners(pts, 25, true).length === 0) {
    const fit = fitCircleTaubin(pts);
    if (fit && fit.r >= 4 && fit.maxError <= Math.max(1.3, fit.r * 0.02)) {
      const cx = fit.cx * scaleMm;
      const cy = fit.cy * scaleMm;
      const r = fit.r * scaleMm;
      const xLeft = formatCoord(cx - r, decimals);
      const xRight = formatCoord(cx + r, decimals);
      const yStr = formatCoord(cy, decimals);
      const rStr = formatCoord(r, decimals);
      return {
        d: `M${xLeft} ${yStr}A${rStr} ${rStr} 0 1 0 ${xRight} ${yStr}A${rStr} ${rStr} 0 1 0 ${xLeft} ${yStr}Z`,
        bezierCount: 0,
        arcCount: 2,
        lineCount: 0,
      };
    }
  }

  const dpTol = Math.max(0.5, 0.2 * upscaleFactor);
  const straightMaxDev = Math.max(0.85, 0.4 * upscaleFactor);
  const straightChordMin = Math.max(6, 3 * upscaleFactor);
  const curveFitTol = Math.max(0.65, 0.35 * upscaleFactor);

  const dpPoly = approxPolyDp(pts, true, dpTol);
  const indices = matchDpIndices(pts, dpPoly);

  let changed = true;
  while (changed && indices.length > 3) {
    changed = false;
    const m = indices.length;
    for (let k = 0; k < m; k++) {
      if (indices.length <= 3) break;
      const prevIdx = indices[(k - 1 + m) % m];
      const currIdx = indices[k];
      const nextIdx = indices[(k + 1) % m];
      const pa = pts[prevIdx];
      const pb = pts[currIdx];
      const pc = pts[nextIdx];
      const v1x = pb.x - pa.x;
      const v1y = pb.y - pa.y;
      const v2x = pc.x - pb.x;
      const v2y = pc.y - pb.y;
      const l1 = Math.hypot(v1x, v1y);
      const l2 = Math.hypot(v2x, v2y);
      if (l1 < 1e-4 || l2 < 1e-4) {
        indices.splice(k, 1);
        changed = true;
        break;
      }
      const cosT = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (l1 * l2)));
      const turnDeg = (Math.acos(cosT) * 180) / Math.PI;
      if (turnDeg < 3.5) {
        const sub = sliceCyclic(pts, prevIdx, nextIdx);
        let maxDev = 0;
        for (let si = 1; si < sub.length - 1; si++) {
          maxDev = Math.max(maxDev, perpendicularDistance(sub[si], pa, pc));
        }
        if (maxDev <= straightMaxDev) {
          indices.splice(k, 1);
          changed = true;
          break;
        }
      }
    }
  }

  const m = indices.length;
  const chordDirs: Array<{ ux: number; uy: number; len: number }> = [];
  for (let k = 0; k < m; k++) {
    const pa = pts[indices[k]];
    const pb = pts[indices[(k + 1) % m]];
    const dx = pb.x - pa.x;
    const dy = pb.y - pa.y;
    const len = Math.hypot(dx, dy);
    if (len < 1e-6) chordDirs.push({ ux: 1, uy: 0, len: 0 });
    else chordDirs.push({ ux: dx / len, uy: dy / len, len });
  }

  const turnBetween = (ca: number, cb: number): number => {
    const a = chordDirs[((ca % m) + m) % m];
    const b = chordDirs[((cb % m) + m) % m];
    if (a.len < 1e-4 || b.len < 1e-4) return 0;
    const cosT = Math.max(-1, Math.min(1, a.ux * b.ux + a.uy * b.uy));
    return (Math.acos(cosT) * 180) / Math.PI;
  };

  const isStraight = new Array<boolean>(m).fill(false);
  for (let k = 0; k < m; k++) {
    const { ux, uy, len: chordLen } = chordDirs[k];
    if (chordLen < straightChordMin) continue;
    const pa = pts[indices[k]];
    const sub = sliceCyclic(pts, indices[k], indices[(k + 1) % m]);
    let maxDev = 0;
    let sumSigned = 0;
    const interiorCount = Math.max(0, sub.length - 2);
    for (let si = 1; si < sub.length - 1; si++) {
      const signed = (sub[si].x - pa.x) * -uy + (sub[si].y - pa.y) * ux;
      const absD = Math.abs(signed);
      if (absD > maxDev) maxDev = absD;
      sumSigned += signed;
    }
    const meanSigned = interiorCount > 0 ? Math.abs(sumSigned / interiorCount) : 0;
    const inTurn = turnBetween(k - 1, k);
    const outTurn = turnBetween(k, k + 1);
    if (
      maxDev <= straightMaxDev &&
      meanSigned <= Math.max(0.22, 0.14 * upscaleFactor) &&
      (chordLen >= Math.max(24, 10 * upscaleFactor) || inTurn >= 18 || outTurn >= 18)
    ) {
      isStraight[k] = true;
    }
  }

  const snappedPts: Point[] = indices.map((idx) => ({ x: pts[idx].x, y: pts[idx].y }));
  const lineIntersection = (a1: Point, a2: Point, b1: Point, b2: Point): Point | null => {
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

  let collapsed = true;
  while (collapsed && indices.length >= 4) {
    collapsed = false;
    const cm = indices.length;
    for (let k = 0; k < cm; k++) {
      if (isStraight[k]) continue;
      const prevK = (k - 1 + cm) % cm;
      if (!isStraight[prevK]) continue;

      let runEnd = k;
      let steps = 0;
      while (!isStraight[runEnd] && steps < 4) {
        runEnd = (runEnd + 1) % cm;
        steps++;
      }
      if (!isStraight[runEnd] || runEnd === prevK || steps >= 4) continue;

      const maxCornerGapLen = Math.max(9, 4.5 * upscaleFactor);
      const maxCornerSnapDist = Math.max(6, 3.0 * upscaleFactor);
      const pGapStart = snappedPts[k];
      const pGapEnd = snappedPts[runEnd];
      const gapPts = sliceCyclic(pts, indices[k], indices[runEnd]);
      const gapLen = perimeter(gapPts, false);
      if (gapLen > maxCornerGapLen) continue;

      const a1 = snappedPts[prevK];
      const a2 = pGapStart;
      const b1 = pGapEnd;
      const b2 = snappedPts[(runEnd + 1) % cm];
      const l1 = Math.hypot(a2.x - a1.x, a2.y - a1.y);
      const l2 = Math.hypot(b2.x - b1.x, b2.y - b1.y);
      if (l1 < 1e-4 || l2 < 1e-4) continue;
      const cosT = Math.max(
        -1,
        Math.min(1, ((a2.x - a1.x) * (b2.x - b1.x) + (a2.y - a1.y) * (b2.y - b1.y)) / (l1 * l2)),
      );
      const turnDeg = (Math.acos(cosT) * 180) / Math.PI;
      if (turnDeg < 18 || turnDeg > 155) continue;

      const inter = lineIntersection(a1, a2, b1, b2);
      if (!inter) continue;
      if (Math.hypot(inter.x - pGapStart.x, inter.y - pGapStart.y) > maxCornerSnapDist) continue;
      if (Math.hypot(inter.x - pGapEnd.x, inter.y - pGapEnd.y) > maxCornerSnapDist) continue;

      snappedPts[runEnd] = inter;
      const toRemove: number[] = [];
      for (let off = 0; off < steps; off++) {
        toRemove.push((k + off) % cm);
      }
      toRemove.sort((u, v) => v - u);
      for (const rIdx of toRemove) {
        indices.splice(rIdx, 1);
        isStraight.splice(rIdx, 1);
        snappedPts.splice(rIdx, 1);
      }
      collapsed = true;
      break;
    }
  }

  const mAfter = indices.length;
  const tanHalfDeg = Math.tan((0.5 * Math.PI) / 180);
  for (let k = 0; k < mAfter; k++) {
    if (!isStraight[k]) continue;
    const nk = (k + 1) % mAfter;
    const p0 = snappedPts[k];
    const p1 = snappedPts[nk];
    const dx = p1.x - p0.x;
    const dy = p1.y - p0.y;
    const adx = Math.abs(dx);
    const ady = Math.abs(dy);
    if (adx > 1e-4 && ady <= adx * tanHalfDeg) {
      const yMid = 0.5 * (p0.y + p1.y);
      p0.y = yMid;
      p1.y = yMid;
    } else if (ady > 1e-4 && adx <= ady * tanHalfDeg) {
      const xMid = 0.5 * (p0.x + p1.x);
      p0.x = xMid;
      p1.x = xMid;
    }
  }

  const cornerWin = Math.max(3.5, Math.min(14, 3.2 * upscaleFactor));
  const sharpCorners = new Set<number>(findSharpCorners(pts, 25, true, cornerWin));
  const anyStraight = isStraight.some(Boolean);

  const rawOps: FittedCurveOp[] = [];
  let startPt: Point;

  if (!anyStraight && sharpCorners.size === 0) {
    const half = Math.floor(n / 2);
    const kSpan = Math.max(1, Math.min(4, Math.floor(n / 12)));
    const t0 = unitVec(pts[kSpan].x - pts[n - kSpan].x, pts[kSpan].y - pts[n - kSpan].y);
    const tHalf = unitVec(
      pts[(half + kSpan) % n].x - pts[(half - kSpan + n) % n].x,
      pts[(half + kSpan) % n].y - pts[(half - kSpan + n) % n].y,
    );
    startPt = pts[0];
    rawOps.push(
      ...fitContourSegment(pts.slice(0, half + 1), curveFitTol, 0, 6, [
        t0,
        { x: -tHalf.x, y: -tHalf.y },
      ]),
      ...fitContourSegment([...pts.slice(half), pts[0]], curveFitTol, 0, 6, [
        tHalf,
        { x: -t0.x, y: -t0.y },
      ]),
    );
  } else if (!anyStraight) {
    const sortedSc = Array.from(sharpCorners).sort((a, b) => a - b);
    const startC = sortedSc[0];
    const ptsRot = [...pts.slice(startC), ...pts.slice(0, startC)];
    const cornersRot = sortedSc.map((c) => (c - startC + n) % n).sort((a, b) => a - b);
    startPt = ptsRot[0];
    for (let ci = 0; ci < cornersRot.length; ci++) {
      const a = cornersRot[ci];
      const b = cornersRot[(ci + 1) % cornersRot.length];
      const span = b > a ? ptsRot.slice(a, b + 1) : [...ptsRot.slice(a), ...ptsRot.slice(0, b + 1)];
      rawOps.push(...fitContourSegment(span, curveFitTol, 0, 6));
    }
  } else {
    const firstS = isStraight.indexOf(true);
    const rotIndices = firstS > 0 ? [...indices.slice(firstS), ...indices.slice(0, firstS)] : indices;
    const rotStraight =
      firstS > 0 ? [...isStraight.slice(firstS), ...isStraight.slice(0, firstS)] : isStraight;
    const rotSnapped =
      firstS > 0 ? [...snappedPts.slice(firstS), ...snappedPts.slice(0, firstS)] : snappedPts;

    startPt = rotSnapped[0];
    let k = 0;
    while (k < mAfter) {
      if (rotStraight[k]) {
        rawOps.push({ kind: 'L', p: rotSnapped[(k + 1) % mAfter] });
        k++;
      } else {
        const runStartK = k;
        while (k < mAfter && !rotStraight[k]) k++;
        const runEndK = k % mAfter;
        const idxStart = rotIndices[runStartK];
        const idxEnd = rotIndices[runEndK];
        const curvePts = sliceCyclic(pts, idxStart, idxEnd);
        if (curvePts.length >= 2) {
          curvePts[0] = rotSnapped[runStartK];
          curvePts[curvePts.length - 1] = rotSnapped[runEndK];
          const internalSplits: number[] = [];
          for (let pos = 4; pos < curvePts.length - 4; pos++) {
            const origIdx = (idxStart + pos) % n;
            if (sharpCorners.has(origIdx)) internalSplits.push(pos);
          }
          const splitBounds = [0, ...internalSplits, curvePts.length - 1];
          for (let si = 0; si < splitBounds.length - 1; si++) {
            const subSpan = curvePts.slice(splitBounds[si], splitBounds[si + 1] + 1);
            rawOps.push(...fitContourSegment(subSpan, curveFitTol, 0, 6));
          }
        }
      }
    }
  }

  const mergedOps: FittedCurveOp[] = [];
  for (const op of rawOps) {
    if (op.kind === 'L' && mergedOps.length > 0 && mergedOps[mergedOps.length - 1].kind === 'L') {
      const prevEnd = mergedOps[mergedOps.length - 1].p;
      const prevStart = mergedOps.length >= 2 ? mergedOps[mergedOps.length - 2].p : startPt;
      const nxtEnd = op.p;
      const v1x = prevEnd.x - prevStart.x;
      const v1y = prevEnd.y - prevStart.y;
      const v2x = nxtEnd.x - prevEnd.x;
      const v2y = nxtEnd.y - prevEnd.y;
      const l1 = Math.hypot(v1x, v1y);
      const l2 = Math.hypot(v2x, v2y);
      if (l1 > 1e-4 && l2 > 1e-4) {
        const cosT = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (l1 * l2)));
        const turnDeg = (Math.acos(cosT) * 180) / Math.PI;
        if (turnDeg < 0.5 && perpendicularDistance(prevEnd, prevStart, nxtEnd) <= 0.3) {
          mergedOps[mergedOps.length - 1] = { kind: 'L', p: nxtEnd };
          continue;
        }
      }
    }
    mergedOps.push(op);
  }

  let curFx = formatCoord(startPt.x * scaleMm, decimals);
  let curFy = formatCoord(startPt.y * scaleMm, decimals);
  const cmds: string[] = [`M${curFx} ${curFy}`];
  let bezierCount = 0;
  let lineCount = 0;

  for (const op of mergedOps) {
    if (op.kind === 'L') {
      const nx = formatCoord(op.p.x * scaleMm, decimals);
      const ny = formatCoord(op.p.y * scaleMm, decimals);
      if (nx === curFx && ny === curFy) continue;
      if (ny === curFy) cmds.push(`H${nx}`);
      else if (nx === curFx) cmds.push(`V${ny}`);
      else cmds.push(`L${nx} ${ny}`);
      curFx = nx;
      curFy = ny;
      lineCount++;
    } else {
      const nx = formatCoord(op.p.x * scaleMm, decimals);
      const ny = formatCoord(op.p.y * scaleMm, decimals);
      cmds.push(
        `C${formatCoord(op.cp1.x * scaleMm, decimals)} ${formatCoord(op.cp1.y * scaleMm, decimals)} ` +
          `${formatCoord(op.cp2.x * scaleMm, decimals)} ${formatCoord(op.cp2.y * scaleMm, decimals)} ` +
          `${nx} ${ny}`,
      );
      curFx = nx;
      curFy = ny;
      bezierCount++;
    }
  }
  cmds.push('Z');
  return { d: cmds.join(''), bezierCount, arcCount: 0, lineCount };
}

function vectorizeSingleColorContours(
  rawContours: Point[][],
  fillHex: string,
  scaleMm: number,
  minAreaUpscaled: number,
  minPerimUpscaled: number,
  upscaleFactor: number,
  decimals: number,
): {
  compoundPath: CncPath | null;
  bezierCount: number;
  arcCount: number;
  lineCount: number;
  embeddedHoleCount: number;
  filteredNoiseCount: number;
} {
  let filteredNoiseCount = 0;
  const validLoops: Array<{ pts: Point[]; area: number }> = [];

  for (const pts of rawContours) {
    const perim = perimeter(pts, true);
    const area = polygonArea(pts);
    if (pts.length < 4 || area < minAreaUpscaled || perim < minPerimUpscaled) {
      filteredNoiseCount++;
      continue;
    }
    validLoops.push({ pts, area });
  }

  if (validLoops.length === 0) {
    return {
      compoundPath: null,
      bezierCount: 0,
      arcCount: 0,
      lineCount: 0,
      embeddedHoleCount: 0,
      filteredNoiseCount,
    };
  }

  const numLoops = validLoops.length;
  const subpaths: string[] = [];
  let bezierCount = 0;
  let arcCount = 0;
  let lineCount = 0;
  let embeddedHoleCount = 0;

  for (let i = 0; i < numLoops; i++) {
    const { pts, area } = validLoops[i];
    const probe = pts[0];
    let encCount = 0;
    for (let j = 0; j < numLoops; j++) {
      if (i === j || validLoops[j].area <= area) continue;
      if (pointInPolygon(probe, validLoops[j].pts)) encCount++;
    }
    if (encCount % 2 === 1) embeddedHoleCount++;

    const fitted = fitClosedContourHybrid(pts, scaleMm, decimals, upscaleFactor);
    if (fitted.d) {
      subpaths.push(fitted.d);
      bezierCount += fitted.bezierCount;
      arcCount += fitted.arcCount;
      lineCount += fitted.lineCount;
    }
  }

  if (subpaths.length === 0) {
    return {
      compoundPath: null,
      bezierCount: 0,
      arcCount: 0,
      lineCount: 0,
      embeddedHoleCount: 0,
      filteredNoiseCount,
    };
  }

  return {
    compoundPath: {
      d: subpaths.join(' '),
      layer: 'outer_perimeter',
      fill: fillHex,
      fillRule: 'evenodd',
      stroke: 'none',
    },
    bezierCount,
    arcCount,
    lineCount,
    embeddedHoleCount,
    filteredNoiseCount,
  };
}

function vectorizeContourLogoMode(
  preprocessed: CncPreprocessResult,
  scaleMm: number,
  minAreaPx2: number,
  maxColors: number,
  decimals: number,
): {
  outerPaths: CncPath[];
  bezierCount: number;
  arcCount: number;
  lineCount: number;
  embeddedHoleCount: number;
  filteredNoiseCount: number;
  paletteColors: string[];
} {
  const minAreaUpscaled = Math.max(4, minAreaPx2 * preprocessed.upscaleFactor * preprocessed.upscaleFactor);
  const minPerimUpscaled = Math.max(8, 2.8 * Math.sqrt(minAreaUpscaled));

  const outerPaths: CncPath[] = [];
  let bezierCount = 0;
  let arcCount = 0;
  let lineCount = 0;
  let embeddedHoleCount = 0;
  let filteredNoiseCount = 0;
  const paletteColors: string[] = [];

  if (preprocessed.isColorImage && preprocessed.smoothedRgb) {
    const quant = quantizeDominantColors(
      preprocessed.smoothedRgb,
      preprocessed.width,
      preprocessed.height,
      maxColors,
      minAreaPx2,
      preprocessed.upscaleFactor,
    );

    const isSingleDark =
      quant.clusters.length === 1 && quant.clusters[0].hex === '#000000';

    if (!isSingleDark && quant.clusters.length >= 1) {
      for (let cIdx = 0; cIdx < quant.clusters.length; cIdx++) {
        const cluster = quant.clusters[cIdx];
        const field = buildColorDistanceField(
          preprocessed.smoothedRgb,
          preprocessed.width,
          preprocessed.height,
          cIdx,
          quant.clusters,
          quant.bgColor,
        );
        const rawContours = findSubpixelContours(
          field,
          preprocessed.width,
          preprocessed.height,
          0,
          -100,
        );
        const layerOut = vectorizeSingleColorContours(
          rawContours,
          cluster.hex,
          scaleMm,
          minAreaUpscaled,
          minPerimUpscaled,
          preprocessed.upscaleFactor,
          decimals,
        );
        bezierCount += layerOut.bezierCount;
        arcCount += layerOut.arcCount;
        lineCount += layerOut.lineCount;
        embeddedHoleCount += layerOut.embeddedHoleCount;
        filteredNoiseCount += layerOut.filteredNoiseCount;
        if (layerOut.compoundPath) {
          outerPaths.push(layerOut.compoundPath);
          paletteColors.push(cluster.hex);
        }
      }

      if (outerPaths.length > 0) {
        return {
          outerPaths,
          bezierCount,
          arcCount,
          lineCount,
          embeddedHoleCount,
          filteredNoiseCount,
          paletteColors,
        };
      }
    }
  }

  const rawContours = findSubpixelContours(
    preprocessed.inkField,
    preprocessed.width,
    preprocessed.height,
    preprocessed.isoLevel,
    0,
  );
  const monoOut = vectorizeSingleColorContours(
    rawContours,
    '#000000',
    scaleMm,
    minAreaUpscaled,
    minPerimUpscaled,
    preprocessed.upscaleFactor,
    decimals,
  );
  if (monoOut.compoundPath) {
    outerPaths.push(monoOut.compoundPath);
    paletteColors.push('#000000');
  }

  return {
    outerPaths,
    bezierCount: monoOut.bezierCount,
    arcCount: monoOut.arcCount,
    lineCount: monoOut.lineCount,
    embeddedHoleCount: monoOut.embeddedHoleCount,
    filteredNoiseCount: filteredNoiseCount + monoOut.filteredNoiseCount,
    paletteColors,
  };
}

export function vectorizeCncRaster(
  source: RasterBuffer,
  targetWidthMm = 100,
  mode: EngineMode = 'auto',
  cachedPreprocessed?: CncPreprocessResult,
  options: VectorizeOptions = {},
): CncVectorResult {
  if (!(targetWidthMm > 0)) {
    throw new Error('Target Physical Width (mm) must be greater than 0.');
  }
  const t0 = performance.now();

  const minAreaPx2 = Math.max(0, options.minAreaPx2 ?? computeAutoMinAreaPx2(source.width, source.height));
  const maxColors = Math.max(1, Math.min(12, options.maxColors ?? 6));
  const angleSnap = options.angleSnap ?? true;
  const snapHoleDiameters = options.snapHoleDiameters ?? true;
  const polygonalToleranceMm = Math.max(0.01, options.polygonalToleranceMm ?? 0.05);
  const symmetryMode: SymmetryMode = options.symmetryMode ?? 'none';
  const kerfMm = Math.max(0.05, options.kerfMm ?? 0.2);
  const minBridgeMm = Math.max(0.1, options.minBridgeMm ?? 1.0);
  const minHoleMm = Math.max(0.1, options.minHoleMm ?? 0.8);

  const preprocessed =
    cachedPreprocessed &&
    (options.smoothingRadiusPx === undefined ||
      Math.abs(cachedPreprocessed.smoothingRadiusPx - options.smoothingRadiusPx) < 1e-4)
      ? cachedPreprocessed
      : preprocessForCnc(source, 2400, 2600, options.smoothingRadiusPx);
  const smoothingRadiusPx = preprocessed.smoothingRadiusPx;

  const distinctColorCount =
    mode === 'auto' && preprocessed.isColorImage && preprocessed.smoothedRgb
      ? countDistinctForegroundColors(
          preprocessed.smoothedRgb,
          preprocessed.width,
          preprocessed.height,
          preprocessed.upscaleFactor,
        )
      : 1;

  const resolvedMode: ResolvedMode =
    mode === 'auto'
      ? detectEngineMode(
          preprocessed.binaryMask,
          preprocessed.edt,
          preprocessed.width,
          preprocessed.height,
          preprocessed.isColorImage,
          distinctColorCount,
        )
      : mode;

  const decimals = resolvedMode === 'contour_logo' ? 2 : 3;
  const scaleMm = targetWidthMm / preprocessed.width;
  const heightMm = preprocessed.height * scaleMm;

  let outerCircles: CncCircle[] = [];
  let outerPaths: CncPath[] = [];
  let pocketCircles: CncCircle[] = [];
  let pocketPaths: CncPath[] = [];
  let centerlinePaths: CncPath[] = [];
  let arcCount = 0;
  let bezierCount = 0;
  let lineCount = 0;
  let dedupedSegments = 0;
  let embeddedHoleCount = 0;
  let filteredNoiseCount = 0;
  let paletteColors: string[] = [];

  if (resolvedMode === 'contour_logo') {
    const contourOut = vectorizeContourLogoMode(
      preprocessed,
      scaleMm,
      minAreaPx2,
      maxColors,
      decimals,
    );
    outerPaths = contourOut.outerPaths;
    bezierCount = contourOut.bezierCount;
    arcCount = contourOut.arcCount;
    lineCount = contourOut.lineCount;
    embeddedHoleCount = contourOut.embeddedHoleCount;
    filteredNoiseCount = contourOut.filteredNoiseCount;
    paletteColors = contourOut.paletteColors;
  } else if (resolvedMode === 'polygonal_fretwork') {
    const polyOut = vectorizePolygonalFretworkMode(
      preprocessed,
      scaleMm,
      minAreaPx2,
      decimals,
      polygonalToleranceMm,
      angleSnap,
      snapHoleDiameters,
    );
    outerCircles = polyOut.outerCircles;
    outerPaths = polyOut.outerPaths;
    pocketCircles = polyOut.pocketCircles;
    pocketPaths = polyOut.pocketPaths;
    arcCount = polyOut.arcCount;
    lineCount = polyOut.lineCount;
    filteredNoiseCount = polyOut.filteredNoiseCount;
  } else {
    // Stage 2A (CAD Centerline): EDT ridge extraction + spur pruning + primitives + hidden lines
    const skel = extractEdtRidgeSkeleton(
      preprocessed.binaryMask,
      preprocessed.edt,
      preprocessed.width,
      preprocessed.height,
    );
    const rawChains = extractSkeletonChains(skel, preprocessed.width, preprocessed.height);
    const minSpurLenPx = Math.min(12 * preprocessed.upscaleFactor, 1.5 / Math.max(1e-5, scaleMm));
    const chains = pruneSkeletonSpurs(rawChains, minSpurLenPx);

    const minAreaUpscaled = minAreaPx2 * preprocessed.upscaleFactor * preprocessed.upscaleFactor;
    const minClosedPerimPx =
      minAreaPx2 > 0
        ? Math.max(8, 2.5 * Math.sqrt(minAreaUpscaled))
        : Math.max(6, 4 * preprocessed.upscaleFactor);
    const minOpenLenPx = Math.max(6, 3.5 * preprocessed.upscaleFactor);

    const closedLoops: Array<{ points: Point[]; area: number }> = [];
    const openChains: Point[][] = [];

    for (const chain of chains) {
      const refined = refineSkeletonChainSubpixel(
        chain.points,
        chain.closed,
        preprocessed.edt,
        preprocessed.inkField,
        preprocessed.width,
        preprocessed.height,
      );
      const len = perimeter(refined, chain.closed);
      if (chain.closed) {
        const area = polygonArea(refined);
        if (refined.length < 4 || area < minAreaUpscaled || len < minClosedPerimPx) {
          filteredNoiseCount++;
          continue;
        }
        closedLoops.push({ points: refined, area });
      } else {
        if (len < minOpenLenPx) {
          filteredNoiseCount++;
          continue;
        }
        openChains.push(refined);
      }
    }

    // Topological nesting depth to separate outer_perimeter (even depth) vs inner_pockets (odd depth)
    closedLoops.sort((a, b) => b.area - a.area);
    const loopDepths = new Int32Array(closedLoops.length);
    for (let i = 0; i < closedLoops.length; i++) {
      const probe = closedLoops[i].points[0];
      let d = 0;
      for (let j = 0; j < i; j++) {
        if (pointInPolygon(probe, closedLoops[j].points)) d++;
      }
      loopDepths[i] = d;
    }

    const epsClosed = Math.max(1.4, 0.9 * preprocessed.upscaleFactor);
    const epsOpen = Math.max(1.2, 0.8 * preprocessed.upscaleFactor);

    interface PendingCadPoly {
      kind: 'closed' | 'open';
      pts: Point[];
      isOuter?: boolean;
      layer: CncLayerName;
      dashed?: boolean;
    }
    const pendingCadPolys: PendingCadPoly[] = [];

    for (let idx = 0; idx < closedLoops.length; idx++) {
      const { points } = closedLoops[idx];
      const isOuter = loopDepths[idx] === 0;
      const layer: CncLayerName = isOuter ? 'outer_perimeter' : 'inner_pockets';
      const winding: 'ccw' | 'cw' = isOuter ? 'ccw' : 'cw';

      const smoothPoly = approxPolyDp(
        points,
        true,
        Math.max(0.75, 0.45 * preprocessed.upscaleFactor),
      );
      const smoothArea = polygonArea(smoothPoly);
      const smoothPerim = perimeter(smoothPoly, true);
      const circularity =
        smoothPerim > 0 ? (4 * Math.PI * smoothArea) / (smoothPerim * smoothPerim) : 0;

      if (circularity > 0.9) {
        const fit = fitCircleTaubin(points);
        if (fit && fit.maxError <= Math.max(2.2, fit.r * 0.05)) {
          let rMm = fit.r * scaleMm;
          if (snapHoleDiameters && !isOuter) {
            rMm = snapMetricHoleDiameter(rMm, 0.15).radiusMm;
          }
          const circle: CncCircle = {
            cx: fit.cx * scaleMm,
            cy: fit.cy * scaleMm,
            r: rMm,
            layer,
          };
          if (isOuter) outerCircles.push(circle);
          else pocketCircles.push(circle);
          continue;
        }
      }

      const built = buildPathWithArcs(
        points,
        true,
        scaleMm,
        epsClosed,
        preprocessed.upscaleFactor,
        decimals,
        angleSnap,
        winding,
        false, // Ban Cubic Beziers in CAD Centerline mode
      );
      if (built.polyPoints && built.polyPoints.length >= 3) {
        pendingCadPolys.push({ kind: 'closed', pts: built.polyPoints, isOuter, layer });
      } else {
        arcCount += built.arcCount;
        bezierCount += built.bezierCount;
        lineCount += built.lineCount;
        if (built.d) {
          if (isOuter) outerPaths.push({ d: built.d, layer });
          else pocketPaths.push({ d: built.d, layer });
        }
      }
    }

    const classifiedOpen = classifyDashedHiddenChains(openChains, scaleMm);
    const rawCenterlines: CncPath[] = [];
    for (const ch of classifiedOpen) {
      const built = buildPathWithArcs(
        ch.pointsPx,
        false,
        scaleMm,
        epsOpen,
        preprocessed.upscaleFactor,
        decimals,
        angleSnap,
        undefined,
        false, // Ban Cubic Beziers in CAD Centerline mode
      );
      if (built.polyPoints && built.polyPoints.length >= 2) {
        pendingCadPolys.push({
          kind: 'open',
          pts: built.polyPoints,
          layer: 'centerlines_score',
          dashed: ch.dashed,
        });
      } else {
        arcCount += built.arcCount;
        bezierCount += built.bezierCount;
        lineCount += built.lineCount;
        if (built.d) {
          rawCenterlines.push({
            d: built.d,
            layer: 'centerlines_score',
            dashed: ch.dashed,
          });
        }
      }
    }

    if (pendingCadPolys.length > 0) {
      const aligned = alignGlobalCollinearPolygons(
        pendingCadPolys.map((p) => ({ pts: p.pts, closed: p.kind === 'closed' })),
        scaleMm,
        angleSnap,
        Math.max(4.0, 2.0 * preprocessed.upscaleFactor),
      );
      for (let i = 0; i < pendingCadPolys.length; i++) {
        const meta = pendingCadPolys[i];
        const resPoly = polygonToPathD(aligned[i], scaleMm, meta.kind === 'closed', decimals);
        lineCount += resPoly.lineCount;
        if (resPoly.d) {
          if (meta.kind === 'closed') {
            if (meta.isOuter) outerPaths.push({ d: resPoly.d, layer: meta.layer });
            else pocketPaths.push({ d: resPoly.d, layer: meta.layer });
          } else {
            rawCenterlines.push({ d: resPoly.d, layer: meta.layer, dashed: meta.dashed });
          }
        }
      }
    }

    const dedup = deduplicateCenterlinePaths(
      [...outerPaths, ...pocketPaths],
      rawCenterlines,
      0.02,
    );
    centerlinePaths = dedup.paths;
    dedupedSegments = dedup.dedupedCount;
  }

  // Optional symmetry mirroring across X / Y / Quad axes (with 0.05 mm seam welding)
  if (symmetryMode !== 'none' && resolvedMode !== 'contour_logo') {
    const sym = applySymmetryMode({
      symmetryMode,
      widthMm: Number(formatCoord(targetWidthMm, decimals)),
      heightMm: Number(formatCoord(heightMm, decimals)),
      decimals,
      outerCircles,
      outerPaths,
      pocketCircles,
      pocketPaths,
      centerlinePaths,
    });
    outerCircles = sym.outerCircles;
    outerPaths = sym.outerPaths;
    pocketCircles = sym.pocketCircles;
    pocketPaths = sym.pocketPaths;
    centerlinePaths = sym.centerlinePaths;
    // Recount line segments accurately after symmetry mirroring
    lineCount = [...outerPaths, ...pocketPaths, ...centerlinePaths].reduce(
      (sum, p) => sum + countPathLineCommands(p.d),
      0,
    );
  }

  const validation = validateCamManufacturability({
    outerCircles,
    outerPaths,
    pocketCircles,
    pocketPaths,
    kerfMm,
    minBridgeMm,
    minHoleMm,
    isFilledGraphicMode: resolvedMode === 'contour_logo',
  });

  const widthMmRounded = Number(formatCoord(targetWidthMm, decimals));
  const heightMmRounded = Number(formatCoord(heightMm, decimals));
  const svg = serializeCncSvg({
    widthMm: widthMmRounded,
    heightMm: heightMmRounded,
    outerCircles,
    outerPaths,
    pocketCircles,
    pocketPaths,
    centerlinePaths,
    decimals,
  });

  const elapsedMs = performance.now() - t0;

  return {
    svg,
    widthMm: widthMmRounded,
    heightMm: heightMmRounded,
    pixelWidth: preprocessed.width,
    pixelHeight: preprocessed.height,
    originalWidth: preprocessed.originalWidth,
    originalHeight: preprocessed.originalHeight,
    upscaleFactor: preprocessed.upscaleFactor,
    requestedMode: mode,
    resolvedMode,
    outerCount: outerCircles.length + outerPaths.length,
    holeCount:
      resolvedMode === 'contour_logo'
        ? embeddedHoleCount
        : pocketCircles.length + pocketPaths.length,
    featureCount: centerlinePaths.length,
    centerlineCount: centerlinePaths.length,
    lineCount,
    circleCount: outerCircles.length + pocketCircles.length,
    arcCount,
    bezierCount,
    dedupedSegments,
    filteredNoiseCount,
    paletteColors,
    otsuThreshold: preprocessed.otsuThreshold,
    smoothingRadiusPx: preprocessed.smoothingRadiusPx,
    minAreaPx2,
    symmetryMode,
    validation,
    svgBytes: new TextEncoder().encode(svg).length,
    elapsedMs,
    preprocessed,
  };
}
