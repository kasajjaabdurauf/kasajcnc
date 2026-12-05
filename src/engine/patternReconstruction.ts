import { Point } from './types';

export interface NormalizeRepeatedShapesOptions {
  upscaleFactor?: number;
  scaleMm?: number;
  maxRmsPx?: number;
  maxHausdorffPx?: number;
}

export interface PatternClusterSummary {
  id: string;
  memberCount: number;
  replacedCount: number;
  exemplarIndex: number;
  exemplarVertexCount: number;
  exemplarCentroidMm: Point;
  exemplarBboxMm: { width: number; height: number };
  avgSimilarityPct: number;
  meanRmsMm: number;
  maxDeviationMm: number;
  acceptedMemberIndices: number[];
}

export interface PatternRejectedCandidate {
  seedIndex: number;
  candidateIndex: number;
  candidateCentroidMm: Point;
  areaRatio: number;
  perimRatio: number;
  rmsMm: number;
  reason: string;
}

export interface PatternReconstructionReport {
  enabled: boolean;
  clusterCount: number;
  replacedCount: number;
  totalAnalyzedShapes: number;
  clusters: PatternClusterSummary[];
  rejectedCandidates: PatternRejectedCandidate[];
}

export interface NormalizeRepeatedShapesResult {
  polys: Point[][];
  clusterCount: number;
  replacedCount: number;
  report: PatternReconstructionReport;
}

function signedAreaLocal(pts: Point[]): number {
  if (pts.length < 3) return 0;
  let area = 0;
  for (let i = 0; i < pts.length; i++) {
    const p1 = pts[i];
    const p2 = pts[(i + 1) % pts.length];
    area += p1.x * p2.y - p2.x * p1.y;
  }
  return area * 0.5;
}

function ensureWindingLocal(pts: Point[], desired: 'ccw' | 'cw'): Point[] {
  if (pts.length < 3) return pts;
  const s = signedAreaLocal(pts);
  if (Math.abs(s) < 1e-9) return pts;
  const isCcw = s < 0;
  if ((desired === 'ccw' && !isCcw) || (desired === 'cw' && isCcw)) {
    return [...pts].reverse();
  }
  return pts;
}

function pointToSegDistSq(p: Point, a: Point, b: Point): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-8) return (p.x - a.x) ** 2 + (p.y - a.y) ** 2;
  const t = Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq));
  const px = a.x + t * dx;
  const py = a.y + t * dy;
  return (p.x - px) ** 2 + (p.y - py) ** 2;
}

function resampleClosedPolygonUniform(pts: Point[], count = 64): Point[] {
  const n = pts.length;
  if (n === 0) return [];
  if (n === 1) return Array.from({ length: count }, () => ({ x: pts[0].x, y: pts[0].y }));
  const cum = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    cum[i + 1] = cum[i] + Math.hypot(b.x - a.x, b.y - a.y);
  }
  const total = cum[n];
  if (total < 1e-6) return Array.from({ length: count }, () => ({ x: pts[0].x, y: pts[0].y }));
  const out: Point[] = [];
  let seg = 0;
  for (let k = 0; k < count; k++) {
    const target = (k / count) * total;
    while (seg + 1 < n && cum[seg + 1] < target) seg++;
    const segLen = Math.max(1e-8, cum[seg + 1] - cum[seg]);
    const t = Math.max(0, Math.min(1, (target - cum[seg]) / segLen));
    const a = pts[seg];
    const b = pts[(seg + 1) % n];
    out.push({ x: a.x + t * (b.x - a.x), y: a.y + t * (b.y - a.y) });
  }
  return out;
}

function measureSymmetricPolyError(
  aSamples: Point[],
  aPoly: Point[],
  bSamples: Point[],
  bPoly: Point[],
): { rms: number; max: number } {
  let sumSq = 0;
  let maxD = 0;
  const total = aSamples.length + bSamples.length;
  for (const p of aSamples) {
    let bestSq = Infinity;
    for (let i = 0; i < bPoly.length; i++) {
      const dSq = pointToSegDistSq(p, bPoly[i], bPoly[(i + 1) % bPoly.length]);
      if (dSq < bestSq) bestSq = dSq;
    }
    sumSq += bestSq;
    const d = Math.sqrt(bestSq);
    if (d > maxD) maxD = d;
  }
  for (const p of bSamples) {
    let bestSq = Infinity;
    for (let i = 0; i < aPoly.length; i++) {
      const dSq = pointToSegDistSq(p, aPoly[i], aPoly[(i + 1) % aPoly.length]);
      if (dSq < bestSq) bestSq = dSq;
    }
    sumSq += bestSq;
    const d = Math.sqrt(bestSq);
    if (d > maxD) maxD = d;
  }
  return {
    rms: Math.sqrt(sumSq / Math.max(1, total)),
    max: maxD,
  };
}

/**
 * Guarded Repeated-Shape Normalization & Pattern Reconstruction:
 * Clusters closed pattern polygons that match under rigid 2D translation + continuous rotation
 * with verified uniform scale, area/compactness agreement, and tight RMS/Hausdorff contour error.
 * Never forces replacements on mismatched geometry; returns structured cluster + rejected inspection metrics.
 */
export function normalizeRepeatedShapes(
  polys: Point[][],
  options: NormalizeRepeatedShapesOptions = {},
): NormalizeRepeatedShapesResult {
  const out = polys.map((pts) => pts.map((p) => ({ x: p.x, y: p.y })));
  const scaleMm = options.scaleMm ?? 1.0;

  if (out.length < 2) {
    return {
      polys: out,
      clusterCount: 0,
      replacedCount: 0,
      report: {
        enabled: true,
        clusterCount: 0,
        replacedCount: 0,
        totalAnalyzedShapes: out.length,
        clusters: [],
        rejectedCandidates: [],
      },
    };
  }

  const upscaleFactor = options.upscaleFactor ?? 1.0;
  const SAMPLE_N = 64;

  interface ShapeDescriptor {
    idx: number;
    pts: Point[];
    samples: Point[];
    centered: Point[];
    cx: number;
    cy: number;
    widthPx: number;
    heightPx: number;
    area: number;
    signedArea: number;
    perim: number;
    compactness: number;
    charRad: number;
    lenMajor: number;
    lenMinor: number;
  }

  const descs: Array<ShapeDescriptor | null> = out.map((pts, idx) => {
    if (pts.length < 3) return null;
    const rawSignedArea = signedAreaLocal(pts);
    const area = Math.abs(rawSignedArea);
    const normPts = ensureWindingLocal(pts, 'ccw');
    let perim = 0;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < normPts.length; i++) {
      const a = normPts[i];
      const b = normPts[(i + 1) % normPts.length];
      if (a.x < minX) minX = a.x;
      if (a.x > maxX) maxX = a.x;
      if (a.y < minY) minY = a.y;
      if (a.y > maxY) maxY = a.y;
      perim += Math.hypot(b.x - a.x, b.y - a.y);
    }
    if (area < 4 || perim < 6) return null;

    const samples = resampleClosedPolygonUniform(normPts, SAMPLE_N);
    let cx = 0;
    let cy = 0;
    for (const p of samples) {
      cx += p.x;
      cy += p.y;
    }
    cx /= SAMPLE_N;
    cy /= SAMPLE_N;

    const centered = samples.map((p) => ({ x: p.x - cx, y: p.y - cy }));
    let cxx = 0;
    let cyy = 0;
    let cxy = 0;
    for (const p of centered) {
      cxx += p.x * p.x;
      cyy += p.y * p.y;
      cxy += p.x * p.y;
    }
    const ang = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
    const ux = Math.cos(ang);
    const uy = Math.sin(ang);
    const vx = -uy;
    const vy = ux;
    let minU = Infinity;
    let maxU = -Infinity;
    let minV = Infinity;
    let maxV = -Infinity;
    for (const p of centered) {
      const u = p.x * ux + p.y * uy;
      const v = p.x * vx + p.y * vy;
      if (u < minU) minU = u;
      if (u > maxU) maxU = u;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const eU = maxU - minU;
    const eV = maxV - minV;

    return {
      idx,
      pts: normPts,
      samples,
      centered,
      cx,
      cy,
      widthPx: maxX - minX,
      heightPx: maxY - minY,
      area,
      signedArea: rawSignedArea,
      perim,
      compactness: (4 * Math.PI * area) / Math.max(1e-6, perim * perim),
      charRad: Math.sqrt(area / Math.PI),
      lenMajor: Math.max(eU, eV),
      lenMinor: Math.min(eU, eV),
    };
  });

  const rejectedCandidates: PatternRejectedCandidate[] = [];

  type AlignOutcome =
    | { matched: true; cosA: number; sinA: number; dx: number; dy: number; rms: number; max: number; areaRatio: number; perimRatio: number }
    | { matched: false; nearMiss: boolean; areaRatio: number; perimRatio: number; rmsPx: number; reason: string };

  const findBestRigidAlignment = (src: ShapeDescriptor, ref: ShapeDescriptor): AlignOutcome => {
    const areaRatio = Math.min(src.area, ref.area) / Math.max(src.area, ref.area);
    const perimRatio = Math.min(src.perim, ref.perim) / Math.max(src.perim, ref.perim);
    const majorRatio = Math.min(src.lenMajor, ref.lenMajor) / Math.max(src.lenMajor, ref.lenMajor);
    const minorRatio = Math.min(src.lenMinor, ref.lenMinor) / Math.max(src.lenMinor, ref.lenMinor);
    const compDiff = Math.abs(src.compactness - ref.compactness);

    if (
      areaRatio < 0.88 ||
      perimRatio < 0.9 ||
      majorRatio < 0.9 ||
      minorRatio < 0.9 ||
      compDiff > 0.08
    ) {
      const nearMiss = areaRatio >= 0.72 && perimRatio >= 0.78 && majorRatio >= 0.78;
      let reason = 'descriptor mismatch';
      if (areaRatio < 0.88) reason = `area ratio ${(areaRatio * 100).toFixed(0)}% < 88%`;
      else if (perimRatio < 0.9) reason = `perimeter ratio ${(perimRatio * 100).toFixed(0)}% < 90%`;
      else if (majorRatio < 0.9 || minorRatio < 0.9) reason = 'aspect/extent mismatch';
      else if (compDiff > 0.08) reason = 'shape compactness mismatch';
      return { matched: false, nearMiss, areaRatio, perimRatio, rmsPx: Infinity, reason };
    }

    const srcCentered = src.centered;
    const candidates: Array<{ cosA: number; sinA: number }> = [];
    const pushUniqueRot = (cosA: number, sinA: number) => {
      for (const c of candidates) {
        if (Math.abs(c.cosA - cosA) < 0.008 && Math.abs(c.sinA - sinA) < 0.008) return;
      }
      candidates.push({ cosA, sinA });
    };

    // Exact vertex-aligned Kabsch for sharp polygons (eliminates perimeter-sampling tilt)
    const nV = src.pts.length;
    if (nV >= 3 && nV <= 24 && ref.pts.length === nV) {
      for (let vShift = 0; vShift < nV; vShift++) {
        let a = 0;
        let b = 0;
        for (let k = 0; k < nV; k++) {
          const sp = src.pts[(k + vShift) % nV];
          const rp = ref.pts[k];
          const px = sp.x - src.cx;
          const py = sp.y - src.cy;
          const qx = rp.x - ref.cx;
          const qy = rp.y - ref.cy;
          a += px * qx + py * qy;
          b += px * qy - py * qx;
        }
        const norm = Math.hypot(a, b);
        if (norm >= 1e-8) pushUniqueRot(a / norm, b / norm);
      }
    }

    // Full 1-step perimeter-sample Kabsch search for general/curved contours
    const rankedShifts: Array<{ cosA: number; sinA: number; score: number }> = [];
    for (let shift = 0; shift < SAMPLE_N; shift++) {
      let a = 0;
      let b = 0;
      for (let k = 0; k < SAMPLE_N; k++) {
        const p = srcCentered[(k + shift) % SAMPLE_N];
        const q = ref.centered[k];
        a += p.x * q.x + p.y * q.y;
        b += p.x * q.y - p.y * q.x;
      }
      const norm = Math.hypot(a, b);
      if (norm < 1e-8) continue;
      const cosA = a / norm;
      const sinA = b / norm;
      let errSum = 0;
      for (let k = 0; k < SAMPLE_N; k += 2) {
        const p = srcCentered[(k + shift) % SAMPLE_N];
        const q = ref.centered[k];
        const rx = cosA * p.x - sinA * p.y - q.x;
        const ry = sinA * p.x + cosA * p.y - q.y;
        errSum += rx * rx + ry * ry;
      }
      rankedShifts.push({ cosA, sinA, score: errSum });
    }
    rankedShifts.sort((u, v) => u.score - v.score);
    for (const top of rankedShifts.slice(0, 3)) {
      pushUniqueRot(top.cosA, top.sinA);
    }

    let bestCos = 1;
    let bestSin = 0;
    let bestErr: { rms: number; max: number } = { rms: Infinity, max: Infinity };

    for (const rot of candidates) {
      const alignedSamples = src.samples.map((p) => {
        const x0 = p.x - src.cx;
        const y0 = p.y - src.cy;
        return {
          x: rot.cosA * x0 - rot.sinA * y0 + ref.cx,
          y: rot.sinA * x0 + rot.cosA * y0 + ref.cy,
        };
      });
      const alignedPts = src.pts.map((p) => {
        const x0 = p.x - src.cx;
        const y0 = p.y - src.cy;
        return {
          x: rot.cosA * x0 - rot.sinA * y0 + ref.cx,
          y: rot.sinA * x0 + rot.cosA * y0 + ref.cy,
        };
      });
      const err = measureSymmetricPolyError(alignedSamples, alignedPts, ref.samples, ref.pts);
      if (err.rms < bestErr.rms || (Math.abs(err.rms - bestErr.rms) < 1e-4 && err.max < bestErr.max)) {
        bestErr = err;
        bestCos = rot.cosA;
        bestSin = rot.sinA;
      }
    }

    const refRmsLim = options.maxRmsPx ?? Math.max(0.85 * upscaleFactor, ref.charRad * 0.03);
    const refMaxLim = options.maxHausdorffPx ?? Math.max(1.5 * upscaleFactor, ref.charRad * 0.065);

    if (bestErr.rms > refRmsLim || bestErr.max > refMaxLim) {
      // Check if mirror reflection matches better -> informative diagnostic for chiral shapes
      let isMirror = false;
      const revCentered = [...srcCentered].reverse();
      let minRevErr = Infinity;
      for (let shift = 0; shift < SAMPLE_N; shift += 4) {
        let a = 0;
        let b = 0;
        for (let k = 0; k < SAMPLE_N; k++) {
          const p = revCentered[(k + shift) % SAMPLE_N];
          const q = ref.centered[k];
          a += p.x * q.x + p.y * q.y;
          b += p.x * q.y - p.y * q.x;
        }
        const norm = Math.hypot(a, b);
        if (norm < 1e-8) continue;
        const cosA = a / norm;
        const sinA = b / norm;
        let errSum = 0;
        for (let k = 0; k < SAMPLE_N; k += 2) {
          const p = revCentered[(k + shift) % SAMPLE_N];
          const q = ref.centered[k];
          const rx = cosA * p.x - sinA * p.y - q.x;
          const ry = sinA * p.x + cosA * p.y - q.y;
          errSum += rx * rx + ry * ry;
        }
        const rmsRev = Math.sqrt(errSum / (SAMPLE_N * 0.5));
        if (rmsRev < minRevErr) minRevErr = rmsRev;
      }
      if (minRevErr <= refRmsLim * 1.25 && minRevErr < bestErr.rms * 0.55) {
        isMirror = true;
      }
      return {
        matched: false,
        nearMiss: true,
        areaRatio,
        perimRatio,
        rmsPx: bestErr.rms,
        reason: isMirror
          ? 'mirror reflection / chiral mismatch'
          : `contour RMS ${(bestErr.rms * scaleMm).toFixed(2)}mm / max ${(bestErr.max * scaleMm).toFixed(2)}mm exceeds guard`,
      };
    }

    return {
      matched: true,
      cosA: bestCos,
      sinA: -bestSin,
      dx: src.cx,
      dy: src.cy,
      rms: bestErr.rms,
      max: bestErr.max,
      areaRatio,
      perimRatio,
    };
  };

  const assigned = new Array<boolean>(out.length).fill(false);
  let clusterCount = 0;
  let replacedCount = 0;
  const clusters: PatternClusterSummary[] = [];

  for (let i = 0; i < descs.length; i++) {
    const seed = descs[i];
    if (!seed || assigned[i]) continue;

    const cluster: Array<{
      desc: ShapeDescriptor;
      cosToMember: number;
      sinToMember: number;
      rms: number;
      max: number;
    }> = [{ desc: seed, cosToMember: 1, sinToMember: 0, rms: 0, max: 0 }];

    for (let j = i + 1; j < descs.length; j++) {
      const cand = descs[j];
      if (!cand || assigned[j]) continue;
      const outcome = findBestRigidAlignment(cand, seed);
      if (outcome.matched) {
        cluster.push({
          desc: cand,
          cosToMember: outcome.cosA,
          sinToMember: outcome.sinA,
          rms: outcome.rms,
          max: outcome.max,
        });
      } else if (outcome.nearMiss && rejectedCandidates.length < 24) {
        rejectedCandidates.push({
          seedIndex: seed.idx,
          candidateIndex: cand.idx,
          candidateCentroidMm: {
            x: Number((cand.cx * scaleMm).toFixed(2)),
            y: Number((cand.cy * scaleMm).toFixed(2)),
          },
          areaRatio: Number(outcome.areaRatio.toFixed(3)),
          perimRatio: Number(outcome.perimRatio.toFixed(3)),
          rmsMm: Number.isFinite(outcome.rmsPx) ? Number((outcome.rmsPx * scaleMm).toFixed(3)) : 0,
          reason: outcome.reason,
        });
      }
    }

    if (cluster.length < 2) continue;

    let bestRep = cluster[0];
    for (const m of cluster) {
      if (
        m.desc.pts.length < bestRep.desc.pts.length ||
        (m.desc.pts.length === bestRep.desc.pts.length && m.desc.idx < bestRep.desc.idx)
      ) {
        bestRep = m;
      }
    }

    clusterCount++;
    for (const m of cluster) assigned[m.desc.idx] = true;

    const repPts = bestRep.desc.pts;
    const repSamples = bestRep.desc.samples;
    const repCx = bestRep.desc.cx;
    const repCy = bestRep.desc.cy;

    let clusterReplaced = 0;
    const rmsValsMm: number[] = [];
    let maxDevMm = 0;
    const simScores: number[] = [];

    for (const m of cluster) {
      if (m.desc.idx === bestRep.desc.idx) {
        simScores.push(100);
        continue;
      }
      const cand = m.desc;
      const c1 = bestRep.cosToMember;
      const s1 = -bestRep.sinToMember;
      const c2 = m.cosToMember;
      const s2 = m.sinToMember;
      const cosNet = c2 * c1 - s2 * s1;
      const sinNet = s2 * c1 + c2 * s1;

      let mapped = repPts.map((p) => {
        const x0 = p.x - repCx;
        const y0 = p.y - repCy;
        return {
          x: cosNet * x0 - sinNet * y0 + cand.cx,
          y: sinNet * x0 + cosNet * y0 + cand.cy,
        };
      });
      if (Math.abs(cand.signedArea) > 1e-6) {
        mapped = ensureWindingLocal(mapped, cand.signedArea < 0 ? 'ccw' : 'cw');
      }
      const mappedSamples = repSamples.map((p) => {
        const x0 = p.x - repCx;
        const y0 = p.y - repCy;
        return {
          x: cosNet * x0 - sinNet * y0 + cand.cx,
          y: sinNet * x0 + cosNet * y0 + cand.cy,
        };
      });

      const verifyRmsLim = options.maxRmsPx ?? Math.max(0.85 * upscaleFactor, cand.charRad * 0.03);
      const verifyMaxLim = options.maxHausdorffPx ?? Math.max(1.5 * upscaleFactor, cand.charRad * 0.065);
      const checkErr = measureSymmetricPolyError(mappedSamples, mapped, cand.samples, cand.pts);
      if (checkErr.rms <= verifyRmsLim && checkErr.max <= verifyMaxLim) {
        out[cand.idx] = mapped;
        replacedCount++;
        clusterReplaced++;
        const rmsMm = checkErr.rms * scaleMm;
        const devMm = checkErr.max * scaleMm;
        rmsValsMm.push(rmsMm);
        if (devMm > maxDevMm) maxDevMm = devMm;
        const sim = Math.max(0, Math.min(100, (1 - checkErr.rms / Math.max(1e-4, cand.charRad)) * 100));
        simScores.push(sim);
      } else if (rejectedCandidates.length < 24) {
        rejectedCandidates.push({
          seedIndex: bestRep.desc.idx,
          candidateIndex: cand.idx,
          candidateCentroidMm: {
            x: Number((cand.cx * scaleMm).toFixed(2)),
            y: Number((cand.cy * scaleMm).toFixed(2)),
          },
          areaRatio: Number((Math.min(cand.area, bestRep.desc.area) / Math.max(cand.area, bestRep.desc.area)).toFixed(3)),
          perimRatio: Number((Math.min(cand.perim, bestRep.desc.perim) / Math.max(cand.perim, bestRep.desc.perim)).toFixed(3)),
          rmsMm: Number((checkErr.rms * scaleMm).toFixed(3)),
          reason: 'exemplar transfer residual exceeded guard',
        });
      }
    }

    const avgSim =
      simScores.length > 0 ? simScores.reduce((a, b) => a + b, 0) / simScores.length : 100;
    const meanRms =
      rmsValsMm.length > 0 ? rmsValsMm.reduce((a, b) => a + b, 0) / rmsValsMm.length : 0;

    clusters.push({
      id: `pat-${clusterCount}`,
      memberCount: cluster.length,
      replacedCount: clusterReplaced,
      exemplarIndex: bestRep.desc.idx,
      exemplarVertexCount: repPts.length,
      exemplarCentroidMm: {
        x: Number((repCx * scaleMm).toFixed(2)),
        y: Number((repCy * scaleMm).toFixed(2)),
      },
      exemplarBboxMm: {
        width: Number((bestRep.desc.widthPx * scaleMm).toFixed(2)),
        height: Number((bestRep.desc.heightPx * scaleMm).toFixed(2)),
      },
      avgSimilarityPct: Number(avgSim.toFixed(1)),
      meanRmsMm: Number(meanRms.toFixed(3)),
      maxDeviationMm: Number(maxDevMm.toFixed(3)),
      acceptedMemberIndices: cluster.map((m) => m.desc.idx),
    });
  }

  return {
    polys: out,
    clusterCount,
    replacedCount,
    report: {
      enabled: true,
      clusterCount,
      replacedCount,
      totalAnalyzedShapes: descs.filter(Boolean).length,
      clusters,
      rejectedCandidates,
    },
  };
}
