import {
  ContourEntity,
  ContourSegment,
  getCircularArcSweepRad,
  resolveWorldPrimitives,
  VectorDocument,
} from './vectorDocument';

export interface TextFontCandidate {
  family: string;
  styleTag: string;
  confidencePct: number;
  rationale: string;
}

export interface TextRegionMatch {
  id: string;
  glyphCount: number;
  bboxMm: { minX: number; minY: number; maxX: number; maxY: number; width: number; height: number };
  avgGlyphHeightMm: number;
  meanAspectRatio: number;
  curveRatio: number;
  enclosedCounterRatio: number;
  candidates: TextFontCandidate[];
}

export interface TextFontMatchReport {
  enabled: boolean;
  regionCount: number;
  totalGlyphEntities: number;
  regions: TextRegionMatch[];
  advisoryNote: string;
}

interface GlyphBox {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  width: number;
  height: number;
  cy: number;
  curveLen: number;
  lineLen: number;
  hasCounter: boolean;
  isTypographyTag: boolean;
}

interface FontSignature {
  family: string;
  styleTag: string;
  idealAspect: number;
  idealCurveRatio: number;
  singleStrokeBias: number;
  stencilBias: number;
  description: string;
}

const STANDARD_CNC_FONT_CATALOG: readonly FontSignature[] = [
  {
    family: 'DIN 1451 Engschrift',
    styleTag: 'Condensed Industrial Sans',
    idealAspect: 0.56,
    idealCurveRatio: 0.28,
    singleStrokeBias: 0,
    stencilBias: 0,
    description: 'Tall condensed industrial plate lettering',
  },
  {
    family: 'DIN 1451 Mittelschrift',
    styleTag: 'Standard Engineering Sans',
    idealAspect: 0.72,
    idealCurveRatio: 0.34,
    singleStrokeBias: 0,
    stencilBias: 0,
    description: 'Balanced metric engineering & signage sans',
  },
  {
    family: 'ISO 3098 CAD Simplex',
    styleTag: 'Single-Line Technical',
    idealAspect: 0.68,
    idealCurveRatio: 0.18,
    singleStrokeBias: 1,
    stencilBias: 0,
    description: 'Polygonal/centerline drafting engraving strokes',
  },
  {
    family: 'Eurostile / Microgramma Bold',
    styleTag: 'Squared Techno Display',
    idealAspect: 0.92,
    idealCurveRatio: 0.42,
    singleStrokeBias: 0,
    stencilBias: 0,
    description: 'Wide rounded-square industrial badge glyphs',
  },
  {
    family: 'Helvetica / Arial Geometric',
    styleTag: 'Clean Proportional Sans',
    idealAspect: 0.78,
    idealCurveRatio: 0.52,
    singleStrokeBias: 0,
    stencilBias: 0,
    description: 'Smooth arched logo & display proportions',
  },
  {
    family: 'Stencil Gothic (Bridged)',
    styleTag: 'Laser-Safe Stencil',
    idealAspect: 0.7,
    idealCurveRatio: 0.3,
    singleStrokeBias: 0,
    stencilBias: 1,
    description: 'Zero-island bridged cutout characters',
  },
];

function computeEntityGlyphBox(
  ent: ReturnType<typeof resolveWorldPrimitives>[number],
  maxGlyphWidthMm: number,
  maxGlyphHeightMm: number,
  docWidthMm: number,
  docHeightMm: number,
): GlyphBox | null {
  const isTypo = ent.semantic?.role === 'typography' || Boolean(ent.semantic?.isTypography);
  if (ent.kind === 'line' && !isTypo) return null;

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let curveLen = 0;
  let lineLen = 0;

  const includePt = (x: number, y: number) => {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  };

  const segmentLenMm = (seg: ContourSegment): number => {
    if (seg.kind === 'line') return Math.hypot(seg.to.x - seg.from.x, seg.to.y - seg.from.y);
    if (seg.kind === 'circular_arc') return seg.r * Math.abs(getCircularArcSweepRad(seg));
    return Math.hypot(seg.to.x - seg.from.x, seg.to.y - seg.from.y) * 1.15;
  };

  const scanContour = (cnt: ContourEntity) => {
    for (const seg of cnt.segments) {
      includePt(seg.from.x, seg.from.y);
      includePt(seg.to.x, seg.to.y);
      const len = segmentLenMm(seg);
      if (seg.kind === 'line') {
        lineLen += len;
      } else {
        curveLen += len;
        if (seg.kind === 'cubic_bezier') {
          includePt(seg.cp1.x, seg.cp1.y);
          includePt(seg.cp2.x, seg.cp2.y);
        } else if (seg.kind === 'quadratic_bezier') {
          includePt(seg.cp.x, seg.cp.y);
        }
      }
    }
  };

  if (ent.kind === 'circle') {
    minX = ent.cx - ent.r;
    maxX = ent.cx + ent.r;
    minY = ent.cy - ent.r;
    maxY = ent.cy + ent.r;
    curveLen = 2 * Math.PI * ent.r;
  } else if (ent.kind === 'line') {
    includePt(ent.from.x, ent.from.y);
    includePt(ent.to.x, ent.to.y);
    lineLen = Math.hypot(ent.to.x - ent.from.x, ent.to.y - ent.from.y);
  } else if (ent.kind === 'contour') {
    scanContour(ent);
  } else if (ent.kind === 'compound_path' || ent.kind === 'glyph') {
    for (const sp of ent.subpaths) scanContour(sp);
  } else {
    return null;
  }

  if (!Number.isFinite(minX)) return null;
  const width = maxX - minX;
  const height = maxY - minY;
  if (height < 0.8 || height > maxGlyphHeightMm || width > maxGlyphWidthMm) return null;
  if (!isTypo && width >= docWidthMm * 0.78 && height >= docHeightMm * 0.78) return null;

  return {
    minX,
    minY,
    maxX,
    maxY,
    width,
    height,
    cy: (minY + maxY) * 0.5,
    curveLen,
    lineLen,
    hasCounter:
      (ent.kind === 'compound_path' || ent.kind === 'glyph') && ent.subpaths.length > 1,
    isTypographyTag: isTypo,
  };
}

/**
 * Deterministic offline text-region & font-candidate matcher.
 * Purely advisory — never modifies contours or overwrites custom typography/artwork.
 */
export function detectTextRegionsAndFontMatches(
  doc: VectorDocument,
  enabled = true,
): TextFontMatchReport {
  const advisoryNote =
    'Advisory font match only — custom artwork, logos, and extracted glyph contours stay intact.';
  if (!enabled) {
    return {
      enabled: false,
      regionCount: 0,
      totalGlyphEntities: 0,
      regions: [],
      advisoryNote,
    };
  }

  const world = resolveWorldPrimitives(doc);
  const outerBoxes: GlyphBox[] = [];
  const innerCounterBoxes: GlyphBox[] = [];
  let singleStrokeCount = 0;

  const maxGlyphHeightMm = Math.max(90, doc.heightMm * 0.78);
  const maxGlyphWidthMm = Math.max(90, doc.widthMm * 0.58);

  for (const ent of world) {
    const box = computeEntityGlyphBox(
      ent,
      maxGlyphWidthMm,
      maxGlyphHeightMm,
      doc.widthMm,
      doc.heightMm,
    );
    if (!box) continue;
    const isScore = ent.layer === 'centerlines_score' || ent.layer === 'centerlines';
    const isInner = ent.layer === 'inner_pockets' || ent.layer === 'holes';
    if (isInner && !box.isTypographyTag) {
      innerCounterBoxes.push(box);
      continue;
    }
    const aspect = box.width / Math.max(1e-4, box.height);
    if (aspect < 0.08 || aspect > 3.6) continue;
    if (!box.isTypographyTag && box.height > maxGlyphHeightMm * 0.85) continue;
    if (isScore) singleStrokeCount++;
    outerBoxes.push(box);
  }

  if (outerBoxes.length < 2) {
    return {
      enabled: true,
      regionCount: 0,
      totalGlyphEntities: outerBoxes.length,
      regions: [],
      advisoryNote,
    };
  }

  outerBoxes.sort((a, b) => a.minX - b.minX);
  const visited = new Array<boolean>(outerBoxes.length).fill(false);
  const clusters: GlyphBox[][] = [];

  for (let i = 0; i < outerBoxes.length; i++) {
    if (visited[i]) continue;
    visited[i] = true;
    const cluster: GlyphBox[] = [outerBoxes[i]];
    const queue = [outerBoxes[i]];

    while (queue.length > 0) {
      const cur = queue.pop()!;
      for (let j = 0; j < outerBoxes.length; j++) {
        if (visited[j]) continue;
        const cand = outerBoxes[j];
        const hMin = Math.min(cur.height, cand.height);
        const hMax = Math.max(cur.height, cand.height);
        if (hMax / Math.max(1e-4, hMin) > 1.85) continue;
        const cyDiff = Math.abs(cur.cy - cand.cy);
        const baseDiff = Math.abs(cur.maxY - cand.maxY);
        if (cyDiff > hMax * 0.55 && baseDiff > hMax * 0.35) continue;

        const xGap = Math.max(0, Math.max(cur.minX, cand.minX) - Math.min(cur.maxX, cand.maxX));
        const xOverlap = Math.max(0, Math.min(cur.maxX, cand.maxX) - Math.max(cur.minX, cand.minX));
        if (xOverlap > Math.min(cur.width, cand.width) * 0.65) continue;
        if (xGap <= hMax * 2.4) {
          visited[j] = true;
          cluster.push(cand);
          queue.push(cand);
        }
      }
    }

    const tagged = cluster.filter((b) => b.isTypographyTag).length;
    if (cluster.length >= 3 || (cluster.length >= 2 && tagged >= 2)) {
      clusters.push(cluster);
    }
  }

  const regions: TextRegionMatch[] = clusters.map((cluster, idx) => {
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let sumH = 0;
    let sumAspect = 0;
    let sumCurve = 0;
    let sumLine = 0;
    let counterHits = 0;

    for (const g of cluster) {
      if (g.minX < minX) minX = g.minX;
      if (g.minY < minY) minY = g.minY;
      if (g.maxX > maxX) maxX = g.maxX;
      if (g.maxY > maxY) maxY = g.maxY;
      sumH += g.height;
      sumAspect += g.width / Math.max(1e-4, g.height);
      sumCurve += g.curveLen;
      sumLine += g.lineLen;
      const enclosed =
        g.hasCounter ||
        innerCounterBoxes.some(
          (ic) =>
            ic.minX >= g.minX - 0.1 &&
            ic.maxX <= g.maxX + 0.1 &&
            ic.minY >= g.minY - 0.1 &&
            ic.maxY <= g.maxY + 0.1,
        );
      if (enclosed) counterHits++;
    }

    const glyphCount = cluster.length;
    const avgH = sumH / glyphCount;
    const meanAspect = sumAspect / glyphCount;
    const totalLen = Math.max(1e-4, sumCurve + sumLine);
    const curveRatio = sumCurve / totalLen;
    const enclosedCounterRatio = counterHits / glyphCount;
    const isSingleStroke = singleStrokeCount >= Math.ceil(glyphCount * 0.5);
    const looksStencil = enclosedCounterRatio === 0 && glyphCount >= 4;

    const scored: TextFontCandidate[] = STANDARD_CNC_FONT_CATALOG.map((sig) => {
      const aspectErr = Math.abs(meanAspect - sig.idealAspect);
      const curveErr = Math.abs(curveRatio - sig.idealCurveRatio);
      let score = 96 - aspectErr * 38 - curveErr * 32;
      if (sig.singleStrokeBias === 1) {
        score += isSingleStroke ? 14 : -18;
      } else if (isSingleStroke) {
        score -= 10;
      }
      if (sig.stencilBias === 1) {
        score += looksStencil ? 8 : -16;
      }
      const conf = Math.max(35, Math.min(98, Math.round(score)));
      return {
        family: sig.family,
        styleTag: sig.styleTag,
        confidencePct: conf,
        rationale: `${sig.description} · aspect ${meanAspect.toFixed(2)} · ${(curveRatio * 100).toFixed(0)}% curves`,
      };
    })
      .sort((a, b) => b.confidencePct - a.confidencePct)
      .slice(0, 3);

    return {
      id: `text-region-${idx + 1}`,
      glyphCount,
      bboxMm: {
        minX: Number(minX.toFixed(2)),
        minY: Number(minY.toFixed(2)),
        maxX: Number(maxX.toFixed(2)),
        maxY: Number(maxY.toFixed(2)),
        width: Number((maxX - minX).toFixed(2)),
        height: Number((maxY - minY).toFixed(2)),
      },
      avgGlyphHeightMm: Number(avgH.toFixed(2)),
      meanAspectRatio: Number(meanAspect.toFixed(2)),
      curveRatio: Number(curveRatio.toFixed(2)),
      enclosedCounterRatio: Number(enclosedCounterRatio.toFixed(2)),
      candidates: scored,
    };
  });

  return {
    enabled: true,
    regionCount: regions.length,
    totalGlyphEntities: outerBoxes.length,
    regions,
    advisoryNote,
  };
}
