import assert from 'node:assert/strict';
import test from 'node:test';
import {
  classifyDashedHiddenChains,
  mergeParallelStrokePaths,
} from './cadGeometry';
import { normalizeRepeatedShapes } from './patternReconstruction';
import { SAMPLE_FIXTURES } from './samples';
import { detectTextRegionsAndFontMatches } from './textFontMatcher';
import { RasterBuffer } from './types';
import {
  clearVectorCache,
  getCachedSheetCamPlan,
  getCachedVectorize,
  revalidateVectorResultCam,
} from './vectorCache';
import { buildVectorDocument } from './vectorDocument';
import { enforceSlotArcTangency } from './vectorizer';

function createBlankRaster(width: number, height: number): RasterBuffer {
  const data = new Uint8ClampedArray(width * height * 4);
  data.fill(255);
  return { width, height, data };
}

function drawFilledCircle(
  raster: RasterBuffer,
  cx: number,
  cy: number,
  r: number,
): void {
  const minX = Math.max(0, Math.floor(cx - r - 1));
  const maxX = Math.min(raster.width - 1, Math.ceil(cx + r + 1));
  const minY = Math.max(0, Math.floor(cy - r - 1));
  const maxY = Math.min(raster.height - 1, Math.ceil(cy + r + 1));
  for (let y = minY; y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) {
        const idx = (y * raster.width + x) * 4;
        raster.data[idx] = 0;
        raster.data[idx + 1] = 0;
        raster.data[idx + 2] = 0;
        raster.data[idx + 3] = 255;
      }
    }
  }
}

function drawRectBorder(
  raster: RasterBuffer,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  stroke = 4,
): void {
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const onEdge =
        x < x0 + stroke || x > x1 - stroke || y < y0 + stroke || y > y1 - stroke;
      if (onEdge) {
        const idx = (y * raster.width + x) * 4;
        raster.data[idx] = 0;
        raster.data[idx + 1] = 0;
        raster.data[idx + 2] = 0;
        raster.data[idx + 3] = 255;
      }
    }
  }
}

test('vectorCache: caches vectorization and revalidates CAM rules without re-vectorizing', () => {
  clearVectorCache();
  const sample = SAMPLE_FIXTURES[0];
  const buf = sample.buildBuffer();

  const first = getCachedVectorize(buf, 400, 'auto', {
    kerfMm: 0.2,
    minBridgeMm: 1.0,
    minHoleMm: 0.8,
  });
  const updatedCam = revalidateVectorResultCam(first, {
    kerfMm: 0.45,
    minBridgeMm: 2.0,
    minHoleMm: 1.5,
  });

  assert.equal(updatedCam.document, first.document, 'document reference should stay identical');
  assert.equal(updatedCam.validation.kerfMm, 0.45);
  assert.equal(updatedCam.validation.minBridgeMm, 2.0);
  assert.equal(updatedCam.validation.minHoleMm, 1.5);

  const second = getCachedVectorize(buf, 400, 'auto', {
    kerfMm: 0.35,
    minBridgeMm: 1.2,
    minHoleMm: 1.0,
  });
  assert.equal(second.document, first.document, 'cache hit should reuse cached VectorDocument');
  assert.equal(second.validation.kerfMm, 0.35);
});

test('vectorCache + camToolpath: dense 6x6 hole plate plans and caches fast', () => {
  clearVectorCache();
  const raster = createBlankRaster(320, 320);
  drawRectBorder(raster, 20, 20, 300, 300, 5);
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      drawFilledCircle(raster, 55 + c * 42, 55 + r * 42, 9);
    }
  }

  const vec = getCachedVectorize(raster, 400, 'auto', { autoGridSnap: true });
  assert.ok(vec.document, 'expected canonical VectorDocument');
  const t0 = performance.now();
  const plan1 = getCachedSheetCamPlan(vec.document!, { kerfMm: 0.2, minBridgeMm: 1.0 });
  const elapsedFirst = performance.now() - t0;
  const plan2 = getCachedSheetCamPlan(vec.document!, { kerfMm: 0.2, minBridgeMm: 1.0 });

  assert.equal(plan1, plan2, 'CAM plan cache should return identical cached object');
  assert.ok(plan1.operations.length >= 20, 'expected planned operations for plate + holes');
  assert.ok(elapsedFirst < 4000, `dense CAM plan should stay fast (<4s), took ${elapsedFirst.toFixed(1)}ms`);
});

test('scale consistency: 150mm, 400mm, and 600mm produce proportional dimensions and consistent counts', () => {
  clearVectorCache();
  const sample = SAMPLE_FIXTURES[0];
  const buf = sample.buildBuffer();

  const r150 = getCachedVectorize(buf, 150, 'auto', {});
  const r400 = getCachedVectorize(buf, 400, 'auto', {});
  const r600 = getCachedVectorize(buf, 600, 'auto', {});

  assert.ok(Math.abs(r150.widthMm - 150) < 0.05);
  assert.ok(Math.abs(r400.widthMm - 400) < 0.05);
  assert.ok(Math.abs(r600.widthMm - 600) < 0.05);

  const aspect150 = r150.heightMm / r150.widthMm;
  const aspect400 = r400.heightMm / r400.widthMm;
  const aspect600 = r600.heightMm / r600.widthMm;
  assert.ok(Math.abs(aspect150 - aspect400) < 0.01);
  assert.ok(Math.abs(aspect400 - aspect600) < 0.01);
  assert.equal(r150.outerCount, r400.outerCount);
  assert.equal(r400.outerCount, r600.outerCount);
  assert.equal(r150.holeCount, r400.holeCount);
  assert.equal(r400.holeCount, r600.holeCount);
});

test('enforceSlotArcTangency: avoids end-cap overshoot and avoids inflating shallow tapered tips', () => {
  // Horizontal stem walls at y=0 and y=20 (wallGap=20, rTan=10), raw tip ends at x=106
  const inSeg = [
    { x: 0, y: 0 },
    { x: 100, y: 0 },
  ];
  const outSeg = [
    { x: 100, y: 20 },
    { x: 0, y: 20 },
  ];
  const trueCapPts = [
    { x: 100, y: 0 },
    { x: 106, y: 3 },
    { x: 109, y: 10 },
    { x: 106, y: 17 },
    { x: 100, y: 20 },
  ];
  const resSlot = enforceSlotArcTangency(
    inSeg,
    outSeg,
    { x: 100, y: 0 },
    { x: 100, y: 20 },
    10.5,
    31.4,
    trueCapPts,
  );
  assert.equal(resSlot.rTan, 10);
  // Semicircle apex (pStart.x + rTan) must stay <= observed raster tip (109)
  assert.ok(resSlot.pStart.x + resSlot.rTan <= 109.01);

  // Shallow tapered tip (bulge 3px < 0.72 * 10) must NOT snap to full rTan=10 semicircle
  const shallowPts = [
    { x: 100, y: 0 },
    { x: 102, y: 5 },
    { x: 103, y: 10 },
    { x: 102, y: 15 },
    { x: 100, y: 20 },
  ];
  const resShallow = enforceSlotArcTangency(
    inSeg,
    outSeg,
    { x: 100, y: 0 },
    { x: 100, y: 20 },
    22,
    21,
    shallowPts,
  );
  assert.ok(resShallow.rTan >= 22, 'shallow tip should keep larger natural arc radius');
});

test('classifyDashedHiddenChains & mergeParallelStrokePaths prevent false dashing and contour squashing', () => {
  // Two solid unequal bars separated by wide gap -> should remain solid (not dashed)
  const solidBars = [
    [
      { x: 10, y: 50 },
      { x: 90, y: 50 },
    ],
    [
      { x: 180, y: 50 },
      { x: 205, y: 50 },
    ],
  ];
  const solidOut = classifyDashedHiddenChains(solidBars, 0.5);
  assert.equal(solidOut[0].dashed, false);
  assert.equal(solidOut[1].dashed, false);

  // Uniform 4-dash hidden line chain -> should classify as dashed
  const realDashes = [
    [
      { x: 10, y: 80 },
      { x: 22, y: 80 },
    ],
    [
      { x: 30, y: 80 },
      { x: 42, y: 80 },
    ],
    [
      { x: 50, y: 80 },
      { x: 62, y: 80 },
    ],
    [
      { x: 70, y: 80 },
      { x: 82, y: 80 },
    ],
  ];
  const dashedOut = classifyDashedHiddenChains(realDashes, 0.5);
  assert.ok(dashedOut.every((c) => c.dashed), 'expected 4 uniform collinear dashes to be marked dashed');

  // Parallel segments spaced further than 1.5*strokeWidth or different lengths stay separate
  const lineA = [
    { x: 0, y: 10 },
    { x: 100, y: 10 },
  ];
  const lineB = [
    { x: 0, y: 20 },
    { x: 100, y: 20 },
  ];
  const mergedOut = mergeParallelStrokePaths([lineA, lineB], 4, false);
  assert.equal(mergedOut.length, 2, 'parallel walls beyond merge threshold must remain distinct');
});

test('patternReconstruction: clusters congruent shapes and records rejected near-misses', () => {
  const sq0 = [
    { x: 10, y: 10 },
    { x: 30, y: 10 },
    { x: 30, y: 30 },
    { x: 10, y: 30 },
  ];
  // Congruent rotated/translated square
  const sq1 = [
    { x: 80, y: 10 },
    { x: 100, y: 10 },
    { x: 100, y: 30 },
    { x: 80, y: 30 },
  ];
  // Congruent square at another position
  const sq2 = [
    { x: 150, y: 10 },
    { x: 170, y: 10 },
    { x: 170, y: 30 },
    { x: 150, y: 30 },
  ];
  // Distinct non-congruent rectangle (24x20, areaRatio=0.833) -> near-miss should be rejected
  const rectNear = [
    { x: 220, y: 10 },
    { x: 244, y: 10 },
    { x: 244, y: 30 },
    { x: 220, y: 30 },
  ];

  const out = normalizeRepeatedShapes([sq0, sq1, sq2, rectNear], {
    scaleMm: 1,
  });

  assert.equal(out.clusterCount, 1);
  assert.equal(out.report.clusters.length, 1);
  assert.equal(out.report.clusters[0].memberCount, 3);
  assert.ok(out.report.clusters[0].avgSimilarityPct > 98);
  assert.ok(out.report.rejectedCandidates.length >= 1, 'expected rejected near-miss reason');
});

test('textFontMatcher: advises CNC font candidates without mutating geometry', () => {
  // Build 4 aligned rectangular glyph-like boxes (each ~8mm x 14mm)
  const glyphs = [0, 1, 2, 3].map((idx) => {
    const x0 = 20 + idx * 12;
    const x1 = x0 + 8;
    const y0 = 30;
    const y1 = 44;
    return {
      kind: 'contour' as const,
      id: `g-${idx}`,
      layer: 'centerlines_score' as const,
      closed: true,
      semantic: { role: 'score' as const, isTypography: true },
      manufacturing: { layer: 'centerlines_score' as const, operationType: 'score' as const },
      segments: [
        { kind: 'line' as const, from: { x: x0, y: y0 }, to: { x: x1, y: y0 } },
        { kind: 'line' as const, from: { x: x1, y: y0 }, to: { x: x1, y: y1 } },
        { kind: 'line' as const, from: { x: x1, y: y1 }, to: { x: x0, y: y1 } },
        { kind: 'line' as const, from: { x: x0, y: y1 }, to: { x: x0, y: y0 } },
      ],
    };
  });

  const doc = buildVectorDocument({
    widthMm: 120,
    heightMm: 80,
    entities: glyphs,
  });
  const snapshotBefore = JSON.stringify(doc.entities);

  const disabledReport = detectTextRegionsAndFontMatches(doc, false);
  assert.equal(disabledReport.enabled, false);
  assert.equal(disabledReport.regionCount, 0);

  const enabledReport = detectTextRegionsAndFontMatches(doc, true);
  assert.equal(enabledReport.enabled, true);
  assert.equal(enabledReport.regionCount, 1);
  assert.equal(enabledReport.regions[0].glyphCount, 4);
  assert.ok(enabledReport.regions[0].candidates.length >= 3);
  assert.ok(enabledReport.regions[0].candidates[0].confidencePct >= 40);
  assert.equal(JSON.stringify(doc.entities), snapshotBefore, 'advisor must never mutate document');
});

test('patternReconstruction: separates chiral mirrored right-triangles instead of forcing bad flips', () => {
  // Two true 180-deg congruent right triangles + two mirror-reflected right triangles
  const triA = [
    { x: 10, y: 10 },
    { x: 35, y: 10 },
    { x: 10, y: 80 },
  ];
  const triARot180 = [
    { x: 200, y: 180 },
    { x: 175, y: 180 },
    { x: 200, y: 110 },
  ];
  const triMirror = [
    { x: 10, y: 180 },
    { x: 35, y: 180 },
    { x: 10, y: 110 },
  ];
  const triMirrorRot180 = [
    { x: 200, y: 10 },
    { x: 175, y: 10 },
    { x: 200, y: 80 },
  ];

  const out = normalizeRepeatedShapes([triA, triMirror, triMirrorRot180, triARot180], {
    scaleMm: 1,
  });

  assert.equal(out.clusterCount, 2, 'mirror-reflected pair should form separate chiral group');
  assert.equal(out.report.clusters[0].memberCount, 2);
  assert.equal(out.report.clusters[1].memberCount, 2);
  assert.ok(out.report.clusters.every((c) => c.maxDeviationMm < 0.5), 'expected sub-0.5mm alignment');
  assert.ok(out.report.rejectedCandidates.length >= 1, 'chiral rejection should be logged');
});

test('textFontMatcher: detects large glyphs on 400mm scaled parts without exceeding fixed mm caps', () => {
  const bigGlyphs = [0, 1, 2].map((idx) => {
    const x0 = 40 + idx * 95;
    const x1 = x0 + 62;
    const y0 = 45;
    const y1 = 158; // 113mm tall on a 400x220mm sheet
    return {
      kind: 'contour' as const,
      id: `big-${idx}`,
      layer: 'outer_perimeter' as const,
      closed: true,
      semantic: { role: 'outer_boundary' as const },
      manufacturing: { layer: 'outer_perimeter' as const, operationType: 'cut_outer' as const },
      segments: [
        { kind: 'line' as const, from: { x: x0, y: y0 }, to: { x: x1, y: y0 } },
        { kind: 'line' as const, from: { x: x1, y: y0 }, to: { x: x1, y: y1 } },
        { kind: 'line' as const, from: { x: x1, y: y1 }, to: { x: x0, y: y1 } },
        { kind: 'line' as const, from: { x: x0, y: y1 }, to: { x: x0, y: y0 } },
      ],
    };
  });

  const doc = buildVectorDocument({
    widthMm: 400,
    heightMm: 220,
    entities: bigGlyphs,
  });

  const report = detectTextRegionsAndFontMatches(doc, true);
  assert.equal(report.regionCount, 1);
  assert.equal(report.regions[0].glyphCount, 3);
  assert.ok(report.regions[0].avgGlyphHeightMm > 100);
});

