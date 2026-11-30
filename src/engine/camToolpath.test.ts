import assert from 'node:assert/strict';
import test from 'node:test';
import { planSheetCamToolpath } from './camToolpath';
import { exportCncSvgToDxf } from './dxfExporter';
import { resolveSheetCamPreset, SHEET_MATERIALS } from './sheetMaterials';

const SAMPLE_PLATE_SVG = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80" width="120mm" height="80mm">
  <g id="outer_perimeter" fill="none" stroke="#FF0000">
    <path d="M10 10 L110 10 L110 70 L10 70 Z" />
  </g>
  <g id="inner_pockets" fill="none" stroke="#0000FF">
    <circle cx="30" cy="40" r="5" />
    <path d="M55 25 L95 25 L95 55 L55 55 Z" />
    <path d="M68 33 L82 33 L82 47 L68 47 Z" />
  </g>
  <g id="centerlines_score" fill="none" stroke="#00AA00">
    <path d="M15 40 L20 40" />
  </g>
</svg>`;

function pointInPoly(x: number, y: number, pts: Array<{ x: number; y: number }>): boolean {
  let inside = false;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    if ((a.y > y) !== (b.y > y)) {
      const xi = ((b.x - a.x) * (y - a.y)) / (b.y - a.y) + a.x;
      if (x < xi) inside = !inside;
    }
  }
  return inside;
}

test('sheet material presets provide default 2.0mm Mild Steel Fiber Laser & Plasma rules', () => {
  assert.equal(Object.keys(SHEET_MATERIALS).length, 6);
  const def = resolveSheetCamPreset();
  assert.equal(def.materialId, 'mild_steel');
  assert.equal(def.thicknessMm, 2.0);
  assert.equal(def.machineId, 'fiber_laser');
  assert.equal(def.kerfMm, 0.15);
  assert.equal(def.feedRateMmMin, 4200);

  const plasma = resolveSheetCamPreset('mild_steel', 3.0, 'cnc_plasma');
  assert.equal(plasma.minHoleMultiplier, 1.5);
  assert.equal(plasma.minHoleMm, 4.5);
  assert.equal(plasma.postProcessor, 'mach3_plasma');
});

test('2D Sheet CAM compensates kerf outward/inward, orders Score -> Inner -> Outer, and places scrap-side lead-ins', () => {
  const plan = planSheetCamToolpath(SAMPLE_PLATE_SVG, {
    materialId: 'mild_steel',
    thicknessMm: 2.0,
    machineId: 'fiber_laser',
    kerfMm: 0.4,
    leadInType: 'arc',
    leadInLengthMm: 2.0,
  });

  assert.equal(plan.status, 'ready');
  assert.equal(plan.operations.length, 5);
  assert.deepEqual(
    plan.operations.map((o) => o.operationType),
    ['score', 'cut_inner', 'cut_inner', 'cut_inner', 'cut_outer'],
  );

  // Nested pocket cuts before enclosing pocket
  const innerOps = plan.operations.filter((o) => o.operationType === 'cut_inner');
  const nestedIdx = innerOps.findIndex(
    (o) => !o.isCircle && Math.abs(o.nominalPts[0].x - 68) < 0.1,
  );
  const parentIdx = innerOps.findIndex(
    (o) => !o.isCircle && Math.abs(o.nominalPts[0].x - 55) < 0.1,
  );
  assert.ok(nestedIdx >= 0 && parentIdx >= 0 && nestedIdx < parentIdx);

  // Inner circle r=5 -> kerf radius = 4.8 mm; scrap pierce inside circle
  const holeOp = innerOps.find((o) => o.isCircle)!;
  assert.ok(holeOp.kerfCircle);
  assert.ok(Math.abs(holeOp.kerfCircle.r - 4.8) < 1e-4);
  assert.ok(holeOp.piercePt.x < holeOp.entryPt.x);

  // Outer 100x60 expands to 100.4 x 60.4 with pierce OUTSIDE contour
  const outerOp = plan.operations[plan.operations.length - 1];
  const xs = outerOp.kerfPts.map((p) => p.x);
  const ys = outerOp.kerfPts.map((p) => p.y);
  assert.ok(Math.abs(Math.max(...xs) - Math.min(...xs) - 100.4) < 0.05);
  assert.ok(Math.abs(Math.max(...ys) - Math.min(...ys) - 60.4) < 0.05);
  assert.equal(pointInPoly(outerOp.piercePt.x, outerOp.piercePt.y, outerOp.kerfPts), false);

  // Inner pocket pierce INSIDE pocket
  const rectInner = innerOps.find((o) => !o.isCircle)!;
  assert.equal(pointInPoly(rectInner.piercePt.x, rectInner.piercePt.y, rectInner.kerfPts), true);

  assert.ok(plan.gcode.includes('G21'));
  assert.ok(plan.gcode.includes('G90'));
  assert.ok(plan.gcode.includes('M4 S1000'));
  assert.ok(plan.gcode.includes('M30'));
});

test('pre-flight checks catch open contours, undersized holes, and micro-tabs + R14/R12 DXF export', () => {
  const openSvg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100mm" height="100mm">
  <g id="outer_perimeter"><path d="M10 10 L90 10 L90 90" /></g>
  <g id="inner_pockets"><circle cx="50" cy="50" r="1.2" /></g>
</svg>`;
  const blockedPlan = planSheetCamToolpath(openSvg, {
    materialId: 'mild_steel',
    thicknessMm: 3.0,
    machineId: 'cnc_plasma',
  });
  assert.equal(blockedPlan.status, 'blocked');
  assert.ok(blockedPlan.checks.some((c) => c.category === 'open_contour'));
  assert.ok(blockedPlan.checks.some((c) => c.category === 'min_hole'));
  assert.ok(blockedPlan.gcode.includes('M03'));

  const tabbedPlan = planSheetCamToolpath(SAMPLE_PLATE_SVG, { tabsEnabled: true, tabWidthMm: 1.5 });
  const outer = tabbedPlan.operations[tabbedPlan.operations.length - 1];
  assert.ok(outer.tabsApplied >= 1);
  assert.ok(outer.cutSegments.some((s) => s.kind === 'rapid'));

  const dxfR14 = exportCncSvgToDxf(SAMPLE_PLATE_SVG, 'R14');
  assert.ok(dxfR14.includes('AC1014'));
  assert.ok(dxfR14.includes('$INSUNITS\n70\n4'));
  assert.ok(dxfR14.includes('LWPOLYLINE'));
  assert.ok(dxfR14.includes('OUTER_CUT'));

  const dxfR12 = exportCncSvgToDxf(SAMPLE_PLATE_SVG, 'R12');
  assert.ok(dxfR12.includes('AC1009'));
  assert.ok(dxfR12.includes('$INSUNITS\n70\n4'));
  assert.ok(dxfR12.includes('POLYLINE'));
});
