import assert from 'node:assert/strict';
import test from 'node:test';
import { planSheetCamToolpathFromDocument } from './camToolpath';
import { validateCamManufacturabilityFromDocument } from './camValidator';
import { exportVectorDocumentToDxf } from './dxfExporter';
import { filterVectorDocumentLayers } from './exportViews';
import { SAMPLE_FIXTURES } from './samples';
import {
  buildCircularArcSegment,
  buildContourFromPoints,
  buildVectorDocument,
  CircleEntity,
  CompoundPathEntity,
  ContourEntity,
  countDocumentPrimitives,
  CubicBezierEntity,
  EllipseEntity,
  extractAnchorNodesFromDocument,
  GeometryEntity,
  GlyphEntity,
  GroupEntity,
  importSvgToVectorDocument,
  InstanceEntity,
  LineEntity,
  mirrorAxisMatrix,
  multiplyMatrices,
  QuadraticBezierEntity,
  resolveWorldPrimitives,
  rotationMatrix,
  serializeVectorDocumentToSvg,
  transformPrimitiveEntity,
  translationMatrix,
  VectorDocument,
} from './vectorDocument';
import { vectorizeCncRaster } from './vectorizer';

function expectSample(id: string) {
  const s = SAMPLE_FIXTURES.find((f) => f.id === id);
  assert.ok(s, `Missing sample fixture: ${id}`);
  return s;
}

test('VectorDocument represents all canonical geometry types, transforms, and semantic relationships', () => {
  const outerContour = buildContourFromPoints({
    id: 'outer-plate',
    pts: [
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 100, y: 80 },
      { x: 0, y: 80 },
    ],
    closed: true,
    layer: 'outer_perimeter',
    winding: 'ccw',
    semantic: { role: 'outer_boundary' },
  })!;
  assert.ok(outerContour);

  const concentricOuter: CircleEntity = {
    id: 'cir-outer',
    kind: 'circle',
    layer: 'inner_pockets',
    cx: 25,
    cy: 40,
    r: 12,
    semantic: { role: 'hole' },
    manufacturing: { layer: 'inner_pockets', operationType: 'cut_inner', kerfSide: 'inside' },
  };
  const concentricInner: CircleEntity = {
    id: 'cir-inner',
    kind: 'circle',
    layer: 'inner_pockets',
    cx: 25,
    cy: 40,
    r: 6,
    semantic: { role: 'hole' },
    manufacturing: {
      layer: 'inner_pockets',
      operationType: 'cut_inner',
      kerfSide: 'inside',
      diameterSnappedFromMm: 11.94,
    },
  };

  const arcSeg = buildCircularArcSegment({
    from: { x: 40, y: 20 },
    to: { x: 60, y: 20 },
    r: 10,
    largeArc: false,
    sweep: true,
    cx: 50,
    cy: 20,
  });
  const arcScore: GeometryEntity = {
    id: 'arc-1',
    kind: 'circular_arc',
    layer: 'centerlines_score',
    from: arcSeg.from,
    to: arcSeg.to,
    cx: arcSeg.cx,
    cy: arcSeg.cy,
    r: arcSeg.r,
    largeArc: arcSeg.largeArc,
    sweep: arcSeg.sweep,
    startAngleRad: arcSeg.startAngleRad,
    endAngleRad: arcSeg.endAngleRad,
    semantic: { role: 'score' },
    manufacturing: { layer: 'centerlines_score', operationType: 'score', kerfSide: 'center' },
  };

  const lineScore: LineEntity = {
    id: 'line-1',
    kind: 'line',
    layer: 'centerlines_score',
    from: { x: 60, y: 20 },
    to: { x: 60, y: 35 },
    semantic: { role: 'score', dashed: true },
    manufacturing: {
      layer: 'centerlines_score',
      operationType: 'score',
      kerfSide: 'center',
      dashed: true,
    },
  };

  const ellipseHole: EllipseEntity = {
    id: 'ell-1',
    kind: 'ellipse',
    layer: 'inner_pockets',
    cx: 75,
    cy: 55,
    rx: 8,
    ry: 5,
    rotationRad: Math.PI / 6,
    semantic: { role: 'inner_pocket' },
    manufacturing: { layer: 'inner_pockets', operationType: 'cut_inner', kerfSide: 'inside' },
  };

  const quadCurve: QuadraticBezierEntity = {
    id: 'quad-1',
    kind: 'quadratic_bezier',
    layer: 'centerlines_score',
    from: { x: 10, y: 65 },
    cp: { x: 25, y: 55 },
    to: { x: 40, y: 65 },
    semantic: { role: 'score' },
    manufacturing: { layer: 'centerlines_score', operationType: 'score', kerfSide: 'center' },
  };

  const cubicCurve: CubicBezierEntity = {
    id: 'cubic-1',
    kind: 'cubic_bezier',
    layer: 'centerlines_score',
    from: { x: 40, y: 65 },
    cp1: { x: 50, y: 58 },
    cp2: { x: 60, y: 72 },
    to: { x: 70, y: 65 },
    semantic: { role: 'score' },
    manufacturing: { layer: 'centerlines_score', operationType: 'score', kerfSide: 'center' },
  };

  const compoundOuter = buildContourFromPoints({
    id: 'cmp-sp1',
    pts: [
      { x: 42, y: 30 },
      { x: 58, y: 30 },
      { x: 58, y: 46 },
      { x: 42, y: 46 },
    ],
    closed: true,
    layer: 'outer_perimeter',
    winding: 'ccw',
  })!;
  const compoundHole = buildContourFromPoints({
    id: 'cmp-sp2',
    pts: [
      { x: 46, y: 34 },
      { x: 46, y: 42 },
      { x: 54, y: 42 },
      { x: 54, y: 34 },
    ],
    closed: true,
    layer: 'outer_perimeter',
    winding: 'cw',
  })!;
  compoundOuter.parentId = 'cmp-1';
  compoundHole.parentId = 'cmp-1';
  const compoundEnt: CompoundPathEntity = {
    id: 'cmp-1',
    kind: 'compound_path',
    layer: 'outer_perimeter',
    fillRule: 'evenodd',
    subpaths: [compoundOuter, compoundHole],
    semantic: { role: 'compound' },
    manufacturing: {
      layer: 'outer_perimeter',
      operationType: 'cut_outer',
      fill: '#000000',
      fillRule: 'evenodd',
      kerfSide: 'outside',
    },
  };

  const glyphOuter = buildContourFromPoints({
    id: 'glyph-sp1',
    pts: [
      { x: 12, y: 10 },
      { x: 22, y: 10 },
      { x: 22, y: 22 },
      { x: 12, y: 22 },
    ],
    closed: true,
    layer: 'outer_perimeter',
  })!;
  const glyphHole = buildContourFromPoints({
    id: 'glyph-sp2',
    pts: [
      { x: 15, y: 13 },
      { x: 19, y: 13 },
      { x: 19, y: 19 },
      { x: 15, y: 19 },
    ],
    closed: true,
    layer: 'outer_perimeter',
  })!;
  glyphOuter.parentId = 'glyph-O';
  glyphHole.parentId = 'glyph-O';
  const glyphEnt: GlyphEntity = {
    id: 'glyph-O',
    kind: 'glyph',
    layer: 'outer_perimeter',
    fillRule: 'evenodd',
    text: 'O',
    subpaths: [glyphOuter, glyphHole],
    semantic: { role: 'typography', isTypography: true, glyphChar: 'O' },
    manufacturing: {
      layer: 'outer_perimeter',
      operationType: 'cut_outer',
      fill: '#000000',
      fillRule: 'evenodd',
    },
  };

  const motifMaster: ContourEntity = {
    id: 'motif-master',
    kind: 'contour',
    layer: 'inner_pockets',
    parentId: '__proto__',
    closed: true,
    segments: [
      { kind: 'line', from: { x: 0, y: 0 }, to: { x: 4, y: 0 } },
      { kind: 'line', from: { x: 4, y: 0 }, to: { x: 4, y: 4 } },
      { kind: 'line', from: { x: 4, y: 4 }, to: { x: 0, y: 4 } },
      { kind: 'line', from: { x: 0, y: 4 }, to: { x: 0, y: 0 } },
    ],
    semantic: { role: 'motif_master' },
    manufacturing: { layer: 'inner_pockets', operationType: 'cut_inner' },
  };
  const motifInst1: InstanceEntity = {
    id: 'inst-1',
    kind: 'instance',
    layer: 'inner_pockets',
    sourceId: 'motif-master',
    transform: translationMatrix(84, 10),
    tileRow: 0,
    tileCol: 0,
    semantic: { role: 'motif_instance' },
    manufacturing: { layer: 'inner_pockets', operationType: 'cut_inner' },
  };
  const motifInst2: InstanceEntity = {
    id: 'inst-2',
    kind: 'instance',
    layer: 'inner_pockets',
    sourceId: 'motif-master',
    transform: multiplyMatrices(translationMatrix(84, 24), mirrorAxisMatrix(true, false, 4, 4)),
    mirrored: true,
    tileRow: 1,
    tileCol: 0,
    semantic: { role: 'motif_instance' },
    manufacturing: { layer: 'inner_pockets', operationType: 'cut_inner' },
  };

  const groupChild: CircleEntity = {
    id: 'grp-cir',
    kind: 'circle',
    layer: 'inner_pockets',
    parentId: 'grp-1',
    cx: 0,
    cy: 0,
    r: 2.5,
    semantic: { role: 'hole' },
    manufacturing: { layer: 'inner_pockets', operationType: 'cut_inner' },
  };
  const groupEnt: GroupEntity = {
    id: 'grp-1',
    kind: 'group',
    name: 'corner_boss',
    layer: 'inner_pockets',
    transform: multiplyMatrices(translationMatrix(90, 70), rotationMatrix(Math.PI / 4)),
    childIds: ['grp-cir'],
    semantic: { role: 'group' },
    manufacturing: { layer: 'inner_pockets', operationType: 'cut_inner' },
  };

  const doc = buildVectorDocument({
    widthMm: 100,
    heightMm: 80,
    decimals: 3,
    entities: [
      outerContour,
      concentricOuter,
      concentricInner,
      arcScore,
      lineScore,
      ellipseHole,
      quadCurve,
      cubicCurve,
      compoundEnt,
      glyphEnt,
      motifMaster,
      motifInst1,
      motifInst2,
      groupChild,
      groupEnt,
    ],
  });

  // Verify semantic relationship auto-population
  const relTypes = new Set(doc.relationships.map((r) => r.type));
  assert.ok(relTypes.has('concentric'), 'Expected concentric relationship');
  assert.ok(relTypes.has('hole_of'), 'Expected hole_of relationship');
  assert.ok(relTypes.has('perpendicular'), 'Expected perpendicular relationship');
  assert.ok(relTypes.has('tangent'), 'Expected tangent/coincident or perpendicular relationships');
  assert.ok(relTypes.has('instance_of'), 'Expected instance_of relationship');
  assert.ok(relTypes.has('mirrored'), 'Expected mirrored relationship');
  assert.ok(relTypes.has('repeated'), 'Expected repeated relationship');
  assert.ok(relTypes.has('parent_child'), 'Expected parent_child relationship');

  // Verify world transform resolution resolves group & instance transforms cleanly
  const worldPrims = resolveWorldPrimitives(doc);
  const resolvedGroupCircle = worldPrims.find((e) => e.id === 'grp-cir') as CircleEntity | undefined;
  assert.ok(resolvedGroupCircle);
  assert.ok(Math.hypot(resolvedGroupCircle.cx - 90, resolvedGroupCircle.cy - 70) < 1e-4);

  // Verify mirror transform reverses arc sweep and contour winding cleanly
  const arcContour: ContourEntity = {
    id: 'arc-cnt',
    kind: 'contour',
    layer: 'outer_perimeter',
    closed: false,
    winding: 'ccw',
    segments: [
      buildCircularArcSegment({
        from: { x: 10, y: 20 },
        to: { x: 20, y: 10 },
        r: 10,
        largeArc: false,
        sweep: true,
        cx: 10,
        cy: 10,
      }),
    ],
    manufacturing: { layer: 'outer_perimeter', operationType: 'cut_outer' },
  };
  const mirroredArc = transformPrimitiveEntity(
    arcContour,
    mirrorAxisMatrix(true, false, 100, 80),
  );
  assert.equal(mirroredArc.winding, 'cw');
  assert.equal(mirroredArc.segments[0].kind, 'circular_arc');
  if (mirroredArc.segments[0].kind === 'circular_arc') {
    assert.equal(mirroredArc.segments[0].sweep, false);
    assert.ok(Math.abs(mirroredArc.segments[0].cx - 90) < 1e-4);
  }

  // Verify direct DXF export without SVG round-tripping emits native ARC, CIRCLE, LINE, LWPOLYLINE
  const dxf = exportVectorDocumentToDxf(doc, 'R14');
  assert.ok(dxf.includes('\nCIRCLE\n'), 'DXF should emit native CIRCLE');
  assert.ok(dxf.includes('\nARC\n'), 'DXF should emit native ARC');
  assert.ok(dxf.includes('\nLINE\n'), 'DXF should emit native LINE');
  assert.ok(dxf.includes('\nLWPOLYLINE\n'), 'DXF should emit LWPOLYLINE');

  // Verify CAM toolpath planner consumes canonical VectorDocument directly & emits G2/G3 arcs
  const camPlan = planSheetCamToolpathFromDocument(doc, { thicknessMm: 2.0, kerfMm: 0.2 });
  assert.ok(camPlan.operations.length >= 4);
  assert.ok(camPlan.gcode.includes('G2') || camPlan.gcode.includes('G3'));

  // Verify layer filtering directly on VectorDocument preserves prototype-instance bindings
  const pocketsOnly = filterVectorDocumentLayers(doc, ['inner_pockets']);
  const pocketPrims = resolveWorldPrimitives(pocketsOnly);
  assert.ok(pocketPrims.every((e) => e.layer === 'inner_pockets'));
  assert.ok(pocketPrims.some((e) => e.id.includes('inst-1')));

  // Verify SVG serialization -> importSvgToVectorDocument preserves counts & typography/compound/instances
  const svg = serializeVectorDocumentToSvg(doc);
  const reimported = importSvgToVectorDocument(svg);
  const origCounts = countDocumentPrimitives(doc);
  const reCounts = countDocumentPrimitives(reimported);
  assert.equal(reCounts.circleCount, origCounts.circleCount);
  assert.equal(reCounts.arcCount, origCounts.arcCount);
  assert.equal(reCounts.bezierCount, origCounts.bezierCount);

  const rePrims = resolveWorldPrimitives(reimported);
  assert.ok(
    rePrims.some((e) => e.kind === 'glyph' && e.text === 'O'),
    'Round-tripped SVG must preserve GlyphEntity metadata',
  );
  assert.ok(
    rePrims.some((e) => e.kind === 'compound_path' && e.fillRule === 'evenodd'),
    'Round-tripped SVG must preserve evenodd CompoundPathEntity',
  );
  assert.ok(
    reimported.entities.some((e) => e.kind === 'instance' && e.mirrored),
    'Round-tripped SVG must preserve mirrored InstanceEntity',
  );

  // Verify direct validation works directly on canonical VectorDocument
  const validation = validateCamManufacturabilityFromDocument({
    document: doc,
    kerfMm: 0.2,
    minBridgeMm: 1.0,
    minHoleMm: 0.8,
    isFilledGraphicMode: false,
  });
  assert.equal(typeof validation.thinBridgeCount, 'number');
});

test('Raster -> VectorDocument -> SVG -> importSvgToVectorDocument lossless round-trip on CAD bracket, slot arcs, and botanical Beziers', () => {
  // 1. Orthographic Bracket: native circles, orthogonal corners, inner pockets & dashed score
  const bracket = expectSample('orthographic-bracket');
  const bracketRes = vectorizeCncRaster(bracket.buildBuffer(), 120, 'auto', undefined, {
    snapHoleDiameters: true,
  });
  assert.ok(bracketRes.document, 'CncVectorResult must include canonical VectorDocument');
  const bracketDoc: VectorDocument = bracketRes.document!;
  const bracketReimported = importSvgToVectorDocument(bracketRes.svg);
  const bOrigCounts = countDocumentPrimitives(bracketDoc);
  const bReCounts = countDocumentPrimitives(bracketReimported);
  assert.equal(bReCounts.circleCount, bOrigCounts.circleCount);
  assert.equal(bReCounts.outerCount, bOrigCounts.outerCount);
  assert.equal(bReCounts.holeCount, bOrigCounts.holeCount);

  // Verify anchor nodes from canonical document match directly without regex SVG parsing
  const anchorNodes = extractAnchorNodesFromDocument(bracketDoc);
  assert.ok(anchorNodes.length >= 8);

  // Verify circle coordinates survive export -> import within rounding decimals
  const origCircles = resolveWorldPrimitives(bracketDoc).filter(
    (e): e is CircleEntity => e.kind === 'circle',
  );
  const reCircles = resolveWorldPrimitives(bracketReimported).filter(
    (e): e is CircleEntity => e.kind === 'circle',
  );
  assert.equal(reCircles.length, origCircles.length);
  for (let i = 0; i < origCircles.length; i++) {
    assert.ok(Math.hypot(reCircles[i].cx - origCircles[i].cx, reCircles[i].cy - origCircles[i].cy) < 0.01);
    assert.ok(Math.abs(reCircles[i].r - origCircles[i].r) < 0.01);
  }

  // 2. Slotted Chassis Plate: exact circular_arc centers/radii survive VectorDocument & SVG round-trip
  const slotted = expectSample('slotted-chassis-plate');
  const slottedRes = vectorizeCncRaster(slotted.buildBuffer(), 160, 'polygonal_fretwork');
  assert.ok(slottedRes.document);
  assert.ok(slottedRes.dualView?.contourDocument);
  assert.ok(slottedRes.dualView?.centerlineDocument);
  const slottedPrims = resolveWorldPrimitives(slottedRes.document!);
  const slottedArcs = slottedPrims
    .filter((e): e is ContourEntity => e.kind === 'contour')
    .flatMap((c) => c.segments)
    .filter((s) => s.kind === 'circular_arc');
  assert.ok(slottedArcs.length >= 2, 'Slotted plate should contain circular_arc segments');
  const slottedReimported = importSvgToVectorDocument(slottedRes.svg);
  const slottedReArcs = resolveWorldPrimitives(slottedReimported)
    .filter((e): e is ContourEntity => e.kind === 'contour')
    .flatMap((c) => c.segments)
    .filter((s) => s.kind === 'circular_arc');
  assert.equal(slottedReArcs.length, slottedArcs.length);
  for (let i = 0; i < slottedArcs.length; i++) {
    assert.ok(
      Math.hypot(slottedReArcs[i].cx - slottedArcs[i].cx, slottedReArcs[i].cy - slottedArcs[i].cy) <
        0.15,
    );
    assert.ok(Math.abs(slottedReArcs[i].r - slottedArcs[i].r) < 0.02);
  }
  const slottedDxf = exportVectorDocumentToDxf(slottedRes.document!, 'R14');
  assert.ok(slottedDxf.includes('\nARC\n') || slottedDxf.includes('\nCIRCLE\n'));
  const slottedCam = planSheetCamToolpathFromDocument(slottedRes.document!, {
    thicknessMm: 2.0,
    kerfMm: 0.2,
  });
  assert.ok(
    slottedCam.operations.some((op) => op.cutSegments.some((s) => s.kind === 'arc')),
    'CAM plan from VectorDocument must preserve circular_arc G2/G3 segments directly',
  );

  // 3. Leaf Botanical Fretwork: Cubic Beziers survive VectorDocument -> SVG -> importSvgToVectorDocument unchanged
  const leaf = expectSample('leaf-botanical-fretwork');
  const leafRes = vectorizeCncRaster(leaf.buildBuffer(), 150, 'organic_curve');
  assert.ok(leafRes.document);
  const origLeafBeziers = resolveWorldPrimitives(leafRes.document!)
    .filter((e): e is ContourEntity => e.kind === 'contour')
    .flatMap((c) => c.segments)
    .filter((s) => s.kind === 'cubic_bezier');
  assert.ok(origLeafBeziers.length >= 2, 'Organic curve mode must emit canonical cubic_bezier segments');
  const leafReimported = importSvgToVectorDocument(leafRes.svg);
  const reLeafBeziers = resolveWorldPrimitives(leafReimported)
    .filter((e): e is ContourEntity => e.kind === 'contour')
    .flatMap((c) => c.segments)
    .filter((s) => s.kind === 'cubic_bezier');
  assert.equal(reLeafBeziers.length, origLeafBeziers.length);
  for (let i = 0; i < origLeafBeziers.length; i++) {
    assert.ok(Math.hypot(reLeafBeziers[i].cp1.x - origLeafBeziers[i].cp1.x, reLeafBeziers[i].cp1.y - origLeafBeziers[i].cp1.y) < 0.02);
    assert.ok(Math.hypot(reLeafBeziers[i].cp2.x - origLeafBeziers[i].cp2.x, reLeafBeziers[i].cp2.y - origLeafBeziers[i].cp2.y) < 0.02);
  }

  // 4. Geometric Lattice with Tile Repeat + Mirror Symmetry preserves InstanceEntity records
  const lattice = expectSample('geometric-lattice');
  const latticeRes = vectorizeCncRaster(lattice.buildBuffer(), 200, 'polygonal_fretwork', undefined, {
    symmetryMode: 'mirror_x',
    tileRepeat: {
      enabled: true,
      cols: 2,
      rows: 2,
      sourceUnit: 'auto_cleanest',
      mirrorAlternate: true,
      weldToleranceMm: 0.05,
    },
  });
  assert.ok(latticeRes.document);
  assert.ok(
    latticeRes.document!.entities.some((e) => e.kind === 'instance'),
    'Tile repeat must preserve reusable InstanceEntity records in VectorDocument',
  );
  const reLattice = importSvgToVectorDocument(latticeRes.svg);
  assert.ok(
    reLattice.entities.some((e) => e.kind === 'instance'),
    'Tile repeat instances must survive SVG serialization -> importSvgToVectorDocument',
  );
});
