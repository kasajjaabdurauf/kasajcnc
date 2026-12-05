import assert from 'node:assert/strict';
import test from 'node:test';
import { planSheetCamToolpathFromDocument } from './camToolpath';
import { importDxfToVectorDocument } from './dxfImporter';
import { analyzeAndExtractPdf } from './pdfIntake';
import { SAMPLE_FIXTURES } from './samples';
import { buildVectorPassThroughResult, ingestUploadedFileBytes } from './smartIntake';
import {
  clearVectorCache,
  getCachedVectorize,
  scaleCncVectorResult,
} from './vectorCache';
import {
  buildContourFromPoints,
  buildVectorDocument,
  CircleEntity,
  ContourEntity,
  countDocumentPrimitives,
  importSvgToVectorDocument,
  MotifDefinition,
  MotifInstanceRef,
  resolveWorldPrimitives,
  scaleVectorDocument,
  serializeVectorDocumentToSvg,
} from './vectorDocument';

function makeSyntheticVectorPdfBytes(): Uint8Array {
  // 288pt x 144pt = 4in x 2in = 101.6mm x 50.8mm
  const streamBody = [
    '0.5 w',
    // Outer rectangle (20..268, 20..124)
    '20 20 248 104 re S',
    // Inner circular hole at center (144, 72) radius 20 using 4 cubic Beziers
    '164 72 m',
    '164 83.0457 155.0457 92 144 92 c',
    '132.9543 92 124 83.0457 124 72 c',
    '124 60.9543 132.9543 52 144 52 c',
    '155.0457 52 164 60.9543 164 72 c',
    'h S',
    // Diagonal score line
    '40 40 m 80 60 l S',
  ].join('\n');

  const pdf = [
    '%PDF-1.4',
    '1 0 obj',
    '<< /Type /Catalog /Pages 2 0 R >>',
    'endobj',
    '2 0 obj',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    'endobj',
    '3 0 obj',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 288 144] /Contents 4 0 R >>',
    'endobj',
    '4 0 obj',
    `<< /Length ${streamBody.length} >>`,
    'stream',
    streamBody,
    'endstream',
    'endobj',
    '%%EOF',
  ].join('\n');

  return new TextEncoder().encode(pdf);
}

function makeSyntheticRasterPdfBytes(): Uint8Array {
  // 4x4 RGB uncompressed raster image XObject with no vector path ops in Contents
  const w = 4;
  const h = 4;
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0; i < w * h; i++) {
    rgb[i * 3] = i < 4 ? 20 : 250;
    rgb[i * 3 + 1] = i < 4 ? 20 : 250;
    rgb[i * 3 + 2] = i < 4 ? 20 : 250;
  }

  const head = [
    '%PDF-1.4',
    '1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj',
    '2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj',
    '3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>\nendobj',
    '4 0 obj\n<< /Length 18 >>\nstream\n100 0 0 100 0 0 cm /Im0 Do\nendstream\nendobj',
    `5 0 obj\n<< /Type /XObject /Subtype /Image /Width ${w} /Height ${h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length ${rgb.length} >>\nstream\n`,
  ].join('\n');

  const tail = '\nendstream\nendobj\n%%EOF';
  const enc = new TextEncoder();
  const hBytes = enc.encode(head);
  const tBytes = enc.encode(tail);
  const out = new Uint8Array(hBytes.length + rgb.length + tBytes.length);
  out.set(hBytes, 0);
  out.set(rgb, hBytes.length);
  out.set(tBytes, hBytes.length + rgb.length);
  return out;
}

test('MotifDefinition instancing (<defs>/<use> >= 12) and scaleVectorDocument / scaleCncVectorResult affine invariance', () => {
  const outer = buildContourFromPoints({
    id: 'plate-outer',
    pts: [
      { x: 0, y: 0 },
      { x: 200, y: 0 },
      { x: 200, y: 100 },
      { x: 0, y: 100 },
    ],
    closed: true,
    layer: 'outer_perimeter',
  })!;

  const hexProto: MotifDefinition = {
    id: 'hex1',
    name: 'HexSlot',
    layer: 'inner_pockets',
    origin: { x: 0, y: 0 },
    widthMm: 8,
    heightMm: 8,
    entities: [
      buildContourFromPoints({
        id: 'hex1-shape',
        pts: [
          { x: 0, y: 4 },
          { x: 4, y: 0 },
          { x: 8, y: 4 },
          { x: 4, y: 8 },
        ],
        closed: true,
        layer: 'inner_pockets',
      })!,
    ],
  };

  const instances: MotifInstanceRef[] = [];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 5; c++) {
      instances.push({
        id: `inst-${r}-${c}`,
        motifId: 'hex1',
        layer: 'inner_pockets',
        tileRow: r,
        tileCol: c,
        transform: {
          x: 20 + c * 36,
          y: 16 + r * 28,
          scaleX: 1,
          scaleY: 1,
          rotationDeg: 0,
        },
      });
    }
  }

  const doc = buildVectorDocument({
    widthMm: 200,
    heightMm: 100,
    entities: [],
    motifDefinitions: [hexProto],
    motifInstances: instances,
  });

  // Also append outer boundary & rebuild cleanly so both root contour & 15 instances exist
  const fullDoc = buildVectorDocument({
    widthMm: 200,
    heightMm: 100,
    entities: [outer, ...doc.entities],
  });

  assert.equal(fullDoc.motifDefinitions?.length, 1);
  assert.equal(fullDoc.motifInstances?.length, 15);

  const svg = serializeVectorDocumentToSvg(fullDoc);
  assert.ok(svg.includes('<defs>'), 'Expected <defs> block for >= 12 motif instances');
  assert.ok(svg.includes('<use href="#vf-motif-hex1"'), 'Expected <use> references for dense motifs');

  // Round-trip SVG <defs>/<use> back into VectorDocument
  const roundTrip = importSvgToVectorDocument(svg);
  assert.equal(roundTrip.motifInstances?.length, 15);
  assert.equal(resolveWorldPrimitives(roundTrip).length, 16);

  // Pure affine scaling 200mm -> 400mm (2x)
  const scaled = scaleVectorDocument(fullDoc, 400);
  assert.equal(scaled.widthMm, 400);
  assert.equal(scaled.heightMm, 200);
  assert.equal(scaled.motifInstances?.length, 15);
  assert.ok(Math.abs((scaled.motifInstances![1].transform.x ?? 0) - 112) < 1e-4);

  // CncVectorResult pure affine scaling preserves exact counts & aspect ratio without re-tracing
  clearVectorCache();
  const sample = SAMPLE_FIXTURES[0];
  const r200 = getCachedVectorize(sample.buildBuffer(), 200, 'auto', {});
  const r550 = scaleCncVectorResult(r200, 550);
  assert.ok(Math.abs(r550.widthMm - 550) < 0.05);
  assert.ok(Math.abs(r550.heightMm / r550.widthMm - r200.heightMm / r200.widthMm) < 1e-4);
  assert.equal(r550.outerCount, r200.outerCount);
  assert.equal(r550.holeCount, r200.holeCount);
  assert.equal(r550.circleCount, r200.circleCount);
});

test('DXF importer converts $INSUNITS inches -> mm, bulged LWPOLYLINE, CIRCLE, ARC, LINE, and BLOCK/INSERT', () => {
  const dxfInches = [
    '0', 'SECTION',
    '2', 'HEADER',
    '9', '$INSUNITS', '70', '1',
    '0', 'ENDSEC',
    '0', 'SECTION',
    '2', 'BLOCKS',
    '0', 'BLOCK', '2', 'HOLE_SLOT', '10', '0', '20', '0',
    '0', 'CIRCLE', '8', 'INNER_HOLES', '10', '0', '20', '0', '40', '0.25',
    '0', 'ENDBLK',
    '0', 'ENDSEC',
    '0', 'SECTION',
    '2', 'ENTITIES',
    // 10in x 4in rectangle on layer OUTER (bulge 0)
    '0', 'LWPOLYLINE', '8', 'OUTER', '70', '1',
    '10', '0', '20', '0',
    '10', '10', '20', '0',
    '10', '10', '20', '4', '42', '0.41421356',
    '10', '0', '20', '4',
    // Score line
    '0', 'LINE', '8', 'SCORE_ETCH', '10', '2', '20', '2', '11', '8', '21', '2',
    // 2 block inserts
    '0', 'INSERT', '2', 'HOLE_SLOT', '10', '2', '20', '2', '41', '1', '42', '1', '50', '0',
    '0', 'INSERT', '2', 'HOLE_SLOT', '10', '8', '20', '2', '41', '1', '42', '1', '50', '0',
    '0', 'ENDSEC',
    '0', 'EOF',
  ].join('\n');

  const doc = importDxfToVectorDocument(dxfInches, { marginMm: 0 });
  assert.equal(doc.metadata?.sourceKind, 'dxf_vector');
  assert.equal(doc.metadata?.originalUnits, 'in');
  // 10 inches = 254 mm (plus arc bulge extends slightly above y=4in -> check ~254mm width)
  assert.ok(doc.widthMm >= 253.9 && doc.widthMm <= 255);

  const prims = resolveWorldPrimitives(doc);
  const counts = countDocumentPrimitives(doc);
  assert.equal(counts.outerCount, 1);
  assert.equal(counts.circleCount, 2);
  assert.ok(counts.arcCount >= 1, 'Expected DXF bulge=0.4142 to decode into circular_arc');
  assert.equal(counts.featureCount, 1);
  const holes = prims.filter((e): e is CircleEntity => e.kind === 'circle');
  assert.ok(Math.abs(holes[0].r - 6.35) < 0.05, '0.25in radius should become 6.35mm');

  const cam = planSheetCamToolpathFromDocument(doc, { thicknessMm: 2.0, kerfMm: 0.2 });
  assert.equal(cam.status, 'ready');
  assert.ok(cam.operations.length >= 4);
});

test('PDF intake extracts vector geometry in mm or falls back cleanly to embedded raster image', async () => {
  const vecPdfBytes = makeSyntheticVectorPdfBytes();
  const vecRes = await analyzeAndExtractPdf(vecPdfBytes);
  assert.equal(vecRes.kind, 'vector');
  assert.ok(Math.abs(vecRes.widthMm - 101.6) < 0.2);
  assert.ok(Math.abs(vecRes.heightMm - 50.8) < 0.2);
  const counts = countDocumentPrimitives(vecRes.document);
  assert.equal(counts.outerCount, 1);
  assert.equal(counts.holeCount, 1);
  assert.equal(counts.circleCount, 1, '4-cubic Bezier circle should promote cleanly to CircleEntity');
  assert.equal(counts.featureCount, 1);

  const rasPdfBytes = makeSyntheticRasterPdfBytes();
  const rasRes = await analyzeAndExtractPdf(rasPdfBytes);
  assert.equal(rasRes.kind, 'raster_buffer');
  assert.equal(rasRes.raster.width, 4);
  assert.equal(rasRes.raster.height, 4);
});

test('Smart Intake normalizes SVG physical units (in -> mm) and routes vector vs raster cleanly', async () => {
  const inchSvg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="10in" height="5in" viewBox="0 0 1000 500">
  <rect x="50" y="50" width="900" height="400" fill="none" stroke="#000" />
  <circle cx="500" cy="250" r="100" fill="none" stroke="#000" />
</svg>`;

  const svgIntake = await ingestUploadedFileBytes({
    bytes: new TextEncoder().encode(inchSvg),
    fileName: 'bracket.svg',
    mimeType: 'image/svg+xml',
    decodeRasterBytes: async () => {
      throw new Error('Should not rasterize native SVG');
    },
  });

  assert.equal(svgIntake.kind, 'vector');
  assert.equal(svgIntake.sourceKind, 'svg_vector');
  assert.ok(Math.abs(svgIntake.widthMm - 254) < 0.1);
  assert.ok(Math.abs(svgIntake.heightMm - 127) < 0.1);

  const passRes = buildVectorPassThroughResult({
    document: svgIntake.document,
    sourceKind: svgIntake.sourceKind,
  });
  assert.equal(passRes.isVectorPassThrough, true);
  assert.equal(passRes.outerCount, 1);
  assert.equal(passRes.holeCount, 1);
  assert.equal(passRes.circleCount, 1);

  const cam = planSheetCamToolpathFromDocument(passRes.document!, {
    thicknessMm: 2.0,
    kerfMm: 0.2,
  });
  assert.equal(cam.operations.length, 2);

  // Raster PDF fallback via Smart Intake
  const pdfRasterIntake = await ingestUploadedFileBytes({
    bytes: makeSyntheticRasterPdfBytes(),
    fileName: 'scanned-part.pdf',
    mimeType: 'application/pdf',
    decodeRasterBytes: async () => {
      throw new Error('Raw RGB Image XObject should decode directly');
    },
  });
  assert.equal(pdfRasterIntake.kind, 'raster');
  assert.equal(pdfRasterIntake.sourceKind, 'pdf_raster');
  assert.equal(pdfRasterIntake.raster.width, 4);
});
