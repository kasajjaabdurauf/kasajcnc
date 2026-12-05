import { validateCamManufacturabilityFromDocument } from './camValidator';
import { importDxfToVectorDocument } from './dxfImporter';
import { analyzeAndExtractPdf } from './pdfIntake';
import {
  CncLayerName,
  CncPreprocessResult,
  CncVectorResult,
  RasterBuffer,
  SourceRasterMetadata,
} from './types';
import {
  buildVectorDocument,
  computePrimitiveBoundsMm,
  countDocumentPrimitives,
  importSvgToVectorDocument,
  layerToOperationType,
  serializeVectorDocumentToSvg,
  VectorDocument,
} from './vectorDocument';

export type SmartIntakeVectorResult = {
  kind: 'vector';
  sourceKind: 'svg_vector' | 'dxf_vector' | 'pdf_vector';
  fileName: string;
  baseName: string;
  document: VectorDocument;
  previewSvg: string;
  previewUrl: string;
  widthMm: number;
  heightMm: number;
  originalUnits: string;
};

export type SmartIntakeRasterResult = {
  kind: 'raster';
  sourceKind: 'raster' | 'pdf_raster';
  fileName: string;
  baseName: string;
  raster: RasterBuffer;
  widthMmHint?: number;
  metadata: Partial<SourceRasterMetadata>;
};

export type SmartIntakeResult = SmartIntakeVectorResult | SmartIntakeRasterResult;

function stripExt(name: string): string {
  return name.replace(/\.[^.]+$/, '') || 'uploaded-part';
}

function sniffFormat(
  fileName: string,
  mimeType: string,
  bytes: Uint8Array,
): 'svg' | 'dxf' | 'pdf' | 'raster' {
  const lowName = fileName.toLowerCase();
  const lowMime = mimeType.toLowerCase();

  if (lowName.endsWith('.svg') || lowMime.includes('svg')) return 'svg';
  if (lowName.endsWith('.dxf') || lowMime.includes('dxf')) return 'dxf';
  if (lowName.endsWith('.pdf') || lowMime.includes('pdf')) return 'pdf';

  // Sniff header bytes when extension/MIME is missing
  const head = String.fromCharCode(...bytes.subarray(0, Math.min(256, bytes.length))).trimStart();
  if (head.startsWith('%PDF-')) return 'pdf';
  if (head.startsWith('<svg') || (head.startsWith('<?xml') && head.includes('<svg'))) return 'svg';
  if (/^\s*0\r?\nSECTION\r?\n/m.test(head) || /\bENTITIES\b/.test(head)) return 'dxf';

  return 'raster';
}

/**
 * Classifies flat external SVG documents (where all shapes defaulted to `outer_perimeter`)
 * so enclosed shapes become `inner_pockets` and open strokes become `centerlines_score`.
 * Explicit multi-layer VectorForge SVGs are returned untouched.
 */
export function classifyExternalSvgDocument(doc: VectorDocument): VectorDocument {
  const hasExplicitSubLayers = doc.entities.some(
    (e) =>
      e.layer === 'inner_pockets' ||
      e.layer === 'holes' ||
      e.layer === 'centerlines_score' ||
      e.layer === 'centerlines' ||
      e.layer === 'features',
  );
  if (hasExplicitSubLayers || doc.entities.length === 0) return doc;

  const updated = doc.entities.map((e) => ({ ...e }));
  const closedRootIndices: Array<{
    idx: number;
    minX: number;
    minY: number;
    maxX: number;
    maxY: number;
    area: number;
  }> = [];

  for (let i = 0; i < updated.length; i++) {
    const ent = updated[i];
    if (ent.kind === 'group' || ent.kind === 'instance') continue;
    if (ent.kind === 'line' || ent.kind === 'circular_arc' || ent.kind === 'quadratic_bezier' || ent.kind === 'cubic_bezier' || (ent.kind === 'contour' && !ent.closed)) {
      const layer: CncLayerName = 'centerlines_score';
      ent.layer = layer;
      ent.manufacturing = {
        ...ent.manufacturing,
        layer,
        operationType: 'score',
        kerfSide: 'center',
      };
      continue;
    }
    if (!ent.parentId) {
      const b = computePrimitiveBoundsMm(ent);
      closedRootIndices.push({
        idx: i,
        minX: b.minX,
        minY: b.minY,
        maxX: b.maxX,
        maxY: b.maxY,
        area: b.areaApprox,
      });
    }
  }

  closedRootIndices.sort((a, b) => b.area - a.area);
  for (let k = 1; k < closedRootIndices.length; k++) {
    const cur = closedRootIndices[k];
    const enclosed = closedRootIndices.slice(0, k).some(
      (outer) =>
        updated[outer.idx].layer === 'outer_perimeter' &&
        cur.minX >= outer.minX - 0.1 &&
        cur.maxX <= outer.maxX + 0.1 &&
        cur.minY >= outer.minY - 0.1 &&
        cur.maxY <= outer.maxY + 0.1 &&
        outer.area > cur.area * 1.04,
    );
    if (enclosed) {
      const ent = updated[cur.idx];
      ent.layer = 'inner_pockets';
      ent.manufacturing = {
        ...ent.manufacturing,
        layer: 'inner_pockets',
        operationType: 'cut_inner',
        kerfSide: 'inside',
      };
    }
  }

  return buildVectorDocument({
    widthMm: doc.widthMm,
    heightMm: doc.heightMm,
    decimals: doc.decimals ?? 3,
    solidContour: doc.solidContour,
    entities: updated,
    metadata: {
      ...doc.metadata,
      sourceKind: doc.metadata?.sourceKind ?? 'svg_vector',
    },
  });
}

export async function ingestUploadedFileBytes(params: {
  bytes: Uint8Array;
  fileName: string;
  mimeType?: string;
  fileSizeBytes?: number;
  decodeRasterBytes: (bytes: Uint8Array, mimeType: string) => Promise<RasterBuffer>;
}): Promise<SmartIntakeResult> {
  const { bytes, fileName, mimeType = '', fileSizeBytes = bytes.byteLength, decodeRasterBytes } = params;
  const baseName = stripExt(fileName);
  const format = sniffFormat(fileName, mimeType, bytes);

  if (format === 'svg') {
    const text = new TextDecoder('utf-8').decode(bytes);
    const rawDoc = importSvgToVectorDocument(text);
    const doc = classifyExternalSvgDocument({
      ...rawDoc,
      metadata: {
        ...rawDoc.metadata,
        sourceKind: 'svg_vector',
      },
    });
    const previewSvg = serializeVectorDocumentToSvg(doc);
    return {
      kind: 'vector',
      sourceKind: 'svg_vector',
      fileName,
      baseName,
      document: doc,
      previewSvg,
      previewUrl: `data:image/svg+xml;charset=utf-8,${encodeURIComponent(previewSvg)}`,
      widthMm: doc.widthMm,
      heightMm: doc.heightMm,
      originalUnits: doc.metadata?.originalUnits ?? 'mm',
    };
  }

  if (format === 'dxf') {
    const text = new TextDecoder('utf-8').decode(bytes);
    const doc = importDxfToVectorDocument(text);
    const previewSvg = serializeVectorDocumentToSvg(doc);
    return {
      kind: 'vector',
      sourceKind: 'dxf_vector',
      fileName,
      baseName,
      document: doc,
      previewSvg,
      previewUrl: `data:image/svg+xml;charset=utf-8,${encodeURIComponent(previewSvg)}`,
      widthMm: doc.widthMm,
      heightMm: doc.heightMm,
      originalUnits: doc.metadata?.originalUnits ?? 'mm',
    };
  }

  if (format === 'pdf') {
    const pdfRes = await analyzeAndExtractPdf(bytes);
    if (pdfRes.kind === 'vector') {
      const previewSvg = serializeVectorDocumentToSvg(pdfRes.document);
      return {
        kind: 'vector',
        sourceKind: 'pdf_vector',
        fileName,
        baseName,
        document: pdfRes.document,
        previewSvg,
        previewUrl: `data:image/svg+xml;charset=utf-8,${encodeURIComponent(previewSvg)}`,
        widthMm: pdfRes.widthMm,
        heightMm: pdfRes.heightMm,
        originalUnits: 'pt',
      };
    }

    const raster =
      pdfRes.kind === 'raster_buffer'
        ? pdfRes.raster
        : await decodeRasterBytes(pdfRes.bytes, pdfRes.mimeType);
    return {
      kind: 'raster',
      sourceKind: 'pdf_raster',
      fileName,
      baseName,
      raster,
      widthMmHint: pdfRes.widthMm,
      metadata: {
        originalWidth: raster.width,
        originalHeight: raster.height,
        pixelFormat: 'rgba8',
        dpiX: null,
        dpiY: null,
        aspectRatio: raster.width / Math.max(1, raster.height),
        fileSizeBytes,
        fileName,
        mimeType: mimeType || 'application/pdf',
      },
    };
  }

  const raster = await decodeRasterBytes(bytes, mimeType || 'image/png');
  return {
    kind: 'raster',
    sourceKind: 'raster',
    fileName,
    baseName,
    raster,
    metadata: {
      originalWidth: raster.width,
      originalHeight: raster.height,
      pixelFormat: 'rgba8',
      dpiX: null,
      dpiY: null,
      aspectRatio: raster.width / Math.max(1, raster.height),
      fileSizeBytes,
      fileName,
      mimeType: mimeType || 'image/png',
    },
  };
}

export function buildVectorPassThroughResult(params: {
  document: VectorDocument;
  sourceKind: 'svg_vector' | 'dxf_vector' | 'pdf_vector';
  kerfMm?: number;
  minBridgeMm?: number;
  minHoleMm?: number;
}): CncVectorResult {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const doc = params.document;
  const svg = serializeVectorDocumentToSvg(doc);
  const counts = countDocumentPrimitives(doc);
  const kerfMm = Math.max(0.05, params.kerfMm ?? 0.2);
  const minBridgeMm = Math.max(0.1, params.minBridgeMm ?? 1.0);
  const minHoleMm = Math.max(0.1, params.minHoleMm ?? 0.8);

  const validation = validateCamManufacturabilityFromDocument({
    document: doc,
    kerfMm,
    minBridgeMm,
    minHoleMm,
    isFilledGraphicMode: false,
  });

  const pxW = Math.max(1, Math.round(doc.widthMm));
  const pxH = Math.max(1, Math.round(doc.heightMm));
  const emptyPre: CncPreprocessResult = {
    binaryMask: new Uint8Array(0),
    edt: new Float32Array(0),
    inkField: new Float32Array(0),
    smoothedRgb: null,
    isColorImage: false,
    shadingNormalized: false,
    isoLevel: 128,
    width: pxW,
    height: pxH,
    originalWidth: pxW,
    originalHeight: pxH,
    upscaleFactor: 1,
    otsuThreshold: 128,
    smoothingRadiusPx: 0,
  };

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const svgBytes =
    typeof TextEncoder !== 'undefined' ? new TextEncoder().encode(svg).length : svg.length;

  return {
    svg,
    widthMm: Number(doc.widthMm.toFixed(3)),
    heightMm: Number(doc.heightMm.toFixed(3)),
    pixelWidth: pxW,
    pixelHeight: pxH,
    originalWidth: pxW,
    originalHeight: pxH,
    upscaleFactor: 1,
    requestedMode: 'auto',
    resolvedMode: 'cad_centerline',
    outerCount: counts.outerCount,
    holeCount: counts.holeCount,
    featureCount: counts.featureCount,
    centerlineCount: counts.centerlineCount,
    lineCount: counts.lineCount,
    circleCount: counts.circleCount,
    arcCount: counts.arcCount,
    bezierCount: counts.bezierCount,
    dedupedSegments: 0,
    filteredNoiseCount: 0,
    paletteColors: [],
    otsuThreshold: 128,
    smoothingRadiusPx: 0,
    minAreaPx2: 0,
    symmetryMode: 'none',
    tileRepeatApplied: false,
    autoGridDetected: null,
    validation,
    svgBytes,
    elapsedMs: Number(Math.max(0.1, t1 - t0).toFixed(2)),
    preprocessed: emptyPre,
    isLineArt: false,
    hollowTextDetected: false,
    perimeterAreaRatio: 0,
    estimatedStrokeWidthMm: 0,
    centerlineSvg: null,
    contourSvg: null,
    dualView: null,
    document: doc,
    centerlineDocument: null,
    contourDocument: null,
    sourceKind: params.sourceKind,
    isVectorPassThrough: true,
  };
}
