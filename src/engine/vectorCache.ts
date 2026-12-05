import {
  planSheetCamToolpathFromDocument,
  SheetCamOptions,
  SheetCamPlan,
} from './camToolpath';
import { validateCamManufacturabilityFromDocument } from './camValidator';
import { preprocessForCnc, PreprocessCncOptions } from './preprocessor';
import {
  CncPreprocessResult,
  CncVectorResult,
  EngineMode,
  RasterBuffer,
  VectorizeOptions,
} from './types';
import { buildVectorDocument, scaleVectorDocument, serializeVectorDocumentToSvg, VectorDocument } from './vectorDocument';
import { vectorizeCncRaster } from './vectorizer';

const rasterHashCache = new WeakMap<Uint8ClampedArray, string>();
const preprocessCache = new Map<string, CncPreprocessResult>();
const baseVectorCache = new Map<string, CncVectorResult>();
const vectorResultCache = new Map<string, CncVectorResult>();
const camPlanCache = new Map<string, SheetCamPlan>();
const docHashCache = new WeakMap<VectorDocument, string>();

const MAX_PREPROCESS_CACHE = 6;
const MAX_BASE_VECTOR_CACHE = 8;
const MAX_VECTOR_CACHE = 12;
const MAX_CAM_PLAN_CACHE = 16;

function lruSet<K, V>(map: Map<K, V>, key: K, val: V, maxSize: number): void {
  if (map.has(key)) map.delete(key);
  map.set(key, val);
  while (map.size > maxSize) {
    const oldest = map.keys().next().value;
    if (oldest !== undefined) map.delete(oldest);
    else break;
  }
}

export function hashRasterBuffer(source: RasterBuffer): string {
  const hit = rasterHashCache.get(source.data);
  if (hit) return `${source.width}x${source.height}:${hit}`;

  let h = 2166136261 >>> 0;
  const len = source.data.length;
  const stride = Math.max(4, Math.floor(len / 4096) & ~3);
  for (let i = 0; i < len; i += stride) {
    h ^= source.data[i];
    h = Math.imul(h, 16777619) >>> 0;
    h ^= source.data[i + 1] ?? 0;
    h = Math.imul(h, 16777619) >>> 0;
    h ^= source.data[i + 2] ?? 0;
    h = Math.imul(h, 16777619) >>> 0;
    h ^= source.data[i + 3] ?? 0;
    h = Math.imul(h, 16777619) >>> 0;
  }
  const digest = `${len}:${h.toString(36)}`;
  rasterHashCache.set(source.data, digest);
  return `${source.width}x${source.height}:${digest}`;
}

function stableJson(val: unknown): string {
  if (val === null || val === undefined) return '';
  if (typeof val !== 'object') return String(val);
  if (Array.isArray(val)) return `[${val.map(stableJson).join(',')}]`;
  const entries = Object.entries(val as Record<string, unknown>)
    .filter(([, v]) => v !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${entries.map(([k, v]) => `${k}:${stableJson(v)}`).join(',')}}`;
}

export function getCachedPreprocessed(
  source: RasterBuffer,
  options: PreprocessCncOptions = {},
): CncPreprocessResult {
  const key = [
    hashRasterBuffer(source),
    options.smoothingRadiusPx ?? 'auto',
    options.preserveNativeResolution ?? true,
    options.skipResampling ?? false,
    options.sharpenMode ?? 'off',
    options.sharpenAmount ?? 'auto',
  ].join('|');

  const hit = preprocessCache.get(key);
  if (hit) {
    lruSet(preprocessCache, key, hit, MAX_PREPROCESS_CACHE);
    return hit;
  }
  const computed = preprocessForCnc(source, options);
  lruSet(preprocessCache, key, computed, MAX_PREPROCESS_CACHE);
  return computed;
}

export function revalidateVectorResultCam(
  result: CncVectorResult,
  params: { kerfMm: number; minBridgeMm: number; minHoleMm: number },
): CncVectorResult {
  const kerfMm = Math.max(0.05, params.kerfMm);
  const minBridgeMm = Math.max(0.1, params.minBridgeMm);
  const minHoleMm = Math.max(0.1, params.minHoleMm);

  if (
    Math.abs(result.validation.kerfMm - kerfMm) < 1e-4 &&
    Math.abs(result.validation.minBridgeMm - minBridgeMm) < 1e-4 &&
    Math.abs(result.validation.minHoleMm - minHoleMm) < 1e-4
  ) {
    return result;
  }

  const doc =
    result.document ??
    buildVectorDocument({
      widthMm: result.widthMm,
      heightMm: result.heightMm,
      entities: [],
    });

  const validation = validateCamManufacturabilityFromDocument({
    document: doc,
    kerfMm,
    minBridgeMm,
    minHoleMm,
    isFilledGraphicMode: result.resolvedMode === 'contour_logo',
  });

  return {
    ...result,
    validation,
  };
}

/**
 * Strips heavy pixel typed arrays (`binaryMask`, `edt`, `inkField`, `smoothedRgb`) when returning
 * results across Web Worker `postMessage` boundaries without mutating the worker's internal cached object.
 */
export function stripPreprocessedBuffers(result: CncVectorResult): CncVectorResult {
  return {
    ...result,
    preprocessed: {
      ...result.preprocessed,
      binaryMask: new Uint8Array(0),
      edt: new Float32Array(0),
      inkField: new Float32Array(0),
      smoothedRgb: null,
    },
  };
}

/**
 * Instant pure affine width scaling on an already-computed `CncVectorResult` (<5 ms).
 * Scales canonical `VectorDocument`s (`document`, `centerlineDocument`, `contourDocument`),
 * re-serializes output SVGs cleanly, and re-runs CAM validation without re-tracing raster pixels.
 */
export function scaleCncVectorResult(
  result: CncVectorResult,
  nextWidthMm: number,
  camParams?: { kerfMm: number; minBridgeMm: number; minHoleMm: number },
): CncVectorResult {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const safeTargetW = Math.max(1, nextWidthMm);
  const curW = Math.max(1e-4, result.widthMm);
  const s = safeTargetW / curW;

  const kerfMm = Math.max(0.05, camParams?.kerfMm ?? result.validation.kerfMm);
  const minBridgeMm = Math.max(0.1, camParams?.minBridgeMm ?? result.validation.minBridgeMm);
  const minHoleMm = Math.max(0.1, camParams?.minHoleMm ?? result.validation.minHoleMm);

  if (Math.abs(s - 1) <= 1e-5) {
    return revalidateVectorResultCam(result, { kerfMm, minBridgeMm, minHoleMm });
  }

  const baseDoc =
    result.document ??
    buildVectorDocument({
      widthMm: result.widthMm,
      heightMm: result.heightMm,
      entities: [],
    });
  const scaledDoc = scaleVectorDocument(baseDoc, safeTargetW);
  const scaledSvg = serializeVectorDocumentToSvg(scaledDoc);

  const scaledClDoc = result.centerlineDocument
    ? scaleVectorDocument(result.centerlineDocument, safeTargetW)
    : null;
  const scaledCtDoc = result.contourDocument
    ? scaleVectorDocument(result.contourDocument, safeTargetW)
    : null;
  const scaledClSvg = scaledClDoc ? serializeVectorDocumentToSvg(scaledClDoc) : null;
  const scaledCtSvg = scaledCtDoc ? serializeVectorDocumentToSvg(scaledCtDoc) : null;

  let scaledDualView = result.dualView;
  if (result.dualView && result.dualView.available) {
    const dvClDoc = result.dualView.centerlineDocument
      ? result.dualView.centerlineDocument === result.centerlineDocument
        ? scaledClDoc
        : scaleVectorDocument(result.dualView.centerlineDocument, safeTargetW)
      : scaledClDoc;
    const dvCtDoc = result.dualView.contourDocument
      ? result.dualView.contourDocument === result.contourDocument
        ? scaledCtDoc
        : scaleVectorDocument(result.dualView.contourDocument, safeTargetW)
      : scaledCtDoc;
    const dvClSvg = dvClDoc ? serializeVectorDocumentToSvg(dvClDoc) : result.dualView.centerlineSvg;
    const dvCtSvg = dvCtDoc ? serializeVectorDocumentToSvg(dvCtDoc) : result.dualView.contourSvg;
    scaledDualView = {
      ...result.dualView,
      centerlineSvg: dvClSvg,
      contourSvg: dvCtSvg,
      centerlineDocument: dvClDoc,
      contourDocument: dvCtDoc,
    };
  }

  const validation = validateCamManufacturabilityFromDocument({
    document: scaledDoc,
    kerfMm,
    minBridgeMm,
    minHoleMm,
    isFilledGraphicMode: result.resolvedMode === 'contour_logo',
  });

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const byteLen =
    typeof TextEncoder !== 'undefined' ? new TextEncoder().encode(scaledSvg).length : scaledSvg.length;

  return {
    ...result,
    svg: scaledSvg,
    svgBytes: byteLen,
    widthMm: Number(scaledDoc.widthMm.toFixed(3)),
    heightMm: Number(scaledDoc.heightMm.toFixed(3)),
    estimatedStrokeWidthMm: Number((result.estimatedStrokeWidthMm * s).toFixed(4)),
    autoGridDetected: result.autoGridDetected
      ? {
          ...result.autoGridDetected,
          dxMm: Number((result.autoGridDetected.dxMm * s).toFixed(4)),
          dyMm: Number((result.autoGridDetected.dyMm * s).toFixed(4)),
        }
      : null,
    document: scaledDoc,
    centerlineDocument: scaledClDoc,
    contourDocument: scaledCtDoc,
    centerlineSvg: scaledClSvg,
    contourSvg: scaledCtSvg,
    dualView: scaledDualView,
    validation,
    elapsedMs: Number(Math.max(0.1, t1 - t0).toFixed(2)),
  };
}

export function getCachedVectorize(
  source: RasterBuffer,
  targetWidthMm = 400,
  mode: EngineMode = 'auto',
  options: VectorizeOptions = {},
): CncVectorResult {
  const kerfMm = Math.max(0.05, options.kerfMm ?? 0.2);
  const minBridgeMm = Math.max(0.1, options.minBridgeMm ?? 1.0);
  const minHoleMm = Math.max(0.1, options.minHoleMm ?? 0.8);

  const baseKey = [
    hashRasterBuffer(source),
    mode,
    stableJson({
      ...options,
      kerfMm: undefined,
      minBridgeMm: undefined,
      minHoleMm: undefined,
      sourceMetadata: options.sourceMetadata
        ? {
            fileName: options.sourceMetadata.fileName,
            originalWidth: options.sourceMetadata.originalWidth,
            originalHeight: options.sourceMetadata.originalHeight,
          }
        : undefined,
    }),
  ].join('|');

  const geomKey = `${baseKey}|w=${Number(targetWidthMm.toFixed(3))}`;

  const hit = vectorResultCache.get(geomKey);
  if (hit) {
    lruSet(vectorResultCache, geomKey, hit, MAX_VECTOR_CACHE);
    return revalidateVectorResultCam(hit, { kerfMm, minBridgeMm, minHoleMm });
  }

  // If geometry was already traced for this raster + options at another width,
  // perform exact pure affine transform without re-tracing pixels.
  const baseHit = baseVectorCache.get(baseKey);
  if (baseHit) {
    const scaled = scaleCncVectorResult(baseHit, targetWidthMm, {
      kerfMm,
      minBridgeMm,
      minHoleMm,
    });
    lruSet(vectorResultCache, geomKey, scaled, MAX_VECTOR_CACHE);
    return scaled;
  }

  const preserveNativeResolution = options.preserveNativeResolution ?? true;
  const maxDirectPx = Math.max(1024, options.maxDirectPx ?? 2800);
  const enableTiling = options.enableTiling ?? true;
  const longestNative = Math.max(source.width, source.height);

  const cachedPre =
    preserveNativeResolution && enableTiling && longestNative > maxDirectPx
      ? undefined
      : getCachedPreprocessed(source, {
          targetLongestPx: 900,
          maxUpscaledPx: 2000,
          smoothingRadiusPx: options.smoothingRadiusPx,
          preserveNativeResolution,
          skipResampling: options.skipResampling ?? false,
          sharpenMode: options.sharpenMode ?? 'off',
          sharpenAmount: options.sharpenAmount,
          sourceMetadata: options.sourceMetadata,
        });

  const base = vectorizeCncRaster(source, targetWidthMm, mode, cachedPre, options);
  lruSet(baseVectorCache, baseKey, base, MAX_BASE_VECTOR_CACHE);
  lruSet(vectorResultCache, geomKey, base, MAX_VECTOR_CACHE);
  return revalidateVectorResultCam(base, { kerfMm, minBridgeMm, minHoleMm });
}

function getDocCacheId(doc: VectorDocument): string {
  let id = docHashCache.get(doc);
  if (!id) {
    id = `doc:${doc.widthMm.toFixed(2)}x${doc.heightMm.toFixed(2)}:${doc.entities.length}:${Math.random().toString(36).slice(2, 9)}`;
    docHashCache.set(doc, id);
  }
  return id;
}

export function getCachedSheetCamPlan(
  doc: VectorDocument,
  options: SheetCamOptions = {},
): SheetCamPlan {
  const key = `${getDocCacheId(doc)}|${stableJson(options)}`;
  const hit = camPlanCache.get(key);
  if (hit) {
    lruSet(camPlanCache, key, hit, MAX_CAM_PLAN_CACHE);
    return hit;
  }
  const plan = planSheetCamToolpathFromDocument(doc, options);
  lruSet(camPlanCache, key, plan, MAX_CAM_PLAN_CACHE);
  return plan;
}

export function clearVectorCache(): void {
  preprocessCache.clear();
  baseVectorCache.clear();
  vectorResultCache.clear();
  camPlanCache.clear();
}
