import {
  planSheetCamToolpath,
  SheetCamOptions,
  SheetCamPlan,
} from '../engine/camToolpath';
import {
  CncVectorResult,
  EngineMode,
  RasterBuffer,
  VectorizeOptions,
} from '../engine/types';
import {
  getCachedSheetCamPlan,
  getCachedVectorize,
  hashRasterBuffer,
  scaleCncVectorResult,
  stripPreprocessedBuffers,
} from '../engine/vectorCache';
import { VectorDocument } from '../engine/vectorDocument';

export type WorkerRequest =
  | {
      type: 'VECTORIZE_RASTER';
      requestId: number;
      source: RasterBuffer;
      targetWidthMm: number;
      mode: EngineMode;
      options: VectorizeOptions;
    }
  | {
      type: 'PLAN_CAM';
      requestId: number;
      document: VectorDocument | null;
      fallbackSvg?: string;
      options: SheetCamOptions;
    };

export type WorkerResponse =
  | {
      type: 'VECTORIZE_RESULT';
      requestId: number;
      result: CncVectorResult;
      action: 'vectorize_worker' | 'scale_transform';
    }
  | {
      type: 'CAM_PLAN_RESULT';
      requestId: number;
      plan: SheetCamPlan;
    }
  | {
      type: 'ERROR';
      requestId: number;
      kind: 'vectorize' | 'cam';
      error: string;
    };

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
  postMessage: (msg: WorkerResponse) => void;
};

let lastBaseKey = '';
let lastBaseResult: CncVectorResult | null = null;

function buildBaseKey(
  source: RasterBuffer,
  mode: EngineMode,
  options: VectorizeOptions,
): string {
  const cleanOpts: Record<string, unknown> = {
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
  };
  const keys = Object.keys(cleanOpts).sort();
  return `${hashRasterBuffer(source)}|${mode}|${keys.map((k) => `${k}=${JSON.stringify(cleanOpts[k])}`).join('&')}`;
}

workerScope.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  if (!msg) return;

  if (msg.type === 'VECTORIZE_RASTER') {
    try {
      const baseKey = buildBaseKey(msg.source, msg.mode, msg.options);
      if (lastBaseResult && lastBaseKey === baseKey) {
        const scaled = scaleCncVectorResult(lastBaseResult, msg.targetWidthMm, {
          kerfMm: msg.options.kerfMm ?? lastBaseResult.validation.kerfMm,
          minBridgeMm: msg.options.minBridgeMm ?? lastBaseResult.validation.minBridgeMm,
          minHoleMm: msg.options.minHoleMm ?? lastBaseResult.validation.minHoleMm,
        });
        workerScope.postMessage({
          type: 'VECTORIZE_RESULT',
          requestId: msg.requestId,
          result: stripPreprocessedBuffers(scaled),
          action: 'scale_transform',
        });
        return;
      }

      const rawResult = getCachedVectorize(
        msg.source,
        msg.targetWidthMm,
        msg.mode,
        msg.options,
      );
      lastBaseKey = baseKey;
      lastBaseResult = rawResult;
      workerScope.postMessage({
        type: 'VECTORIZE_RESULT',
        requestId: msg.requestId,
        result: stripPreprocessedBuffers(rawResult),
        action: 'vectorize_worker',
      });
    } catch (err) {
      workerScope.postMessage({
        type: 'ERROR',
        requestId: msg.requestId,
        kind: 'vectorize',
        error: err instanceof Error ? err.message : 'Worker vectorization failed',
      });
    }
    return;
  }

  if (msg.type === 'PLAN_CAM') {
    try {
      const plan = msg.document
        ? getCachedSheetCamPlan(msg.document, msg.options)
        : planSheetCamToolpath(msg.fallbackSvg ?? '', msg.options);
      workerScope.postMessage({
        type: 'CAM_PLAN_RESULT',
        requestId: msg.requestId,
        plan,
      });
    } catch (err) {
      workerScope.postMessage({
        type: 'ERROR',
        requestId: msg.requestId,
        kind: 'cam',
        error: err instanceof Error ? err.message : 'Worker CAM planning failed',
      });
    }
  }
};
