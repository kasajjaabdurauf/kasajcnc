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
  stripPreprocessedBuffers,
} from '../engine/vectorCache';
import { VectorDocument } from '../engine/vectorDocument';
import type { WorkerRequest, WorkerResponse } from './vectorEngine.worker';

export class SupersededJobError extends Error {
  readonly superseded = true;
  constructor(message = 'Job superseded by newer request') {
    super(message);
    this.name = 'SupersededJobError';
  }
}

interface PendingJob<T> {
  resolve: (value: T) => void;
  reject: (err: unknown) => void;
}

class VectorEngineWorkerClient {
  private worker: Worker | null = null;
  private nextRequestId = 1;
  private latestVectorRequestId = 0;
  private latestCamRequestId = 0;
  private lastRasterSignature = '';
  private pendingVector = new Map<
    number,
    PendingJob<{ result: CncVectorResult; action: 'vectorize_worker' | 'scale_transform' }>
  >();
  private pendingCam = new Map<number, PendingJob<SheetCamPlan>>();

  private ensureWorker(): Worker | null {
    if (typeof Worker === 'undefined') return null;
    if (this.worker) return this.worker;
    try {
      const w = new Worker(new URL('./vectorEngine.worker.ts', import.meta.url), {
        type: 'module',
      });
      w.onmessage = (ev: MessageEvent<WorkerResponse>) => {
        this.handleMessage(ev.data);
      };
      w.onerror = (err) => {
        const message = err instanceof ErrorEvent ? err.message : 'Worker runtime error';
        this.rejectAllPending(new Error(message));
        this.disposeWorker();
      };
      this.worker = w;
      return w;
    } catch {
      return null;
    }
  }

  private rejectAllPending(err: unknown): void {
    for (const [, p] of this.pendingVector) p.reject(err);
    this.pendingVector.clear();
    for (const [, p] of this.pendingCam) p.reject(err);
    this.pendingCam.clear();
  }

  private disposeWorker(): void {
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {
        // ignore termination error
      }
      this.worker = null;
    }
  }

  private handleMessage(msg: WorkerResponse): void {
    if (!msg) return;
    if (msg.type === 'VECTORIZE_RESULT') {
      const job = this.pendingVector.get(msg.requestId);
      if (!job) return;
      this.pendingVector.delete(msg.requestId);
      if (msg.requestId !== this.latestVectorRequestId) {
        job.reject(new SupersededJobError());
        return;
      }
      job.resolve({ result: msg.result, action: msg.action });
      return;
    }

    if (msg.type === 'CAM_PLAN_RESULT') {
      const job = this.pendingCam.get(msg.requestId);
      if (!job) return;
      this.pendingCam.delete(msg.requestId);
      if (msg.requestId !== this.latestCamRequestId) {
        job.reject(new SupersededJobError());
        return;
      }
      job.resolve(msg.plan);
      return;
    }

    if (msg.type === 'ERROR') {
      if (msg.kind === 'vectorize') {
        const job = this.pendingVector.get(msg.requestId);
        if (job) {
          this.pendingVector.delete(msg.requestId);
          job.reject(new Error(msg.error));
        }
      } else {
        const job = this.pendingCam.get(msg.requestId);
        if (job) {
          this.pendingCam.delete(msg.requestId);
          job.reject(new Error(msg.error));
        }
      }
    }
  }

  async vectorizeRaster(params: {
    source: RasterBuffer;
    targetWidthMm: number;
    mode: EngineMode;
    options: VectorizeOptions;
  }): Promise<{ result: CncVectorResult; action: 'vectorize_worker' | 'scale_transform' }> {
    const sig = hashRasterBuffer(params.source);
    const rasterChangedWhileBusy =
      this.pendingVector.size > 0 && this.lastRasterSignature !== '' && this.lastRasterSignature !== sig;
    this.lastRasterSignature = sig;

    // Supersede all in-flight vectorize jobs immediately
    for (const [oldId, job] of this.pendingVector.entries()) {
      this.pendingVector.delete(oldId);
      job.reject(new SupersededJobError());
    }

    // If a new file upload supersedes an active heavy trace, terminate the worker thread immediately to free CPU
    if (rasterChangedWhileBusy) {
      for (const [oldCamId, camJob] of this.pendingCam.entries()) {
        this.pendingCam.delete(oldCamId);
        camJob.reject(new SupersededJobError());
      }
      this.disposeWorker();
    }

    const requestId = this.nextRequestId++;
    this.latestVectorRequestId = requestId;

    const worker = this.ensureWorker();
    if (!worker) {
      const res = getCachedVectorize(
        params.source,
        params.targetWidthMm,
        params.mode,
        params.options,
      );
      return { result: stripPreprocessedBuffers(res), action: 'vectorize_worker' };
    }

    return new Promise((resolve, reject) => {
      this.pendingVector.set(requestId, { resolve, reject });
      const payload: WorkerRequest = {
        type: 'VECTORIZE_RASTER',
        requestId,
        source: params.source,
        targetWidthMm: params.targetWidthMm,
        mode: params.mode,
        options: params.options,
      };
      worker.postMessage(payload);
    });
  }

  async planCam(params: {
    document: VectorDocument | null;
    fallbackSvg?: string;
    options: SheetCamOptions;
  }): Promise<SheetCamPlan> {
    for (const [oldId, job] of this.pendingCam.entries()) {
      this.pendingCam.delete(oldId);
      job.reject(new SupersededJobError());
    }

    const requestId = this.nextRequestId++;
    this.latestCamRequestId = requestId;

    const worker = this.ensureWorker();
    if (!worker) {
      return params.document
        ? getCachedSheetCamPlan(params.document, params.options)
        : planSheetCamToolpath(params.fallbackSvg ?? '', params.options);
    }

    return new Promise((resolve, reject) => {
      this.pendingCam.set(requestId, { resolve, reject });
      const payload: WorkerRequest = {
        type: 'PLAN_CAM',
        requestId,
        document: params.document,
        fallbackSvg: params.fallbackSvg,
        options: params.options,
      };
      worker.postMessage(payload);
    });
  }
}

export const vectorWorkerClient = new VectorEngineWorkerClient();
