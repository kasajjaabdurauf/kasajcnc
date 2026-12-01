import { validateCamManufacturability } from './camValidator';
import {
  buildGlobalAnalysisProxy,
  computeSourceQualityDiagnostic,
  cropRasterBuffer,
} from './sourcePipeline';
import { formatCoord, serializeCncSvg } from './svgPostprocess';
import {
  CncCircle,
  CncLayerName,
  CncPath,
  CncPreprocessResult,
  CncVectorResult,
  DualViewPayload,
  EngineMode,
  Point,
  PreprocessingVersionRecord,
  RasterBuffer,
  ResolvedMode,
  SourceQualityDiagnostic,
  TilingSummary,
  VectorizeOptions,
} from './types';

export interface TileRectPx {
  index: number;
  x0: number;
  y0: number;
  w: number;
  h: number;
  leftClipped: boolean;
  topClipped: boolean;
  rightClipped: boolean;
  bottomClipped: boolean;
}

export type TileVectorizeRunner = (
  source: RasterBuffer,
  targetWidthMm: number,
  mode: EngineMode,
  cachedPreprocessed: CncPreprocessResult | undefined,
  options: VectorizeOptions,
) => CncVectorResult;

/**
 * Offsets all absolute coordinates in an SVG path `d` string by `(dxMm, dyMm)`.
 */
export function offsetSvgPathD(
  d: string,
  dxMm: number,
  dyMm: number,
  decimals = 3,
): string {
  const tokens = d.match(/[a-zA-Z]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/g);
  if (!tokens) return d;

  const out: string[] = [];
  let i = 0;
  let cmd = '';
  let isFirstMove = true;

  while (i < tokens.length) {
    const t = tokens[i];
    if (/^[a-zA-Z]$/.test(t)) {
      cmd = t;
      out.push(cmd);
      i++;
      continue;
    }

    const uc = cmd.toUpperCase();
    const isRel = cmd === cmd.toLowerCase();

    if (uc === 'M' || uc === 'L' || uc === 'T') {
      const x = parseFloat(tokens[i++]);
      const y = parseFloat(tokens[i++]);
      if (!isRel || (uc === 'M' && isFirstMove)) {
        out.push(formatCoord(x + dxMm, decimals), formatCoord(y + dyMm, decimals));
      } else {
        out.push(formatCoord(x, decimals), formatCoord(y, decimals));
      }
      if (uc === 'M') {
        isFirstMove = false;
        cmd = isRel ? 'l' : 'L';
      }
    } else if (uc === 'H') {
      const x = parseFloat(tokens[i++]);
      out.push(formatCoord(isRel ? x : x + dxMm, decimals));
    } else if (uc === 'V') {
      const y = parseFloat(tokens[i++]);
      out.push(formatCoord(isRel ? y : y + dyMm, decimals));
    } else if (uc === 'C') {
      const x1 = parseFloat(tokens[i++]);
      const y1 = parseFloat(tokens[i++]);
      const x2 = parseFloat(tokens[i++]);
      const y2 = parseFloat(tokens[i++]);
      const x = parseFloat(tokens[i++]);
      const y = parseFloat(tokens[i++]);
      if (isRel) {
        out.push(
          formatCoord(x1, decimals),
          formatCoord(y1, decimals),
          formatCoord(x2, decimals),
          formatCoord(y2, decimals),
          formatCoord(x, decimals),
          formatCoord(y, decimals),
        );
      } else {
        out.push(
          formatCoord(x1 + dxMm, decimals),
          formatCoord(y1 + dyMm, decimals),
          formatCoord(x2 + dxMm, decimals),
          formatCoord(y2 + dyMm, decimals),
          formatCoord(x + dxMm, decimals),
          formatCoord(y + dyMm, decimals),
        );
      }
    } else if (uc === 'S' || uc === 'Q') {
      const x1 = parseFloat(tokens[i++]);
      const y1 = parseFloat(tokens[i++]);
      const x = parseFloat(tokens[i++]);
      const y = parseFloat(tokens[i++]);
      if (isRel) {
        out.push(
          formatCoord(x1, decimals),
          formatCoord(y1, decimals),
          formatCoord(x, decimals),
          formatCoord(y, decimals),
        );
      } else {
        out.push(
          formatCoord(x1 + dxMm, decimals),
          formatCoord(y1 + dyMm, decimals),
          formatCoord(x + dxMm, decimals),
          formatCoord(y + dyMm, decimals),
        );
      }
    } else if (uc === 'A') {
      const rx = parseFloat(tokens[i++]);
      const ry = parseFloat(tokens[i++]);
      const rot = parseFloat(tokens[i++]);
      const large = parseFloat(tokens[i++]);
      const sweep = parseFloat(tokens[i++]);
      const x = parseFloat(tokens[i++]);
      const y = parseFloat(tokens[i++]);
      out.push(
        formatCoord(rx, decimals),
        formatCoord(ry, decimals),
        formatCoord(rot, decimals),
        String(large),
        String(sweep),
        formatCoord(isRel ? x : x + dxMm, decimals),
        formatCoord(isRel ? y : y + dyMm, decimals),
      );
    } else {
      out.push(tokens[i++]);
    }
  }

  return out.join(' ');
}

interface ParsedSvgGeometry {
  outerCircles: CncCircle[];
  outerPaths: CncPath[];
  pocketCircles: CncCircle[];
  pocketPaths: CncPath[];
  centerlinePaths: CncPath[];
}

function readAttr(attrs: string, name: string): string | null {
  const re = new RegExp(`\\b${name}\\s*=\\s*"([^"]*)"`, 'i');
  const m = attrs.match(re);
  return m ? m[1] : null;
}

export function parseCncSvgGeometry(svgXml: string): ParsedSvgGeometry {
  const out: ParsedSvgGeometry = {
    outerCircles: [],
    outerPaths: [],
    pocketCircles: [],
    pocketPaths: [],
    centerlinePaths: [],
  };
  const groupRe = /<g\b([^>]*)>([\s\S]*?)<\/g>/gi;
  let gMatch: RegExpExecArray | null;
  while ((gMatch = groupRe.exec(svgXml)) !== null) {
    const gid = (readAttr(gMatch[1], 'id') || 'outer_perimeter') as CncLayerName;
    const gBody = gMatch[2];
    const parentFill = readAttr(gMatch[1], 'fill');

    const circleRe = /<circle\b([^>]*)\/?>/gi;
    let cMatch: RegExpExecArray | null;
    while ((cMatch = circleRe.exec(gBody)) !== null) {
      const attrs = cMatch[1];
      const cx = Number(readAttr(attrs, 'cx'));
      const cy = Number(readAttr(attrs, 'cy'));
      const r = Number(readAttr(attrs, 'r'));
      if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(r) || r <= 0) continue;
      const fill = readAttr(attrs, 'fill') ?? (parentFill && parentFill !== 'none' ? parentFill : undefined);
      const dashed = Boolean(readAttr(attrs, 'stroke-dasharray'));
      const c: CncCircle = { cx, cy, r, layer: gid, ...(fill ? { fill } : {}), ...(dashed ? { dashed: true } : {}) };
      if (gid === 'inner_pockets' || gid === 'holes') out.pocketCircles.push(c);
      else out.outerCircles.push(c);
    }

    const pathRe = /<path\b([^>]*)\/?>/gi;
    let pMatch: RegExpExecArray | null;
    while ((pMatch = pathRe.exec(gBody)) !== null) {
      const attrs = pMatch[1];
      const d = readAttr(attrs, 'd');
      if (!d) continue;
      const fill = readAttr(attrs, 'fill') ?? (parentFill && parentFill !== 'none' ? parentFill : undefined);
      const fillRule = (readAttr(attrs, 'fill-rule') as 'evenodd' | 'nonzero' | null) ?? undefined;
      const dashed = Boolean(readAttr(attrs, 'stroke-dasharray'));
      const p: CncPath = {
        d,
        layer: gid,
        ...(fill ? { fill } : {}),
        ...(fillRule ? { fillRule } : {}),
        ...(dashed ? { dashed: true } : {}),
      };
      if (gid === 'centerlines_score' || gid === 'centerlines' || gid === 'features') {
        out.centerlinePaths.push(p);
      } else if (gid === 'inner_pockets' || gid === 'holes') {
        out.pocketPaths.push(p);
      } else {
        out.outerPaths.push(p);
      }
    }
  }
  return out;
}

function samplePathBoundsMm(d: string): {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  cx: number;
  cy: number;
  areaApprox: number;
  isClosed: boolean;
  pts: Point[];
} {
  const tokens = d.match(/[a-zA-Z]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/g);
  const pts: Point[] = [];
  let isClosed = false;
  if (tokens) {
    let i = 0;
    let cmd = '';
    let cx = 0;
    let cy = 0;
    let sx = 0;
    let sy = 0;
    while (i < tokens.length) {
      const t = tokens[i];
      if (/^[a-zA-Z]$/.test(t)) {
        cmd = t;
        i++;
        if (cmd === 'Z' || cmd === 'z') {
          isClosed = true;
          cx = sx;
          cy = sy;
        }
        continue;
      }
      const uc = cmd.toUpperCase();
      const rel = cmd === cmd.toLowerCase();
      if (uc === 'M' || uc === 'L' || uc === 'T') {
        cx = parseFloat(tokens[i++]) + (rel ? cx : 0);
        cy = parseFloat(tokens[i++]) + (rel ? cy : 0);
        if (uc === 'M') {
          sx = cx;
          sy = cy;
          cmd = rel ? 'l' : 'L';
        }
        pts.push({ x: cx, y: cy });
      } else if (uc === 'H') {
        cx = parseFloat(tokens[i++]) + (rel ? cx : 0);
        pts.push({ x: cx, y: cy });
      } else if (uc === 'V') {
        cy = parseFloat(tokens[i++]) + (rel ? cy : 0);
        pts.push({ x: cx, y: cy });
      } else if (uc === 'C') {
        i += 4;
        cx = parseFloat(tokens[i++]) + (rel ? cx : 0);
        cy = parseFloat(tokens[i++]) + (rel ? cy : 0);
        pts.push({ x: cx, y: cy });
      } else if (uc === 'S' || uc === 'Q') {
        i += 2;
        cx = parseFloat(tokens[i++]) + (rel ? cx : 0);
        cy = parseFloat(tokens[i++]) + (rel ? cy : 0);
        pts.push({ x: cx, y: cy });
      } else if (uc === 'A') {
        i += 5;
        cx = parseFloat(tokens[i++]) + (rel ? cx : 0);
        cy = parseFloat(tokens[i++]) + (rel ? cy : 0);
        pts.push({ x: cx, y: cy });
      } else {
        i++;
      }
    }
  }
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  if (!Number.isFinite(minX)) {
    minX = 0;
    minY = 0;
    maxX = 0;
    maxY = 0;
  }
  let area = 0;
  for (let k = 0; k < pts.length; k++) {
    const a = pts[k];
    const b = pts[(k + 1) % Math.max(1, pts.length)];
    area += a.x * b.y - b.x * a.y;
  }
  return {
    minX,
    minY,
    maxX,
    maxY,
    cx: (minX + maxX) * 0.5,
    cy: (minY + maxY) * 0.5,
    areaApprox: Math.abs(area) * 0.5,
    isClosed,
    pts,
  };
}

/**
 * Generates overlapping tile grid covering active design bounds inside native image dimensions.
 */
export function buildOverlappingTiles(
  width: number,
  height: number,
  bboxPx: { x: number; y: number; w: number; h: number },
  tileSizePx = 1500,
  overlapPx = 200,
): TileRectPx[] {
  const pad = 32;
  const rx0 = Math.max(0, bboxPx.x - pad);
  const ry0 = Math.max(0, bboxPx.y - pad);
  const rx1 = Math.min(width, bboxPx.x + bboxPx.w + pad);
  const ry1 = Math.min(height, bboxPx.y + bboxPx.h + pad);

  const safeTile = Math.max(384, tileSizePx);
  const safeOverlap = Math.max(64, Math.min(Math.floor(safeTile * 0.35), overlapPx));
  const step = Math.max(128, safeTile - safeOverlap);

  const xs: number[] = [];
  for (let x = rx0; x < rx1; x += step) {
    const clampedX = Math.max(0, Math.min(x, Math.max(0, width - safeTile)));
    if (xs.length === 0 || xs[xs.length - 1] !== clampedX) xs.push(clampedX);
    if (clampedX + safeTile >= rx1) break;
  }
  const ys: number[] = [];
  for (let y = ry0; y < ry1; y += step) {
    const clampedY = Math.max(0, Math.min(y, Math.max(0, height - safeTile)));
    if (ys.length === 0 || ys[ys.length - 1] !== clampedY) ys.push(clampedY);
    if (clampedY + safeTile >= ry1) break;
  }

  const tiles: TileRectPx[] = [];
  let idx = 0;
  for (const y0 of ys) {
    const h = Math.min(safeTile, height - y0);
    for (const x0 of xs) {
      const w = Math.min(safeTile, width - x0);
      tiles.push({
        index: idx++,
        x0,
        y0,
        w,
        h,
        leftClipped: x0 > 0,
        topClipped: y0 > 0,
        rightClipped: x0 + w < width,
        bottomClipped: y0 + h < height,
      });
    }
  }
  return tiles;
}

function tileHasForegroundActivity(source: RasterBuffer, tile: TileRectPx): boolean {
  const { width, data } = source;
  const xEnd = tile.x0 + tile.w;
  const yEnd = tile.y0 + tile.h;
  let minLum = 255;
  let maxLum = 0;
  for (let y = tile.y0; y < yEnd; y += 6) {
    const row = y * width;
    for (let x = tile.x0; x < xEnd; x += 6) {
      const p = (row + x) * 4;
      const a = data[p + 3] / 255;
      const r = data[p] * a + 255 * (1 - a);
      const g = data[p + 1] * a + 255 * (1 - a);
      const b = data[p + 2] * a + 255 * (1 - a);
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      if (lum < minLum) minLum = lum;
      if (lum > maxLum) maxLum = lum;
      if (maxLum - minLum > 35) return true;
    }
  }
  return maxLum - minLum > 25;
}

function touchesClippedTileBorderMm(
  bounds: { minX: number; minY: number; maxX: number; maxY: number },
  tile: TileRectPx,
  scaleMm: number,
  tolMm: number,
): boolean {
  const tMinX = tile.x0 * scaleMm;
  const tMinY = tile.y0 * scaleMm;
  const tMaxX = (tile.x0 + tile.w) * scaleMm;
  const tMaxY = (tile.y0 + tile.h) * scaleMm;
  if (tile.leftClipped && bounds.minX <= tMinX + tolMm) return true;
  if (tile.topClipped && bounds.minY <= tMinY + tolMm) return true;
  if (tile.rightClipped && bounds.maxX >= tMaxX - tolMm) return true;
  if (tile.bottomClipped && bounds.maxY >= tMaxY - tolMm) return true;
  return false;
}

/**
 * Processes oversized native rasters (> maxDirectPx) via overlapping native-resolution tiles
 * guided by a fast global analysis proxy, keeping global mm coordinates, eliminating tile-cut
 * artifacts, deduplicating overlap geometry, and retaining spanning global perimeters seamlessly.
 */
export function vectorizeTiledNative(params: {
  source: RasterBuffer;
  targetWidthMm: number;
  mode: EngineMode;
  options: VectorizeOptions;
  vectorizeTileFn: TileVectorizeRunner;
}): CncVectorResult {
  const t0 = performance.now();
  const { source, targetWidthMm, mode, options, vectorizeTileFn } = params;
  const W = source.width;
  const H = source.height;
  const globalScaleMm = targetWidthMm / W;
  const heightMm = H * globalScaleMm;

  const preDiagnostic = computeSourceQualityDiagnostic(source, {
    metadataOverride: options.sourceMetadata,
  });

  const tileSizePx = Math.max(384, options.tileSizePx ?? 1500);
  const tileOverlapPx = Math.max(80, options.tileOverlapPx ?? 200);
  const kerfMm = Math.max(0.05, options.kerfMm ?? 0.2);
  const minBridgeMm = Math.max(0.1, options.minBridgeMm ?? 1.0);
  const minHoleMm = Math.max(0.1, options.minHoleMm ?? 0.8);

  // 1. Bounded low-res proxy strictly for global mode routing, coarse bounds & spanning perimeter continuity
  const proxy = buildGlobalAnalysisProxy(source, 1024);
  const proxyResult = vectorizeTileFn(proxy.raster, targetWidthMm, mode, undefined, {
    ...options,
    preserveNativeResolution: false,
    skipResampling: true,
    maxDirectPx: 99999,
    enableTiling: false,
    _insideTileRun: true,
    _skipDualView: true,
  });
  const resolvedMode: ResolvedMode = proxyResult.resolvedMode;
  const decimals = resolvedMode === 'contour_logo' ? 2 : 3;

  // 2. Partition active design region into overlapping native-resolution tiles
  const allTiles = buildOverlappingTiles(
    W,
    H,
    preDiagnostic.effectiveDesignResolution.bboxPx,
    tileSizePx,
    tileOverlapPx,
  );
  const activeTiles = allTiles.filter((t) => tileHasForegroundActivity(source, t));
  const tilesToRun = activeTiles.length > 0 ? activeTiles : allTiles;

  const borderTolMm = Math.max(0.2, 2.5 * globalScaleMm);
  const tileSafeCenterDist = (tile: TileRectPx, xMm: number, yMm: number) => {
    const cxMm = (tile.x0 + tile.w * 0.5) * globalScaleMm;
    const cyMm = (tile.y0 + tile.h * 0.5) * globalScaleMm;
    return Math.hypot(xMm - cxMm, yMm - cyMm);
  };

  interface RankedCircle {
    circle: CncCircle;
    distToTileCenter: number;
  }
  interface RankedPath {
    path: CncPath;
    bounds: ReturnType<typeof samplePathBoundsMm>;
    distToTileCenter: number;
    fromProxySpan: boolean;
  }

  const candidateCircles: RankedCircle[] = [];
  const candidateClosedPaths: RankedPath[] = [];
  const candidateCenterlines: RankedPath[] = [];

  let tileNoiseSum = 0;
  let lastPreprocessed: CncPreprocessResult = proxyResult.preprocessed;

  for (const tile of tilesToRun) {
    const tileBuf = cropRasterBuffer(source, tile.x0, tile.y0, tile.w, tile.h);
    const tileWidthMm = tile.w * globalScaleMm;
    const dxMm = tile.x0 * globalScaleMm;
    const dyMm = tile.y0 * globalScaleMm;

    const tileRes = vectorizeTileFn(tileBuf, tileWidthMm, resolvedMode, undefined, {
      ...options,
      preserveNativeResolution: true,
      skipResampling: true,
      enableTiling: false,
      _insideTileRun: true,
      _skipDualView: true,
    });
    lastPreprocessed = tileRes.preprocessed;
    tileNoiseSum += tileRes.filteredNoiseCount;

    const parsed = parseCncSvgGeometry(tileRes.svg);

    for (const c of [...parsed.outerCircles, ...parsed.pocketCircles]) {
      const gx = c.cx + dxMm;
      const gy = c.cy + dyMm;
      const bounds = { minX: gx - c.r, minY: gy - c.r, maxX: gx + c.r, maxY: gy + c.r };
      if (touchesClippedTileBorderMm(bounds, tile, globalScaleMm, borderTolMm)) {
        continue;
      }
      candidateCircles.push({
        circle: { ...c, cx: gx, cy: gy },
        distToTileCenter: tileSafeCenterDist(tile, gx, gy),
      });
    }

    for (const p of [...parsed.outerPaths, ...parsed.pocketPaths]) {
      const globalD = offsetSvgPathD(p.d, dxMm, dyMm, decimals);
      const bounds = samplePathBoundsMm(globalD);
      if (touchesClippedTileBorderMm(bounds, tile, globalScaleMm, borderTolMm)) {
        continue;
      }
      candidateClosedPaths.push({
        path: { ...p, d: globalD },
        bounds,
        distToTileCenter: tileSafeCenterDist(tile, bounds.cx, bounds.cy),
        fromProxySpan: false,
      });
    }

    for (const cl of parsed.centerlinePaths) {
      const globalD = offsetSvgPathD(cl.d, dxMm, dyMm, decimals);
      const bounds = samplePathBoundsMm(globalD);
      // Skip zero-length or tiny internal cut stubs touching clipped edge
      if (
        touchesClippedTileBorderMm(bounds, tile, globalScaleMm, borderTolMm) &&
        Math.max(bounds.maxX - bounds.minX, bounds.maxY - bounds.minY) < tileOverlapPx * globalScaleMm * 0.45
      ) {
        continue;
      }
      candidateCenterlines.push({
        path: { ...cl, d: globalD },
        bounds,
        distToTileCenter: tileSafeCenterDist(tile, bounds.cx, bounds.cy),
        fromProxySpan: false,
      });
    }
  }

  // 3. Recover any spanning outer/large contours that exceeded single-tile dimensions from global proxy
  const proxyGeom = parseCncSvgGeometry(proxyResult.svg);
  const spanThresholdMm = (tileSizePx - tileOverlapPx * 1.1) * globalScaleMm;

  for (const c of [...proxyGeom.outerCircles, ...proxyGeom.pocketCircles]) {
    if (c.r * 2 >= spanThresholdMm * 0.85) {
      candidateCircles.push({ circle: c, distToTileCenter: Infinity });
    }
  }
  for (const p of [...proxyGeom.outerPaths, ...proxyGeom.pocketPaths]) {
    const b = samplePathBoundsMm(p.d);
    const span = Math.max(b.maxX - b.minX, b.maxY - b.minY);
    if (span >= spanThresholdMm * 0.72 || b.areaApprox >= (targetWidthMm * heightMm) * 0.25) {
      candidateClosedPaths.push({
        path: p,
        bounds: b,
        distToTileCenter: Infinity,
        fromProxySpan: true,
      });
    }
  }

  // 4. Overlap Deduplication (prioritize features closest to native tile center, then proxy spans)
  candidateCircles.sort((a, b) => a.distToTileCenter - b.distToTileCenter);
  candidateClosedPaths.sort((a, b) => a.distToTileCenter - b.distToTileCenter);
  candidateCenterlines.sort((a, b) => a.distToTileCenter - b.distToTileCenter);

  const dedupeTolMm = Math.max(0.25, 3.0 * globalScaleMm);
  let deduplicatedContours = 0;

  const finalCircles: CncCircle[] = [];
  for (const item of candidateCircles) {
    const dup = finalCircles.some(
      (existing) =>
        Math.hypot(existing.cx - item.circle.cx, existing.cy - item.circle.cy) <= dedupeTolMm &&
        Math.abs(existing.r - item.circle.r) <= dedupeTolMm,
    );
    if (dup) {
      deduplicatedContours++;
      continue;
    }
    finalCircles.push(item.circle);
  }

  const finalClosed: Array<{ path: CncPath; bounds: ReturnType<typeof samplePathBoundsMm> }> = [];
  for (const item of candidateClosedPaths) {
    const bw = item.bounds.maxX - item.bounds.minX;
    const bh = item.bounds.maxY - item.bounds.minY;
    const dup = finalClosed.some((existing) => {
      const ew = existing.bounds.maxX - existing.bounds.minX;
      const eh = existing.bounds.maxY - existing.bounds.minY;
      return (
        Math.hypot(existing.bounds.cx - item.bounds.cx, existing.bounds.cy - item.bounds.cy) <=
          Math.max(dedupeTolMm, Math.min(bw, bh) * 0.08) &&
        Math.abs(ew - bw) <= Math.max(dedupeTolMm, bw * 0.08) &&
        Math.abs(eh - bh) <= Math.max(dedupeTolMm, bh * 0.08)
      );
    });
    if (dup) {
      deduplicatedContours++;
      continue;
    }
    finalClosed.push({ path: item.path, bounds: item.bounds });
  }

  const finalCenterlines: CncPath[] = [];
  const seenCl = new Set<string>();
  for (const item of candidateCenterlines) {
    const key = `${Math.round(item.bounds.cx * 4)}:${Math.round(item.bounds.cy * 4)}:${Math.round((item.bounds.maxX - item.bounds.minX) * 4)}:${Math.round((item.bounds.maxY - item.bounds.minY) * 4)}`;
    if (seenCl.has(key)) {
      deduplicatedContours++;
      continue;
    }
    seenCl.add(key);
    finalCenterlines.push(item.path);
  }

  // 5. Recompute Global Containment Hierarchy across merged circles & closed paths
  // (prevents interior pockets cropped into sub-tiles from retaining local outer_perimeter labels)
  type ClosedEntity =
    | {
        kind: 'circle';
        circle: CncCircle;
        minX: number;
        minY: number;
        maxX: number;
        maxY: number;
        cx: number;
        cy: number;
        areaMm2: number;
        pts: Point[];
      }
    | {
        kind: 'path';
        path: CncPath;
        minX: number;
        minY: number;
        maxX: number;
        maxY: number;
        cx: number;
        cy: number;
        areaMm2: number;
        pts: Point[];
      };

  const closedEntities: ClosedEntity[] = [
    ...finalCircles.map((c): ClosedEntity => ({
      kind: 'circle',
      circle: c,
      minX: c.cx - c.r,
      minY: c.cy - c.r,
      maxX: c.cx + c.r,
      maxY: c.cy + c.r,
      cx: c.cx,
      cy: c.cy,
      areaMm2: Math.PI * c.r * c.r,
      pts: [
        { x: c.cx, y: c.cy },
        { x: c.cx + c.r * 0.5, y: c.cy },
      ],
    })),
    ...finalClosed.map(({ path, bounds }): ClosedEntity => ({
      kind: 'path',
      path,
      minX: bounds.minX,
      minY: bounds.minY,
      maxX: bounds.maxX,
      maxY: bounds.maxY,
      cx: bounds.cx,
      cy: bounds.cy,
      areaMm2: Math.max(bounds.areaApprox, (bounds.maxX - bounds.minX) * (bounds.maxY - bounds.minY) * 0.25),
      pts: bounds.pts,
    })),
  ];

  closedEntities.sort((a, b) => b.areaMm2 - a.areaMm2);
  const bboxEps = Math.max(0.15, 1.5 * globalScaleMm);

  const entityEnclosedBy = (inner: ClosedEntity, outer: ClosedEntity): boolean => {
    if (
      inner.minX < outer.minX - bboxEps ||
      inner.maxX > outer.maxX + bboxEps ||
      inner.minY < outer.minY - bboxEps ||
      inner.maxY > outer.maxY + bboxEps
    ) {
      return false;
    }
    const outerSpan = (outer.maxX - outer.minX) * (outer.maxY - outer.minY);
    const innerSpan = (inner.maxX - inner.minX) * (inner.maxY - inner.minY);
    if (outerSpan <= innerSpan * 1.01) return false;

    const probes: Point[] = [];
    if (inner.pts.length > 0) {
      probes.push(inner.pts[0]);
      if (inner.pts.length >= 3) probes.push(inner.pts[Math.floor(inner.pts.length * 0.5)]);
    }
    probes.push({ x: inner.cx, y: inner.cy });

    if (outer.kind === 'circle') {
      return probes.some(
        (p) => Math.hypot(p.x - outer.circle.cx, p.y - outer.circle.cy) < outer.circle.r,
      );
    }
    if (outer.pts.length < 3) return false;
    const pointInPoly = (pt: Point, poly: Point[]): boolean => {
      let inside = false;
      for (let pi = 0, pj = poly.length - 1; pi < poly.length; pj = pi++) {
        const xi = poly[pi].x;
        const yi = poly[pi].y;
        const xj = poly[pj].x;
        const yj = poly[pj].y;
        const intersect = yi > pt.y !== yj > pt.y && pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-12) + xi;
        if (intersect) inside = !inside;
      }
      return inside;
    };
    return probes.some((p) => pointInPoly(p, outer.pts));
  };

  let outerCircles: CncCircle[] = [];
  let pocketCircles: CncCircle[] = [];
  let outerPaths: CncPath[] = [];
  let pocketPaths: CncPath[] = [];

  for (let i = 0; i < closedEntities.length; i++) {
    const ent = closedEntities[i];
    let depth = 0;
    for (let j = 0; j < i; j++) {
      if (entityEnclosedBy(ent, closedEntities[j])) {
        depth++;
      }
    }
    const layer: CncLayerName = depth % 2 === 0 ? 'outer_perimeter' : 'inner_pockets';
    if (ent.kind === 'circle') {
      const c = { ...ent.circle, layer };
      if (layer === 'outer_perimeter') outerCircles.push(c);
      else pocketCircles.push(c);
    } else {
      const p = { ...ent.path, layer };
      if (layer === 'outer_perimeter') outerPaths.push(p);
      else pocketPaths.push(p);
    }
  }

  const contourFilter = options.contourFilter ?? 'all';
  if (contourFilter === 'outer_only') {
    pocketCircles = [];
    pocketPaths = [];
  } else if (contourFilter === 'inner_only') {
    outerCircles = [];
    outerPaths = [];
  }

  const widthMmRounded = Number(formatCoord(targetWidthMm, decimals));
  const heightMmRounded = Number(formatCoord(heightMm, decimals));

  const svg = serializeCncSvg({
    widthMm: widthMmRounded,
    heightMm: heightMmRounded,
    outerCircles,
    outerPaths,
    pocketCircles,
    pocketPaths,
    centerlinePaths: finalCenterlines,
    decimals,
  });

  const allPaths = [...outerPaths, ...pocketPaths, ...finalCenterlines];
  const lineCount = allPaths.reduce((s, p) => s + (p.d.match(/[LHV]/g)?.length ?? 0), 0);
  const arcCount = allPaths.reduce((s, p) => s + (p.d.match(/A/g)?.length ?? 0), 0);
  const bezierCount = allPaths.reduce((s, p) => s + (p.d.match(/C/g)?.length ?? 0), 0);

  const validation = validateCamManufacturability({
    outerCircles,
    outerPaths,
    pocketCircles,
    pocketPaths,
    kerfMm,
    minBridgeMm,
    minHoleMm,
    isFilledGraphicMode: resolvedMode === 'contour_logo',
  });

  const versions: PreprocessingVersionRecord[] = [
    ...preDiagnostic.versions,
    {
      id: 'global_proxy',
      label: 'Bounded Global Analysis Proxy',
      width: proxy.raster.width,
      height: proxy.raster.height,
      scaleFactor: Number(proxy.scaleFactor.toFixed(4)),
      sharpenApplied: false,
      sharpenAmount: 0,
      smoothingRadiusPx: 0,
      purpose: 'Global mode classification, design bounding box & spanning outer frame continuity',
    },
    {
      id: 'tiled_native',
      label: `Overlapping Native Tiles (${tilesToRun.length} active of ${allTiles.length})`,
      width: W,
      height: H,
      scaleFactor: 1,
      sharpenApplied: Boolean(lastPreprocessed.sharpeningApplied),
      sharpenAmount: lastPreprocessed.sharpeningAmount ?? 0,
      smoothingRadiusPx: lastPreprocessed.smoothingRadiusPx,
      purpose: `1:1 native detail extraction with ${tileOverlapPx}px overlap merging`,
    },
  ];

  const sourceDiagnostic: SourceQualityDiagnostic = {
    ...preDiagnostic,
    resamplingUsed: false,
    resamplingReason: `none (native 1:1 overlapping tiles: ${tilesToRun.length} active @ ${tileSizePx}px / ${tileOverlapPx}px overlap)`,
    resamplingFactor: 1,
    enhancementApplied: {
      sharpening: Boolean(lastPreprocessed.sharpeningApplied),
      sharpeningAmount: lastPreprocessed.sharpeningAmount ?? 0,
      smoothing: lastPreprocessed.smoothingRadiusPx > 0.05,
      smoothingRadiusPx: lastPreprocessed.smoothingRadiusPx,
      shadingNormalized: lastPreprocessed.shadingNormalized,
      polarityInverted: Boolean(lastPreprocessed.polarityInverted),
    },
    tilingUsed: true,
    tileCount: tilesToRun.length,
    tileOverlapPx,
    versions,
  };

  const tilingSummary: TilingSummary = {
    used: true,
    tileCount: allTiles.length,
    activeTileCount: tilesToRun.length,
    overlapPx: tileOverlapPx,
    deduplicatedContours,
  };

  let centerlineSvg: string | null = null;
  let contourSvg: string | null = null;
  let dualView: DualViewPayload | null = null;

  if (!options._skipDualView && !options.skipContourView && proxyResult.isLineArt && resolvedMode !== 'contour_logo') {
    if (resolvedMode === 'cad_centerline') {
      centerlineSvg = svg;
      contourSvg = vectorizeTiledNative({
        source,
        targetWidthMm,
        mode: 'polygonal_fretwork',
        options: { ...options, _skipDualView: true },
        vectorizeTileFn,
      }).svg;
    } else {
      contourSvg = svg;
      centerlineSvg = vectorizeTiledNative({
        source,
        targetWidthMm,
        mode: 'cad_centerline',
        options: { ...options, _skipDualView: true },
        vectorizeTileFn,
      }).svg;
    }
    dualView = {
      available: true,
      defaultView: resolvedMode === 'cad_centerline' ? 'centerline' : 'contour',
      centerlineSvg,
      contourSvg,
    };
  }

  const elapsedMs = performance.now() - t0;

  return {
    svg,
    widthMm: widthMmRounded,
    heightMm: heightMmRounded,
    pixelWidth: W,
    pixelHeight: H,
    originalWidth: W,
    originalHeight: H,
    upscaleFactor: 1,
    requestedMode: mode,
    resolvedMode,
    outerCount: outerCircles.length + outerPaths.length,
    holeCount: pocketCircles.length + pocketPaths.length,
    featureCount: finalCenterlines.length,
    centerlineCount: finalCenterlines.length,
    lineCount,
    circleCount: outerCircles.length + pocketCircles.length,
    arcCount,
    bezierCount,
    dedupedSegments: deduplicatedContours,
    filteredNoiseCount: tileNoiseSum,
    paletteColors: proxyResult.paletteColors,
    otsuThreshold: lastPreprocessed.otsuThreshold,
    smoothingRadiusPx: lastPreprocessed.smoothingRadiusPx,
    minAreaPx2: options.minAreaPx2 ?? proxyResult.minAreaPx2,
    symmetryMode: options.symmetryMode ?? 'none',
    tileRepeatApplied: false,
    autoGridDetected: null,
    validation,
    svgBytes: new TextEncoder().encode(svg).length,
    elapsedMs,
    preprocessed: {
      ...lastPreprocessed,
      width: W,
      height: H,
      originalWidth: W,
      originalHeight: H,
      upscaleFactor: 1,
      sourceDiagnostic,
    },
    isLineArt: proxyResult.isLineArt,
    hollowTextDetected: proxyResult.hollowTextDetected,
    perimeterAreaRatio: proxyResult.perimeterAreaRatio,
    estimatedStrokeWidthMm: proxyResult.estimatedStrokeWidthMm,
    centerlineSvg,
    contourSvg,
    dualView,
    sourceDiagnostic,
    tilingSummary,
  };
}
