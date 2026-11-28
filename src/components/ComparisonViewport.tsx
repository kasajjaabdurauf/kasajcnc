import React, { useMemo, useRef, useState } from 'react';
import { AlertTriangle, Check, Copy, RotateCcw, Ruler } from 'lucide-react';
import { CncLayerName, CncVectorResult, CncWarning, Point } from '../engine/types';

type ViewportTab = 'side-by-side' | 'overlay' | 'xml';
type ZoomLevel = 'fit' | '100' | '200';
type OverlaySourceMode = 'processed' | 'reference';

interface ComparisonViewportProps {
  originalDataUrl: string;
  redDiffDataUrl: string;
  referencePhotoUrl: string | null;
  referencePhotoName: string | null;
  targetWidthMm: number;
  hoveredWarningId: string | null;
  selectedWarningId: string | null;
  result: CncVectorResult | null;
  error: string | null;
  isProcessing: boolean;
  onApplyCalibrationWidthMm: (newWidthMm: number) => void;
  onHoverWarning: (id: string | null) => void;
}

interface ParsedSvgCircle {
  cx: number;
  cy: number;
  r: number;
  layer: CncLayerName;
  stroke: string;
  dashArray?: string;
}

interface ParsedSvgPath {
  d: string;
  layer: CncLayerName;
  fill: string;
  fillRule?: 'evenodd' | 'nonzero';
  stroke: string;
  dashArray?: string;
}

interface ParsedCncSvg {
  viewBox: string;
  vbWidth: number;
  vbHeight: number;
  widthAttr: string;
  heightAttr: string;
  circles: ParsedSvgCircle[];
  paths: ParsedSvgPath[];
}

function parseCncSvgSafely(svgXml: string): ParsedCncSvg | null {
  if (!svgXml) return null;
  try {
    const parser = new DOMParser();
    const doc = parser.parseFromString(svgXml, 'image/svg+xml');
    const svgEl = doc.querySelector('svg');
    if (!svgEl) return null;

    const viewBox = svgEl.getAttribute('viewBox') || '0 0 100 100';
    const parts = viewBox.trim().split(/\s+/).map(Number);
    const vbWidth = parts[2] || 100;
    const vbHeight = parts[3] || 100;
    const widthAttr = svgEl.getAttribute('width') || `${vbWidth}mm`;
    const heightAttr = svgEl.getAttribute('height') || `${vbHeight}mm`;

    const circles: ParsedSvgCircle[] = [];
    const paths: ParsedSvgPath[] = [];

    const layerIds: CncLayerName[] = [
      'outer_perimeter',
      'inner_pockets',
      'centerlines_score',
      'outer_profile',
      'holes',
      'centerlines',
      'features',
    ];
    for (const layerId of layerIds) {
      const group = svgEl.querySelector(`g#${layerId}`);
      if (!group) continue;
      const groupFill = group.getAttribute('fill') || 'none';
      const groupFillRule = group.getAttribute('fill-rule');
      const groupStroke = group.getAttribute('stroke') || '#000000';
      group.querySelectorAll('circle').forEach((c) => {
        const cx = Number(c.getAttribute('cx'));
        const cy = Number(c.getAttribute('cy'));
        const r = Number(c.getAttribute('r'));
        if (Number.isFinite(cx) && Number.isFinite(cy) && Number.isFinite(r)) {
          circles.push({
            cx,
            cy,
            r,
            layer: layerId,
            stroke: c.getAttribute('stroke') ?? groupStroke,
            dashArray: c.getAttribute('stroke-dasharray') ?? undefined,
          });
        }
      });
      group.querySelectorAll('path').forEach((p) => {
        const d = p.getAttribute('d');
        if (d) {
          const rawRule = p.getAttribute('fill-rule') ?? groupFillRule;
          const fillRule =
            rawRule === 'evenodd' || rawRule === 'nonzero' ? rawRule : undefined;
          paths.push({
            d,
            layer: layerId,
            fill: p.getAttribute('fill') ?? groupFill,
            fillRule,
            stroke: p.getAttribute('stroke') ?? groupStroke,
            dashArray: p.getAttribute('stroke-dasharray') ?? undefined,
          });
        }
      });
    }

    return { viewBox, vbWidth, vbHeight, widthAttr, heightAttr, circles, paths };
  } catch {
    return null;
  }
}

export function ComparisonViewport({
  originalDataUrl,
  redDiffDataUrl,
  referencePhotoUrl,
  referencePhotoName,
  targetWidthMm,
  hoveredWarningId,
  selectedWarningId,
  result,
  error,
  isProcessing,
  onApplyCalibrationWidthMm,
  onHoverWarning,
}: ComparisonViewportProps) {
  const [viewTab, setViewTab] = useState<ViewportTab>('side-by-side');
  const [zoom, setZoom] = useState<ZoomLevel>('fit');
  const [copiedXml, setCopiedXml] = useState(false);
  const [showHazards, setShowHazards] = useState(true);

  // Overlay Diff & Calibration controls
  const [overlaySource, setOverlaySource] = useState<OverlaySourceMode>('processed');
  const [overlayOpacity, setOverlayOpacity] = useState<number>(85);
  const [nudgeXMm, setNudgeXMm] = useState<number>(0);
  const [nudgeYMm, setNudgeYMm] = useState<number>(0);
  const [refScalePct, setRefScalePct] = useState<number>(100);
  const [calibrateActive, setCalibrateActive] = useState<boolean>(false);
  const [calPtsMm, setCalPtsMm] = useState<Point[]>([]);
  const [knownDistMm, setKnownDistMm] = useState<string>('50');
  const overlayStageRef = useRef<HTMLDivElement>(null);

  const parsedSvg = useMemo(
    () => (result ? parseCncSvgSafely(result.svg) : null),
    [result],
  );

  const activeSourceMode: OverlaySourceMode =
    overlaySource === 'reference' && referencePhotoUrl ? 'reference' : 'processed';

  const handleCopyXml = async () => {
    if (!result?.svg) return;
    await navigator.clipboard.writeText(result.svg);
    setCopiedXml(true);
    setTimeout(() => setCopiedXml(false), 1800);
  };

  const getSizeProps = () => {
    if (zoom === 'fit') {
      return {
        className: 'max-w-full max-h-[68vh] w-auto h-auto',
        style: undefined as React.CSSProperties | undefined,
      };
    }
    if (zoom === '100') {
      return {
        className: 'w-auto h-auto max-w-none',
        style: result ? { width: `${result.originalWidth}px` } : undefined,
      };
    }
    return {
      className: 'w-auto h-auto max-w-none',
      style: result ? { width: `${Math.min(3200, result.originalWidth * 2)}px` } : undefined,
    };
  };

  const renderHazardOverlays = (warnings: CncWarning[], vbWidth: number) => {
    if (!showHazards || warnings.length === 0) return null;
    const baseScale = Math.max(0.6, vbWidth / 100);
    return (
      <g data-testid="hazard-overlay-group">
        {warnings.map((w) => {
          const isHighlighted = hoveredWarningId === w.id || selectedWarningId === w.id;
          const color = w.severity === 'error' ? '#ef4444' : '#f59e0b';
          const ringR =
            w.kind === 'thin_bridge'
              ? Math.max(1.8 * baseScale, w.actualMm * 0.9)
              : Math.max(1.8 * baseScale, (w.radiusMm ?? 0.6) + 1.2 * baseScale);
          return (
            <g
              key={w.id}
              onMouseEnter={() => onHoverWarning(w.id)}
              onMouseLeave={() => onHoverWarning(null)}
              className="pointer-events-auto cursor-pointer"
            >
              {w.p1Mm && w.p2Mm && (
                <line
                  x1={w.p1Mm.x}
                  y1={w.p1Mm.y}
                  x2={w.p2Mm.x}
                  y2={w.p2Mm.y}
                  stroke={color}
                  strokeWidth={isHighlighted ? 3.2 : 2.0}
                  vectorEffect="non-scaling-stroke"
                />
              )}
              <circle
                cx={w.xMm}
                cy={w.yMm}
                r={isHighlighted ? ringR * 1.45 : ringR}
                fill={isHighlighted ? 'rgba(239, 68, 68, 0.18)' : 'rgba(245, 158, 11, 0.12)'}
                stroke={color}
                strokeWidth={isHighlighted ? 2.6 : 1.5}
                strokeDasharray={isHighlighted ? undefined : '3 2'}
                vectorEffect="non-scaling-stroke"
              />
              {isHighlighted && (
                <text
                  x={w.xMm + ringR * 1.5}
                  y={Math.max(4 * baseScale, w.yMm - ringR * 1.1)}
                  fill="#b91c1c"
                  fontSize={3.4 * baseScale}
                  fontWeight="700"
                  fontFamily="ui-monospace, monospace"
                >
                  {`${w.actualMm.toFixed(2)}mm`}
                </text>
              )}
            </g>
          );
        })}
      </g>
    );
  };

  const renderVectorSvg = () => {
    if (!parsedSvg) {
      return <div className="text-xs text-slate-500">No SVG output yet.</div>;
    }

    const { className, style } = getSizeProps();
    const aspectRatio = `${parsedSvg.vbWidth} / ${parsedSvg.vbHeight}`;
    const warnings = result?.validation.warnings ?? [];

    return (
      <svg
        xmlns="http://www.w3.org/2000/svg"
        viewBox={parsedSvg.viewBox}
        width={result?.pixelWidth ?? 640}
        height={result?.pixelHeight ?? 420}
        style={{ aspectRatio, ...style }}
        role="img"
        aria-label="Vectorized CNC SVG preview"
        data-testid="vector-svg-preview"
        className={`bg-white shadow-xs border border-slate-200 ${className}`}
      >
        {parsedSvg.circles.map((c, idx) => (
          <circle
            key={`c-${idx}`}
            cx={c.cx}
            cy={c.cy}
            r={c.r}
            fill="none"
            stroke={c.stroke === '#000000' ? '#0f172a' : c.stroke}
            strokeDasharray={c.dashArray}
            strokeWidth={1.6}
            vectorEffect="non-scaling-stroke"
          />
        ))}
        {parsedSvg.paths.map((p, idx) =>
          p.fill && p.fill !== 'none' ? (
            <path
              key={`p-${idx}`}
              d={p.d}
              fill={p.fill === '#000000' ? '#0f172a' : p.fill}
              fillRule={p.fillRule ?? 'evenodd'}
              stroke="none"
            />
          ) : (
            <path
              key={`p-${idx}`}
              d={p.d}
              fill="none"
              stroke={p.stroke === '#000000' ? '#0f172a' : p.stroke}
              strokeDasharray={p.dashArray}
              strokeWidth={1.6}
              strokeLinecap="round"
              strokeLinejoin="round"
              vectorEffect="non-scaling-stroke"
            />
          ),
        )}
        {renderHazardOverlays(warnings, parsedSvg.vbWidth)}
      </svg>
    );
  };

  const renderRasterImg = (src: string, alt: string, testId: string) => {
    if (!src) {
      return <div className="text-xs text-slate-500">No image loaded.</div>;
    }
    const { className, style } = getSizeProps();
    return (
      <img
        src={src}
        alt={alt}
        data-testid={testId}
        style={style}
        referrerPolicy="no-referrer"
        className={`bg-white shadow-xs border border-slate-200 ${className}`}
      />
    );
  };

  const handleOverlayStageClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!calibrateActive || !parsedSvg || !overlayStageRef.current) return;
    const rect = overlayStageRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const xMm = ((e.clientX - rect.left) / rect.width) * parsedSvg.vbWidth;
    const yMm = ((e.clientY - rect.top) / rect.height) * parsedSvg.vbHeight;
    setCalPtsMm((prev) => {
      if (prev.length >= 2) return [{ x: xMm, y: yMm }];
      return [...prev, { x: xMm, y: yMm }];
    });
  };

  const measuredCalMm =
    calPtsMm.length === 2
      ? Math.hypot(calPtsMm[1].x - calPtsMm[0].x, calPtsMm[1].y - calPtsMm[0].y)
      : null;

  const handleApplyCal = () => {
    if (!measuredCalMm || measuredCalMm <= 1e-4) return;
    const known = Number(knownDistMm);
    if (!Number.isFinite(known) || known <= 0) return;
    const nextWidth = Number((targetWidthMm * (known / measuredCalMm)).toFixed(2));
    onApplyCalibrationWidthMm(Math.max(1, Math.min(5000, nextWidth)));
    setCalibrateActive(false);
    setCalPtsMm([]);
  };

  const warningCount = result?.validation.warnings.length ?? 0;
  const modeLabel = result
    ? result.resolvedMode === 'contour_logo'
      ? 'Graphic Fill'
      : result.resolvedMode === 'polygonal_fretwork'
        ? 'Polygonal Fretwork'
        : 'CAD Centerline'
    : '—';

  return (
    <main className="flex-1 flex flex-col min-w-0 p-3 gap-2.5 overflow-hidden">
      {/* Compact Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div
          className="flex items-center gap-1 p-1 bg-slate-200/70 rounded-md"
          role="tablist"
          aria-label="Viewport Mode"
        >
          {(
            [
              { id: 'side-by-side', label: 'Side-by-Side' },
              { id: 'overlay', label: 'Overlay Diff' },
              { id: 'xml', label: 'SVG XML' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={viewTab === tab.id}
              onClick={() => setViewTab(tab.id)}
              className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                viewTab === tab.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          {viewTab !== 'xml' && warningCount > 0 && (
            <button
              type="button"
              data-testid="toggle-hazards-btn"
              aria-pressed={showHazards}
              onClick={() => setShowHazards((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded-md border transition-colors ${
                showHazards
                  ? 'bg-amber-50 border-amber-300 text-amber-900'
                  : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
              }`}
            >
              <AlertTriangle className="w-3.5 h-3.5 text-amber-600" aria-hidden="true" />
              Hazards ({warningCount})
            </button>
          )}

          {viewTab !== 'xml' && (
            <div className="flex items-center gap-1 p-1 bg-slate-200/70 rounded-md" role="group" aria-label="Zoom">
              {(['fit', '100', '200'] as const).map((z) => (
                <button
                  key={z}
                  type="button"
                  onClick={() => setZoom(z)}
                  aria-pressed={zoom === z}
                  className={`px-2.5 py-1 text-xs font-mono rounded transition-colors whitespace-nowrap ${
                    zoom === z
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {z === 'fit' ? 'Fit' : `${z}%`}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {error && (
        <div role="alert" className="bg-red-50 border border-red-200 text-red-700 text-xs px-3 py-2 rounded-md shrink-0">
          {error}
        </div>
      )}

      {/* Maximized Viewport Body */}
      {viewTab === 'side-by-side' && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 flex-1 min-h-[420px]">
          <div className="bg-white border border-slate-200 rounded-md flex flex-col overflow-hidden">
            <div className="px-3 py-2 border-b border-slate-200 flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-900">Original Raster</span>
              <span className="font-mono tabular-nums text-slate-500">
                {result
                  ? `${result.originalWidth}×${result.originalHeight} px (${result.upscaleFactor}×)`
                  : ''}
              </span>
            </div>
            <div className="flex-1 checkerboard-surface p-3 flex items-center justify-center overflow-auto">
              {renderRasterImg(originalDataUrl, 'Original raster source', 'original-raster-preview')}
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-md flex flex-col overflow-hidden">
            <div className="px-3 py-2 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-slate-900">
                {result?.resolvedMode === 'contour_logo'
                  ? 'Graphic Fill SVG'
                  : result?.resolvedMode === 'polygonal_fretwork'
                    ? 'Polygonal Fretwork CAM SVG'
                    : 'CAD Centerline CAM SVG'}{' '}
                {isProcessing ? '(Updating...)' : ''}
              </span>
              {result?.resolvedMode !== 'contour_logo' ? (
                <div className="flex items-center gap-2.5 text-[11px] text-slate-600">
                  <span className="inline-flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full bg-[#FF0000] inline-block" />
                    Outer
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full bg-[#0000FF] inline-block" />
                    Pocket
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full bg-[#00AA00] inline-block" />
                    Score
                  </span>
                </div>
              ) : (
                <span className="font-mono tabular-nums text-slate-500">
                  {parsedSvg ? `${parsedSvg.widthAttr} × ${parsedSvg.heightAttr}` : ''}
                </span>
              )}
            </div>
            <div className="flex-1 checkerboard-surface p-3 flex items-center justify-center overflow-auto">
              {renderVectorSvg()}
            </div>
          </div>
        </div>
      )}

      {viewTab === 'overlay' && (
        <div className="bg-white border border-slate-200 rounded-md flex flex-col flex-1 min-h-[420px] overflow-hidden">
          <div className="px-3 py-2 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-slate-900">Overlay Diff</span>
              <div className="flex items-center gap-1 bg-slate-100 p-0.5 rounded border border-slate-200">
                <button
                  type="button"
                  onClick={() => setOverlaySource('processed')}
                  className={`px-2 py-0.5 text-[11px] rounded font-medium ${
                    activeSourceMode === 'processed'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600'
                  }`}
                >
                  Processed Raster
                </button>
                <button
                  type="button"
                  disabled={!referencePhotoUrl}
                  data-testid="overlay-source-reference-btn"
                  onClick={() => setOverlaySource('reference')}
                  title={referencePhotoName || 'Upload a Reference Photo in sidebar first'}
                  className={`px-2 py-0.5 text-[11px] rounded font-medium disabled:opacity-40 ${
                    activeSourceMode === 'reference'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600'
                  }`}
                >
                  Reference Photo
                </button>
              </div>

              <button
                type="button"
                data-testid="calibrate-2pt-btn"
                aria-pressed={calibrateActive}
                onClick={() => {
                  setCalibrateActive((v) => !v);
                  setCalPtsMm([]);
                }}
                className={`inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium rounded border transition-colors ${
                  calibrateActive
                    ? 'bg-blue-600 border-blue-600 text-white'
                    : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                }`}
              >
                <Ruler className="w-3 h-3" aria-hidden="true" />
                {calibrateActive ? 'Cancel Calibrate' : '2-Point Calibrate'}
              </button>
            </div>

            {activeSourceMode === 'reference' && (
              <div className="inline-flex items-center gap-1.5 text-[11px] text-slate-600">
                <span>Nudge X/Y</span>
                <input
                  type="number"
                  step={0.5}
                  value={nudgeXMm}
                  onChange={(e) => setNudgeXMm(Number(e.target.value) || 0)}
                  className="w-12 px-1 py-0.5 border border-slate-200 rounded font-mono text-[11px]"
                  title="Horizontal nudge (mm)"
                />
                <input
                  type="number"
                  step={0.5}
                  value={nudgeYMm}
                  onChange={(e) => setNudgeYMm(Number(e.target.value) || 0)}
                  className="w-12 px-1 py-0.5 border border-slate-200 rounded font-mono text-[11px]"
                  title="Vertical nudge (mm)"
                />
                <span>Scale%</span>
                <input
                  type="number"
                  min={50}
                  max={150}
                  step={0.5}
                  value={refScalePct}
                  onChange={(e) => setRefScalePct(Number(e.target.value) || 100)}
                  className="w-13 px-1 py-0.5 border border-slate-200 rounded font-mono text-[11px]"
                />
                <button
                  type="button"
                  onClick={() => {
                    setNudgeXMm(0);
                    setNudgeYMm(0);
                    setRefScalePct(100);
                  }}
                  className="p-1 border border-slate-200 rounded hover:bg-slate-50"
                  title="Reset alignment"
                >
                  <RotateCcw className="w-3 h-3" aria-hidden="true" />
                </button>
              </div>
            )}
          </div>

          {calibrateActive && (
            <div className="px-3 py-1.5 bg-blue-50 border-b border-blue-200 flex flex-wrap items-center justify-between gap-2 text-xs text-blue-950">
              <span>
                {calPtsMm.length === 0 && 'Click Point 1 on a known dimension feature.'}
                {calPtsMm.length === 1 && 'Click Point 2 to complete the calibration span.'}
                {calPtsMm.length === 2 &&
                  measuredCalMm !== null &&
                  `Measured span: ${measuredCalMm.toFixed(2)} mm at current ${targetWidthMm} mm width.`}
              </span>
              {calPtsMm.length === 2 && (
                <div className="flex items-center gap-2">
                  <label className="inline-flex items-center gap-1.5">
                    <span>Known (mm):</span>
                    <input
                      type="number"
                      min={0.1}
                      max={5000}
                      step={0.5}
                      value={knownDistMm}
                      data-testid="calibrate-known-mm"
                      onChange={(e) => setKnownDistMm(e.target.value)}
                      className="w-20 px-2 py-0.5 bg-white border border-blue-300 rounded font-mono text-xs"
                    />
                  </label>
                  <button
                    type="button"
                    data-testid="apply-calibration-btn"
                    onClick={handleApplyCal}
                    className="px-2.5 py-0.5 bg-blue-600 text-white rounded font-semibold hover:bg-blue-700"
                  >
                    Apply Scale
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Dark Overlay Canvas with Prominent Floating Overlay Opacity Control */}
          <div className="relative flex-1 bg-slate-950 p-4 pt-12 flex items-center justify-center overflow-auto">
            <div className="absolute top-2.5 left-1/2 -translate-x-1/2 z-10 inline-flex items-center gap-2.5 px-3 py-1.5 bg-slate-900/90 border border-slate-700 rounded-md shadow-sm text-xs text-slate-100">
              <label htmlFor="overlay-opacity-slider" className="font-medium whitespace-nowrap">
                Overlay Opacity
              </label>
              <input
                id="overlay-opacity-slider"
                data-testid="overlay-opacity-slider"
                type="range"
                min={0}
                max={100}
                step={1}
                value={overlayOpacity}
                onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                className="w-28 accent-cyan-400 cursor-pointer"
              />
              <span
                className="font-mono tabular-nums text-cyan-300 w-9 text-right"
                data-testid="overlay-opacity-value"
              >
                {overlayOpacity}%
              </span>
            </div>

            <div
              ref={overlayStageRef}
              onClick={handleOverlayStageClick}
              className={`relative inline-block border border-slate-800 ${
                calibrateActive ? 'cursor-crosshair' : ''
              }`}
            >
              <img
                src={
                  activeSourceMode === 'reference' && referencePhotoUrl
                    ? referencePhotoUrl
                    : redDiffDataUrl || originalDataUrl
                }
                alt="Source raster in overlay diff"
                data-testid="overlay-red-raster"
                style={{
                  ...getSizeProps().style,
                  transform:
                    activeSourceMode === 'reference'
                      ? `translate(${nudgeXMm * 2}px, ${nudgeYMm * 2}px) scale(${refScalePct / 100})`
                      : undefined,
                }}
                referrerPolicy="no-referrer"
                className={`block ${getSizeProps().className}`}
              />
              {parsedSvg && (
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  viewBox={parsedSvg.viewBox}
                  data-testid="overlay-cyan-svg"
                  style={{ opacity: overlayOpacity / 100 }}
                  className="absolute inset-0 w-full h-full pointer-events-none"
                >
                  {parsedSvg.circles.map((c, idx) => (
                    <circle
                      key={`oc-${idx}`}
                      cx={c.cx}
                      cy={c.cy}
                      r={c.r}
                      fill="none"
                      stroke="#22d3ee"
                      strokeDasharray={c.dashArray}
                      strokeWidth={1.75}
                      vectorEffect="non-scaling-stroke"
                    />
                  ))}
                  {parsedSvg.paths.map((p, idx) => (
                    <path
                      key={`op-${idx}`}
                      d={p.d}
                      fill="none"
                      stroke="#22d3ee"
                      strokeDasharray={p.dashArray}
                      strokeWidth={1.75}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      vectorEffect="non-scaling-stroke"
                    />
                  ))}
                  {renderHazardOverlays(result?.validation.warnings ?? [], parsedSvg.vbWidth)}
                  {calPtsMm.map((pt, idx) => (
                    <circle
                      key={`cal-${idx}`}
                      cx={pt.x}
                      cy={pt.y}
                      r={Math.max(1.2, parsedSvg.vbWidth * 0.012)}
                      fill="#facc15"
                      stroke="#0f172a"
                      strokeWidth={1.2}
                      vectorEffect="non-scaling-stroke"
                    />
                  ))}
                  {calPtsMm.length === 2 && (
                    <line
                      x1={calPtsMm[0].x}
                      y1={calPtsMm[0].y}
                      x2={calPtsMm[1].x}
                      y2={calPtsMm[1].y}
                      stroke="#facc15"
                      strokeWidth={2}
                      strokeDasharray="4 2"
                      vectorEffect="non-scaling-stroke"
                    />
                  )}
                </svg>
              )}
            </div>
          </div>
        </div>
      )}

      {viewTab === 'xml' && (
        <div className="bg-white border border-slate-200 rounded-md flex flex-col flex-1 min-h-[420px] overflow-hidden">
          <div className="px-3 py-2 border-b border-slate-200 flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-900">
              CAM-Ready SVG XML (Millimeter Units &amp; Layered &lt;g&gt;)
            </span>
            <button
              type="button"
              onClick={handleCopyXml}
              disabled={!result?.svg}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 border border-slate-200 rounded text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              {copiedXml ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
              {copiedXml ? 'Copied' : 'Copy XML'}
            </button>
          </div>
          <pre
            data-testid="svg-xml-code"
            className="flex-1 p-4 text-xs font-mono text-slate-800 bg-slate-50 overflow-auto leading-relaxed whitespace-pre-wrap break-all"
          >
            {result?.svg || 'No SVG generated yet.'}
          </pre>
        </div>
      )}

      {/* Compact single-line bottom telemetry strip */}
      <div
        data-testid="metrics-bar"
        className="shrink-0 bg-white border border-slate-200 rounded-md px-3 py-1.5 flex items-center gap-x-3 overflow-x-auto whitespace-nowrap text-[11px] text-slate-600"
      >
        <span>
          Mode{' '}
          <strong className="font-mono text-slate-900 font-medium" data-testid="metric-mode">
            {modeLabel}
          </strong>
        </span>
        <span aria-hidden="true" className="text-slate-300">·</span>
        <span>
          Size{' '}
          <strong className="font-mono tabular-nums text-slate-900 font-medium" data-testid="metric-size-mm">
            {result ? `${result.widthMm}×${result.heightMm} mm` : '—'}
          </strong>
        </span>
        <span aria-hidden="true" className="text-slate-300">·</span>
        <span>
          {result?.resolvedMode === 'contour_logo' ? 'Compound' : 'Outer'}{' '}
          <strong className="font-mono tabular-nums text-slate-900 font-medium" data-testid="metric-outer">
            {result ? result.outerCount : '—'}
          </strong>
        </span>
        <span aria-hidden="true" className="text-slate-300">·</span>
        <span>
          {result?.resolvedMode === 'contour_logo' ? 'Holes' : 'Pockets'}{' '}
          <strong className="font-mono tabular-nums text-slate-900 font-medium" data-testid="metric-holes">
            {result ? result.holeCount : '—'}
          </strong>
        </span>
        <span aria-hidden="true" className="text-slate-300">·</span>
        <span>
          Score{' '}
          <strong className="font-mono tabular-nums text-slate-900 font-medium" data-testid="metric-features">
            {result ? result.centerlineCount : '—'}
          </strong>
        </span>
        <span aria-hidden="true" className="text-slate-300">·</span>
        <span>
          L / ◯ / A / C{' '}
          <strong className="font-mono tabular-nums text-slate-900 font-medium" data-testid="metric-primitives">
            {result
              ? `${result.lineCount} / ${result.circleCount} / ${result.arcCount} / ${result.bezierCount}`
              : '—'}
          </strong>
        </span>
        <span aria-hidden="true" className="text-slate-300">·</span>
        <span>
          CAM Hazards{' '}
          <strong
            className={`font-mono tabular-nums font-medium ${
              warningCount > 0 ? 'text-amber-700' : 'text-emerald-700'
            }`}
            data-testid="metric-hazards"
          >
            {result ? warningCount : '—'}
          </strong>
        </span>
        <span aria-hidden="true" className="text-slate-300">·</span>
        <span>
          <strong className="font-mono tabular-nums text-slate-900 font-medium">
            {result ? `${result.elapsedMs.toFixed(1)} ms` : '—'}
          </strong>
        </span>
      </div>
    </main>
  );
}
