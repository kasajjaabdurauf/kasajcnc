import {
  Archive,
  ChevronDown,
  ChevronUp,
  Download,
  FileCode,
  FileSpreadsheet,
  FileText,
  Layers,
  Loader2,
  Moon,
  ScrollText,
  ShieldAlert,
  SlidersHorizontal,
  Sun,
  Upload,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { ChangeEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { triggerBlobDownload, triggerTextDownload } from '../api';
import { exportCncSvgToDxf } from '../engine/dxfExporter';
import {
  buildExportFilename,
  ExportViewId,
  getAvailableExportViews,
  resolveExportViewPayload,
} from '../engine/exportViews';
import { rasterBufferToDataUrl, SAMPLE_FIXTURES } from '../engine/samples';
import {
  CNC_PRESETS,
  CncPresetId,
  CncVectorResult,
  DualViewMode,
  EngineMode,
  RasterBuffer,
  SymmetryMode,
} from '../engine/types';
import { vectorizeCncRaster } from '../engine/vectorizer';
import {
  buildVectorForgePackData,
  generateVectorForgeFullPack,
  generateVectorForgePdfBytes,
  VectorForgePackSpecs,
} from '../standalone/vectorForgePackBuilder';

const STANDARD_MATERIALS = [
  '6061-T6 Aluminum',
  '5052-H32 Aluminum',
  '304 Stainless Steel',
  '1018 Mild Steel',
  '360 Brass',
  'Delrin / Acetal (POM)',
];

const STANDARD_FINISHES = [
  'As Machined / Deburred',
  'Clear Anodized Type II',
  'Black Anodized',
  'Bead Blasted',
  'Powder Coated Matte Black',
];

interface VectorForgeWorkbenchProps {
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
  onExitToTechDraw: () => void;
}

function extractAnchorNodes(svgXml: string): Array<{ x: number; y: number }> {
  const nodes: Array<{ x: number; y: number }> = [];
  const dMatches = svgXml.matchAll(/\bd="([^"]+)"/g);
  for (const m of dMatches) {
    const tokens = m[1].match(/[MLHVCSQTAZmlhvcsqtaz]|-?\d+(?:\.\d+)?/g);
    if (!tokens) continue;
    let i = 0;
    let cmd = 'M';
    let cx = 0;
    let cy = 0;
    const pushNode = (x: number, y: number) => {
      if (nodes.length < 600 && Number.isFinite(x) && Number.isFinite(y)) {
        nodes.push({ x, y });
      }
    };
    while (i < tokens.length) {
      const t = tokens[i];
      if (/^[A-Za-z]$/.test(t)) {
        cmd = t;
        i++;
        continue;
      }
      if (cmd === 'M' || cmd === 'L' || cmd === 'T') {
        cx = Number(tokens[i++]);
        cy = Number(tokens[i++]);
        pushNode(cx, cy);
        if (cmd === 'M') cmd = 'L';
      } else if (cmd === 'H') {
        cx = Number(tokens[i++]);
        pushNode(cx, cy);
      } else if (cmd === 'V') {
        cy = Number(tokens[i++]);
        pushNode(cx, cy);
      } else if (cmd === 'C') {
        i += 4;
        cx = Number(tokens[i++]);
        cy = Number(tokens[i++]);
        pushNode(cx, cy);
      } else if (cmd === 'S' || cmd === 'Q') {
        i += 2;
        cx = Number(tokens[i++]);
        cy = Number(tokens[i++]);
        pushNode(cx, cy);
      } else if (cmd === 'A') {
        i += 5;
        cx = Number(tokens[i++]);
        cy = Number(tokens[i++]);
        pushNode(cx, cy);
      } else {
        i++;
      }
    }
  }
  return nodes;
}

async function fileToRasterBuffer(file: File): Promise<{ raster: RasterBuffer; previewUrl: string }> {
  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('Failed to load raster file.'));
    reader.readAsDataURL(file);
  });

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Failed to decode uploaded image.'));
    el.src = dataUrl;
  });

  const maxDim = 1280;
  const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
  const w = Math.max(24, Math.round(img.width * scale));
  const h = Math.max(24, Math.round(img.height * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(img, 0, 0, w, h);
  const imgData = ctx.getImageData(0, 0, w, h);
  return {
    raster: { width: w, height: h, data: imgData.data },
    previewUrl: dataUrl,
  };
}

async function imageDataUrlToPngBytes(dataUrl: string): Promise<Uint8Array> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Failed to encode reference PNG for PDF.'));
    el.src = dataUrl;
  });

  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, img.naturalWidth || img.width);
  canvas.height = Math.max(1, img.naturalHeight || img.height);
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => {
      if (b) resolve(b);
      else reject(new Error('Canvas PNG export failed.'));
    }, 'image/png');
  });
  return new Uint8Array(await blob.arrayBuffer());
}

export function VectorForgeWorkbench({
  theme,
  onToggleTheme,
  onExitToTechDraw,
}: VectorForgeWorkbenchProps) {
  const uploadRef = useRef<HTMLInputElement | null>(null);

  const [selectedSampleId, setSelectedSampleId] = useState<string>(SAMPLE_FIXTURES[0].id);
  const [sourceName, setSourceName] = useState<string>(SAMPLE_FIXTURES[0].name);
  const [sourceRaster, setSourceRaster] = useState<RasterBuffer>(() => SAMPLE_FIXTURES[0].buildBuffer());
  const [sourcePreviewUrl, setSourcePreviewUrl] = useState<string>(() =>
    rasterBufferToDataUrl(SAMPLE_FIXTURES[0].buildBuffer()),
  );

  // Engine parameters (pure VectorForge controls)
  const [mode, setMode] = useState<EngineMode>('auto');
  const [targetWidthMm, setTargetWidthMm] = useState<number>(120);
  const [preset, setPreset] = useState<CncPresetId>('laser');
  const [kerfMm, setKerfMm] = useState<number>(0.2);
  const [minBridgeMm, setMinBridgeMm] = useState<number>(1.0);
  const [minHoleMm, setMinHoleMm] = useState<number>(0.8);
  const [angleSnap, setAngleSnap] = useState<boolean>(true);
  const [snapHoleDiameters, setSnapHoleDiameters] = useState<boolean>(true);
  const [autoGridSnap, setAutoGridSnap] = useState<boolean>(true);
  const [hollowStrokeDetection, setHollowStrokeDetection] = useState<boolean>(true);
  const [symmetryMode, setSymmetryMode] = useState<SymmetryMode>('none');

  // Inspection & export UI state
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [inspectTab, setInspectTab] = useState<'side_by_side' | 'overlay'>('side_by_side');
  const [dualViewMode, setDualViewMode] = useState<DualViewMode>('centerline');
  const [overlayOpacity, setOverlayOpacity] = useState<number>(0.85);
  const [showOuter, setShowOuter] = useState<boolean>(true);
  const [showPockets, setShowPockets] = useState<boolean>(true);
  const [showScore, setShowScore] = useState<boolean>(true);
  const [showHazards, setShowHazards] = useState<boolean>(true);
  const [showNodes, setShowNodes] = useState<boolean>(false);
  const [zoomPct, setZoomPct] = useState<number>(100);
  const [exportView, setExportView] = useState<ExportViewId>('active');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Machinist Pack & PDF Metadata (uses uploaded image directly as reference everywhere)
  const [packTitle, setPackTitle] = useState<string>('');
  const [drawingNumber, setDrawingNumber] = useState<string>('VF-0001');
  const [material, setMaterial] = useState<string>('6061-T6 Aluminum');
  const [thicknessMm, setThicknessMm] = useState<number>(6.0);
  const [finish, setFinish] = useState<string>('As Machined / Deburred');
  const [tolerances, setTolerances] = useState<string>('ISO 2768-mK (±0.10 mm)');
  const [customNotes, setCustomNotes] = useState<string>('');
  const [packingStatus, setPackingStatus] = useState<'idle' | 'pdf' | 'zip'>('idle');

  const runVectorize = useCallback((): CncVectorResult | null => {
    try {
      setErrorMsg(null);
      return vectorizeCncRaster(sourceRaster, Math.max(5, targetWidthMm), mode, undefined, {
        angleSnap,
        snapHoleDiameters,
        autoGridSnap,
        hollowStrokeDetection,
        symmetryMode,
        kerfMm,
        minBridgeMm,
        minHoleMm,
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Vectorization error');
      return null;
    }
  }, [
    sourceRaster,
    targetWidthMm,
    mode,
    angleSnap,
    snapHoleDiameters,
    autoGridSnap,
    hollowStrokeDetection,
    symmetryMode,
    kerfMm,
    minBridgeMm,
    minHoleMm,
  ]);

  const result = useMemo(() => runVectorize(), [runVectorize]);

  useEffect(() => {
    if (result?.dualView?.available) {
      setDualViewMode(result.dualView.defaultView);
    }
  }, [result?.resolvedMode, sourceName]);

  const handleSampleChange = (id: string) => {
    const sample = SAMPLE_FIXTURES.find((s) => s.id === id);
    if (!sample) return;
    setSelectedSampleId(sample.id);
    setSourceName(sample.name);
    const buf = sample.buildBuffer();
    setSourceRaster(buf);
    setSourcePreviewUrl(rasterBufferToDataUrl(buf));
    setExportView('active');
  };

  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const { raster, previewUrl } = await fileToRasterBuffer(file);
      setSelectedSampleId('');
      setSourceName(file.name.replace(/\.[^.]+$/, ''));
      setSourceRaster(raster);
      setSourcePreviewUrl(previewUrl);
      setExportView('active');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Could not read image');
    }
  };

  const handleSelectPreset = (next: CncPresetId) => {
    setPreset(next);
    if (next !== 'custom') {
      const spec = CNC_PRESETS[next];
      setKerfMm(spec.kerfMm);
      setMinBridgeMm(spec.minBridgeMm);
      setMinHoleMm(spec.minHoleMm);
    }
  };

  const exportOptions = useMemo(
    () => getAvailableExportViews(result, dualViewMode),
    [result, dualViewMode],
  );

  const currentPackSpecs = useMemo<VectorForgePackSpecs>(
    () => ({
      partTitle: packTitle.trim() || sourceName,
      drawingNumber,
      material,
      thicknessMm,
      finish,
      tolerances,
      preset,
      kerfMm,
      minBridgeMm,
      minHoleMm,
      customNotes,
    }),
    [
      packTitle,
      sourceName,
      drawingNumber,
      material,
      thicknessMm,
      finish,
      tolerances,
      preset,
      kerfMm,
      minBridgeMm,
      minHoleMm,
      customNotes,
    ],
  );

  const handleDownload = (ext: 'svg' | 'dxf') => {
    if (!result) return;
    const payload = resolveExportViewPayload({
      exportView,
      dualViewMode,
      result,
    });
    const filename = buildExportFilename(
      packTitle.trim() || sourceName,
      result.widthMm,
      payload.suffix,
      ext,
    );
    if (ext === 'svg') {
      triggerTextDownload(payload.svg, filename, 'image/svg+xml');
    } else {
      const dxf = exportCncSvgToDxf(payload.svg);
      triggerTextDownload(dxf, filename, 'application/dxf');
    }
  };

  const handleDownloadSummary = () => {
    if (!result) return;
    const packData = buildVectorForgePackData({
      sourceName,
      result,
      specs: currentPackSpecs,
    });
    triggerTextDownload(
      packData.readmeTxt,
      `${packData.partSlug}-${Math.round(result.widthMm)}mm-machinist-summary.txt`,
      'text/plain',
    );
  };

  const handleDownloadPdf = async () => {
    if (!result || packingStatus !== 'idle') return;
    setPackingStatus('pdf');
    setErrorMsg(null);
    try {
      const refBytes = await imageDataUrlToPngBytes(sourcePreviewUrl);
      const { pdfBytes, filename } = await generateVectorForgePdfBytes({
        sourceName,
        result,
        specs: currentPackSpecs,
        referencePngBytes: refBytes,
      });
      triggerBlobDownload(
        new Blob([pdfBytes.buffer as ArrayBuffer], { type: 'application/pdf' }),
        filename,
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'PDF generation failed.');
    } finally {
      setPackingStatus('idle');
    }
  };

  const handleDownloadFullPack = async () => {
    if (!result || packingStatus !== 'idle') return;
    setPackingStatus('zip');
    setErrorMsg(null);
    try {
      const refBytes = await imageDataUrlToPngBytes(sourcePreviewUrl);
      const { zipBlob, zipFilename } = await generateVectorForgeFullPack({
        sourceName,
        result,
        specs: currentPackSpecs,
        referencePngBytes: refBytes,
        exportView,
        dualViewMode,
      });
      triggerBlobDownload(zipBlob, zipFilename);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Pack export failed.');
    } finally {
      setPackingStatus('idle');
    }
  };

  const activeSvg = useMemo(() => {
    if (!result) return '';
    if (result.dualView?.available) {
      if (dualViewMode === 'centerline') return result.dualView.centerlineSvg;
      if (dualViewMode === 'contour') return result.dualView.contourSvg;
    }
    return result.svg;
  }, [result, dualViewMode]);

  const anchorNodes = useMemo(() => {
    if (!showNodes || !activeSvg) return [];
    return extractAnchorNodes(activeSvg);
  }, [showNodes, activeSvg]);

  const layerToggleClasses = [
    !showOuter ? 'vf-hide-outer' : '',
    !showPockets ? 'vf-hide-pockets' : '',
    !showScore ? 'vf-hide-score' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div
      data-testid="vectorforge-original-workbench"
      className="h-screen w-screen overflow-hidden flex flex-col bg-[#F7F7F8] dark:bg-[#0B0F17] text-[#111827] dark:text-[#F3F4F6]"
    >
      <input
        ref={uploadRef}
        type="file"
        accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
        className="hidden"
        onChange={handleFileChange}
      />

      {/* Compact Top Workbench Bar */}
      <header className="min-h-14 px-3 py-2 bg-[#FFFFFF] dark:bg-[#121824] border-b border-[#E5E7EB] dark:border-[#232C3B] flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 shrink-0">
          <div className="flex items-center gap-1.5">
            <span className="font-semibold text-[13.5px] tracking-tight">VectorForge</span>
            <span className="hidden 2xl:inline-flex font-mono text-[10px] px-1.5 py-0.5 rounded bg-[#F3F4F6] dark:bg-[#1B2230] text-[#4B5563] dark:text-[#9CA3AF] border border-[#E5E7EB] dark:border-[#2A3342]">
              DIRECT CAD
            </span>
          </div>

          <button
            type="button"
            onClick={onExitToTechDraw}
            data-testid="toggle-to-techdraw"
            className="inline-flex items-center gap-1 h-7 px-2 rounded-full bg-transparent border border-[#E5E7EB] dark:border-[#2A3342] text-[11px] font-medium text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#111827] dark:hover:text-[#F3F4F6] hover:bg-[#F7F7F8] dark:hover:bg-[#1B2230] cursor-pointer whitespace-nowrap"
            title="Open shelved TechDraw CNC workspace"
          >
            <span>TechDraw</span>
          </button>
        </div>

        {/* Center Compact Sample Selector + Upload + Mode + Width + CNC & Pack Specs */}
        <div className="flex flex-wrap items-center gap-1.5">
          <select
            aria-label="VectorForge sample fixture"
            value={selectedSampleId}
            onChange={(e) => handleSampleChange(e.target.value)}
            className="h-8 max-w-[168px] px-2 rounded-md bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] text-[12px] text-[#111827] dark:text-[#F3F4F6] outline-none cursor-pointer truncate"
          >
            <option value="" disabled>
              {selectedSampleId ? 'Select sample...' : `Uploaded: ${sourceName}`}
            </option>
            {SAMPLE_FIXTURES.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => uploadRef.current?.click()}
            className="inline-flex items-center gap-1.5 h-8 px-2.5 rounded-md bg-[#111827] dark:bg-[#F3F4F6] text-white dark:text-[#111827] text-[12px] font-medium hover:opacity-90 cursor-pointer whitespace-nowrap"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Upload</span>
          </button>

          <select
            aria-label="VectorForge tracing mode"
            value={mode}
            onChange={(e) => setMode(e.target.value as EngineMode)}
            className="h-8 max-w-[155px] px-2 rounded-md bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11.5px] text-[#111827] dark:text-[#F3F4F6] outline-none cursor-pointer"
          >
            <option value="auto">Mode: Auto</option>
            <option value="cad_centerline">Mode: CAD Centerline</option>
            <option value="polygonal_fretwork">Mode: Polygonal Fretwork</option>
            <option value="organic_curve">Mode: Organic Curve</option>
            <option value="contour_logo">Mode: Contour / Fill</option>
          </select>

          <label className="inline-flex items-center gap-1 h-8 px-2 rounded-md bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11.5px]">
            <span className="text-[#6B7280] dark:text-[#9CA3AF]">W:</span>
            <input
              type="number"
              min="5"
              step="5"
              value={targetWidthMm}
              onChange={(e) => {
                const v = parseFloat(e.target.value);
                if (Number.isFinite(v) && v > 0) setTargetWidthMm(v);
              }}
              aria-label="Target width in millimeters"
              className="w-11 bg-transparent text-[#111827] dark:text-[#F3F4F6] font-semibold outline-none"
            />
            <span className="text-[#6B7280] dark:text-[#9CA3AF]">mm</span>
          </label>

          <button
            type="button"
            data-testid="vf-options-toggle"
            onClick={() => setSettingsOpen((v) => !v)}
            aria-expanded={settingsOpen}
            className="inline-flex items-center gap-1 h-8 px-2.5 rounded-md bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] text-[12px] font-medium hover:bg-[#EFEFF1] dark:hover:bg-[#232C3B] cursor-pointer whitespace-nowrap"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>Options &amp; Pack</span>
            {settingsOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>

        {/* Right Exports (SVG, DXF, PDF, Full Pack) + Dark Mode Switch */}
        <div className="flex items-center gap-1.5 shrink-0">
          <select
            aria-label="Export view"
            value={exportView}
            onChange={(e) => setExportView(e.target.value as ExportViewId)}
            className="h-8 max-w-[138px] px-2 rounded-full bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11px] text-[#111827] dark:text-[#F3F4F6] outline-none cursor-pointer truncate"
          >
            {exportOptions.map((opt) => (
              <option key={opt.id} value={opt.id} disabled={!opt.available}>
                {opt.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => handleDownload('svg')}
            disabled={!result}
            className="inline-flex items-center gap-1 h-8 px-2 rounded-full bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11px] font-medium hover:bg-[#EFEFF1] dark:hover:bg-[#232C3B] cursor-pointer"
          >
            <FileSpreadsheet className="w-3 h-3" />
            <span>SVG</span>
          </button>

          <button
            type="button"
            onClick={() => handleDownload('dxf')}
            disabled={!result}
            className="inline-flex items-center gap-1 h-8 px-2 rounded-full bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11px] font-medium hover:bg-[#EFEFF1] dark:hover:bg-[#232C3B] cursor-pointer"
          >
            <Download className="w-3 h-3" />
            <span>DXF</span>
          </button>

          <button
            type="button"
            data-testid="vf-download-pdf"
            onClick={handleDownloadPdf}
            disabled={!result || packingStatus !== 'idle'}
            title="Download 2-sheet A3 PDF using your uploaded image directly as reference"
            className="inline-flex items-center gap-1 h-8 px-2 rounded-full bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11px] font-medium hover:bg-[#EFEFF1] dark:hover:bg-[#232C3B] disabled:opacity-50 cursor-pointer"
          >
            {packingStatus === 'pdf' ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <FileText className="w-3 h-3" />
            )}
            <span>PDF</span>
          </button>

          <button
            type="button"
            data-testid="vf-download-pack"
            onClick={handleDownloadFullPack}
            disabled={!result || packingStatus !== 'idle'}
            title="Download complete Machinist ZIP Pack (SVG, DXF, 2-Sheet Reference PDF, JSON Specs, & Machinist Summary)"
            className="inline-flex items-center gap-1 h-8 px-2.5 rounded-full bg-[#111827] dark:bg-[#F3F4F6] text-white dark:text-[#111827] font-mono text-[11px] font-medium hover:opacity-90 disabled:opacity-50 cursor-pointer whitespace-nowrap"
          >
            {packingStatus === 'zip' ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Archive className="w-3.5 h-3.5" />
            )}
            <span>Full Pack</span>
          </button>

          <button
            type="button"
            data-testid="vf-theme-toggle"
            onClick={onToggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            title={theme === 'dark' ? 'Light Mode' : 'Dark Mode'}
            className="w-8 h-8 rounded-full bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] flex items-center justify-center text-[#111827] dark:text-[#F3F4F6] hover:bg-[#EFEFF1] dark:hover:bg-[#232C3B] cursor-pointer"
          >
            {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* Collapsible Minimalist CNC Validation & Engine Parameters Panel */}
      {settingsOpen && (
        <div className="px-4 py-3 bg-[#FFFFFF] dark:bg-[#121824] border-b border-[#E5E7EB] dark:border-[#232C3B] flex flex-wrap items-center gap-4 text-[12px] shrink-0">
          <div className="flex items-center gap-1.5">
            <span className="font-mono text-[11px] text-[#6B7280] dark:text-[#9CA3AF]">PRESET:</span>
            {(['laser', 'plasma', 'router', 'custom'] as const).map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => handleSelectPreset(p)}
                className={`px-2.5 py-1 rounded font-mono text-[11px] border cursor-pointer ${
                  preset === p
                    ? 'bg-[#111827] dark:bg-[#F3F4F6] text-white dark:text-[#111827] border-[#111827] dark:border-[#F3F4F6]'
                    : 'bg-[#F7F7F8] dark:bg-[#1B2230] text-[#374151] dark:text-[#D1D5DB] border-[#E5E7EB] dark:border-[#2A3342]'
                }`}
              >
                {p.toUpperCase()}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2 font-mono text-[11px]">
            <label className="flex items-center gap-1">
              <span className="text-[#6B7280] dark:text-[#9CA3AF]">Kerf</span>
              <input
                type="number"
                step="0.05"
                min="0.05"
                value={kerfMm}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (Number.isFinite(v) && v > 0) {
                    setPreset('custom');
                    setKerfMm(v);
                  }
                }}
                className="w-14 px-1.5 py-0.5 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342]"
              />
            </label>
            <label className="flex items-center gap-1">
              <span className="text-[#6B7280] dark:text-[#9CA3AF]">Bridge</span>
              <input
                type="number"
                step="0.1"
                min="0.1"
                value={minBridgeMm}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (Number.isFinite(v) && v > 0) {
                    setPreset('custom');
                    setMinBridgeMm(v);
                  }
                }}
                className="w-14 px-1.5 py-0.5 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342]"
              />
            </label>
            <label className="flex items-center gap-1">
              <span className="text-[#6B7280] dark:text-[#9CA3AF]">HoleØ</span>
              <input
                type="number"
                step="0.1"
                min="0.1"
                value={minHoleMm}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (Number.isFinite(v) && v > 0) {
                    setPreset('custom');
                    setMinHoleMm(v);
                  }
                }}
                className="w-14 px-1.5 py-0.5 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342]"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-[11.5px]">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={hollowStrokeDetection}
                onChange={(e) => setHollowStrokeDetection(e.target.checked)}
                className="accent-[#111827] dark:accent-[#F3F4F6]"
              />
              <span>Hollow/Outlined Text Collapse</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={angleSnap}
                onChange={(e) => setAngleSnap(e.target.checked)}
                className="accent-[#111827] dark:accent-[#F3F4F6]"
              />
              <span>CAD Angle Snap</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={snapHoleDiameters}
                onChange={(e) => setSnapHoleDiameters(e.target.checked)}
                className="accent-[#111827] dark:accent-[#F3F4F6]"
              />
              <span>Metric Hole Snap</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={autoGridSnap}
                onChange={(e) => setAutoGridSnap(e.target.checked)}
                className="accent-[#111827] dark:accent-[#F3F4F6]"
              />
              <span>Auto-Grid Snap</span>
            </label>
            <select
              aria-label="Symmetry enforcement"
              value={symmetryMode}
              onChange={(e) => setSymmetryMode(e.target.value as SymmetryMode)}
              className="px-2 py-0.5 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] text-[11.5px]"
            >
              <option value="none">Symmetry: None</option>
              <option value="mirror_x">Symmetry: Mirror X</option>
              <option value="mirror_y">Symmetry: Mirror Y</option>
              <option value="quad_mirror">Symmetry: Quad</option>
            </select>
          </div>

          {/* Machinist Pack & Reference PDF Metadata Row */}
          <div className="w-full pt-2.5 border-t border-[#E5E7EB] dark:border-[#232C3B] flex flex-wrap items-center gap-2.5 text-[11.5px]">
            <span className="font-mono text-[10.5px] text-[#6B7280] dark:text-[#9CA3AF]">
              PACK &amp; PDF SPECS:
            </span>
            <input
              type="text"
              value={packTitle}
              onChange={(e) => setPackTitle(e.target.value)}
              placeholder={sourceName}
              aria-label="Part title"
              className="w-44 h-7 px-2 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] text-[11.5px]"
            />
            <input
              type="text"
              value={drawingNumber}
              onChange={(e) => setDrawingNumber(e.target.value)}
              aria-label="Drawing number"
              className="w-24 h-7 px-2 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11.5px]"
            />
            <input
              list="vf-materials-list"
              value={material}
              onChange={(e) => setMaterial(e.target.value)}
              aria-label="Material"
              className="w-40 h-7 px-2 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] text-[11.5px]"
            />
            <datalist id="vf-materials-list">
              {STANDARD_MATERIALS.map((m) => (
                <option key={m} value={m} />
              ))}
            </datalist>
            <label className="inline-flex items-center gap-1 font-mono text-[11px]">
              <span className="text-[#6B7280] dark:text-[#9CA3AF]">Thk</span>
              <input
                type="number"
                step="0.5"
                min="0.5"
                value={thicknessMm}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (Number.isFinite(v) && v > 0) setThicknessMm(v);
                }}
                aria-label="Stock thickness mm"
                className="w-14 h-7 px-1.5 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11.5px]"
              />
              <span className="text-[#6B7280] dark:text-[#9CA3AF]">mm</span>
            </label>
            <input
              list="vf-finishes-list"
              value={finish}
              onChange={(e) => setFinish(e.target.value)}
              aria-label="Surface finish"
              className="w-40 h-7 px-2 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] text-[11.5px]"
            />
            <datalist id="vf-finishes-list">
              {STANDARD_FINISHES.map((f) => (
                <option key={f} value={f} />
              ))}
            </datalist>
            <input
              type="text"
              value={tolerances}
              onChange={(e) => setTolerances(e.target.value)}
              aria-label="Tolerances"
              className="w-40 h-7 px-2 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11px]"
            />
            <input
              type="text"
              value={customNotes}
              onChange={(e) => setCustomNotes(e.target.value)}
              placeholder="Optional shop notes for PDF & summary..."
              aria-label="Machinist notes"
              className="flex-1 min-w-[200px] h-7 px-2 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] text-[11.5px]"
            />
            <button
              type="button"
              data-testid="vf-download-summary"
              onClick={handleDownloadSummary}
              disabled={!result}
              className="inline-flex items-center gap-1 h-7 px-2.5 rounded bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11px] font-medium hover:bg-[#EFEFF1] dark:hover:bg-[#232C3B] cursor-pointer"
            >
              <ScrollText className="w-3 h-3" />
              <span>Summary (.txt)</span>
            </button>
          </div>
        </div>
      )}

      {errorMsg && (
        <div className="px-4 py-2 bg-red-50 dark:bg-red-950/60 border-b border-red-200 dark:border-red-900 text-red-800 dark:text-red-200 text-[12px]">
          {errorMsg}
        </div>
      )}

      {/* Inspection Sub-Toolbar */}
      <div className="px-4 py-2 bg-[#F7F7F8] dark:bg-[#0D121B] border-b border-[#E5E7EB] dark:border-[#232C3B] flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex p-0.5 rounded-full bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B]">
            <button
              type="button"
              onClick={() => setInspectTab('side_by_side')}
              className={`px-3 py-1 rounded-full text-[11.5px] font-medium cursor-pointer ${
                inspectTab === 'side_by_side'
                  ? 'bg-[#111827] dark:bg-[#F3F4F6] text-white dark:text-[#111827]'
                  : 'text-[#4B5563] dark:text-[#9CA3AF]'
              }`}
            >
              Side-by-Side (B&amp;W Hairline)
            </button>
            <button
              type="button"
              onClick={() => setInspectTab('overlay')}
              className={`px-3 py-1 rounded-full text-[11.5px] font-medium cursor-pointer ${
                inspectTab === 'overlay'
                  ? 'bg-[#111827] dark:bg-[#F3F4F6] text-white dark:text-[#111827]'
                  : 'text-[#4B5563] dark:text-[#9CA3AF]'
              }`}
            >
              Overlay Diff (CAM Layers)
            </button>
          </div>

          {result?.dualView?.available && (
            <div className="inline-flex p-0.5 rounded-full bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B]">
              {(['centerline', 'contour', 'split'] as const).map((dv) => (
                <button
                  key={dv}
                  type="button"
                  onClick={() => setDualViewMode(dv)}
                  className={`px-2.5 py-1 rounded-full font-mono text-[11px] capitalize cursor-pointer ${
                    dualViewMode === dv
                      ? 'bg-[#111827] dark:bg-[#F3F4F6] text-white dark:text-[#111827]'
                      : 'text-[#4B5563] dark:text-[#9CA3AF]'
                  }`}
                >
                  {dv === 'split' ? 'Split View' : `${dv} View`}
                </button>
              ))}
            </div>
          )}

          {inspectTab === 'overlay' && (
            <div className="flex flex-wrap items-center gap-1.5">
              {(
                [
                  ['Outer', showOuter, () => setShowOuter((v) => !v), '#DC2626'],
                  ['Pockets', showPockets, () => setShowPockets((v) => !v), '#2563EB'],
                  ['Score', showScore, () => setShowScore((v) => !v), '#16A34A'],
                  ['Hazards', showHazards, () => setShowHazards((v) => !v), '#D97706'],
                  ['Nodes', showNodes, () => setShowNodes((v) => !v), '#111827'],
                ] as const
              ).map(([label, active, toggle, dotColor]) => (
                <button
                  key={label}
                  type="button"
                  onClick={toggle}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full font-mono text-[11px] border cursor-pointer ${
                    active
                      ? 'bg-[#FFFFFF] dark:bg-[#1B2230] border-[#111827] dark:border-[#9CA3AF] text-[#111827] dark:text-[#F3F4F6]'
                      : 'bg-transparent border-[#E5E7EB] dark:border-[#232C3B] text-[#9CA3AF]'
                  }`}
                >
                  <span
                    className="w-2 h-2 rounded-full"
                    style={{ backgroundColor: dotColor }}
                  />
                  <span>{label}</span>
                </button>
              ))}

              <label className="inline-flex items-center gap-1.5 ml-1 font-mono text-[11px] text-[#4B5563] dark:text-[#9CA3AF]">
                <span>Opacity</span>
                <input
                  type="range"
                  min="0.1"
                  max="1"
                  step="0.05"
                  value={overlayOpacity}
                  onChange={(e) => setOverlayOpacity(parseFloat(e.target.value))}
                  className="w-20 accent-[#111827] dark:accent-[#F3F4F6]"
                />
              </label>
            </div>
          )}
        </div>

        {/* Zoom Controls */}
        <div className="inline-flex items-center rounded-full bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B] px-1.5 h-7">
          <button
            type="button"
            aria-label="Zoom out"
            onClick={() => setZoomPct((z) => Math.max(50, z - 25))}
            className="p-1 text-[#4B5563] dark:text-[#9CA3AF] hover:text-[#111827] dark:hover:text-white cursor-pointer"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoomPct(100)}
            className="px-2 font-mono text-[11px] cursor-pointer"
          >
            {zoomPct}%
          </button>
          <button
            type="button"
            aria-label="Zoom in"
            onClick={() => setZoomPct((z) => Math.min(300, z + 25))}
            className="p-1 text-[#4B5563] dark:text-[#9CA3AF] hover:text-[#111827] dark:hover:text-white cursor-pointer"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Maximized Vector Canvas Workspace */}
      <main className="flex-1 overflow-auto cad-stage-grid p-4 flex items-center justify-center">
        {result && inspectTab === 'side_by_side' && (
          <div
            style={{ transform: `scale(${zoomPct / 100})`, transformOrigin: 'center center' }}
            className={`w-full max-w-[1380px] grid gap-4 transition-transform ${
              dualViewMode === 'split' && result.dualView?.available
                ? 'grid-cols-1 lg:grid-cols-3'
                : 'grid-cols-1 md:grid-cols-2'
            }`}
          >
            {/* Source Raster Panel */}
            <div className="bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B] rounded-xl p-3 flex flex-col">
              <div className="text-[10.5px] font-mono text-[#6B7280] dark:text-[#9CA3AF] mb-2 flex items-center justify-between">
                <span>SOURCE RASTER · {sourceName}</span>
                <span>
                  {result.originalWidth}×{result.originalHeight} px
                </span>
              </div>
              <div className="flex-1 min-h-[420px] rounded-lg bg-[#FFFFFF] border border-[#E5E7EB] dark:border-[#232C3B] p-3 flex items-center justify-center">
                <img
                  src={sourcePreviewUrl}
                  alt={sourceName}
                  className="max-h-[460px] w-auto max-w-full object-contain"
                />
              </div>
            </div>

            {/* Pure Black & White Hairline Vector Preview (or Split Centerline + Contour) */}
            {dualViewMode === 'split' && result.dualView?.available ? (
              <>
                <div className="bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B] rounded-xl p-3 flex flex-col">
                  <div className="text-[10.5px] font-mono text-[#6B7280] dark:text-[#9CA3AF] mb-2 flex items-center justify-between">
                    <span>CENTERLINE VIEW</span>
                    <span>SINGLE-PATH SCORE</span>
                  </div>
                  <div
                    className="rauf-svg-container rauf-svg-monochrome flex-1 min-h-[420px] rounded-lg bg-[#FFFFFF] border border-[#E5E7EB] dark:border-[#232C3B] p-3 flex items-center justify-center"
                    dangerouslySetInnerHTML={{ __html: result.dualView.centerlineSvg }}
                  />
                </div>
                <div className="bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B] rounded-xl p-3 flex flex-col">
                  <div className="text-[10.5px] font-mono text-[#6B7280] dark:text-[#9CA3AF] mb-2 flex items-center justify-between">
                    <span>CONTOUR VIEW</span>
                    <span>BOUNDARY WALLS</span>
                  </div>
                  <div
                    className="rauf-svg-container rauf-svg-monochrome flex-1 min-h-[420px] rounded-lg bg-[#FFFFFF] border border-[#E5E7EB] dark:border-[#232C3B] p-3 flex items-center justify-center"
                    dangerouslySetInnerHTML={{ __html: result.dualView.contourSvg }}
                  />
                </div>
              </>
            ) : (
              <div className="bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B] rounded-xl p-3 flex flex-col">
                <div className="text-[10.5px] font-mono text-[#6B7280] dark:text-[#9CA3AF] mb-2 flex items-center justify-between">
                  <span>
                    VECTOR OUTPUT ·{' '}
                    {result.dualView?.available
                      ? `${dualViewMode.toUpperCase()} (0.5px B&W)`
                      : 'HAIRLINE B&W'}
                  </span>
                  <span>
                    {result.widthMm.toFixed(1)} × {result.heightMm.toFixed(1)} mm
                  </span>
                </div>
                <div
                  data-testid="vf-direct-svg-preview"
                  className="rauf-svg-container rauf-svg-monochrome flex-1 min-h-[420px] rounded-lg bg-[#FFFFFF] border border-[#E5E7EB] dark:border-[#232C3B] p-3 flex items-center justify-center"
                  dangerouslySetInnerHTML={{ __html: activeSvg }}
                />
              </div>
            )}
          </div>
        )}

        {result && inspectTab === 'overlay' && (
          <div
            style={{ transform: `scale(${zoomPct / 100})`, transformOrigin: 'center center' }}
            className="w-full max-w-[920px] bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B] rounded-xl p-4 flex flex-col"
          >
            <div className="relative w-full aspect-[4/3] max-h-[540px] rounded-lg bg-[#FFFFFF] border border-[#E5E7EB] dark:border-[#232C3B] overflow-hidden flex items-center justify-center">
              <div
                className="relative"
                style={{
                  aspectRatio: `${result.widthMm} / ${result.heightMm}`,
                  maxWidth: '100%',
                  maxHeight: '100%',
                  height: '100%',
                }}
              >
                <img
                  src={sourcePreviewUrl}
                  alt={sourceName}
                  className="w-full h-full object-contain opacity-45"
                />
                <div
                  style={{ opacity: overlayOpacity }}
                  className={`rauf-svg-container rauf-svg-cam absolute inset-0 ${layerToggleClasses}`}
                  dangerouslySetInnerHTML={{ __html: activeSvg }}
                />

                {(showHazards || showNodes) && (
                  <svg
                    viewBox={`0 0 ${result.widthMm} ${result.heightMm}`}
                    className="absolute inset-0 w-full h-full pointer-events-none"
                  >
                    {showHazards &&
                      result.validation.warnings.map((w) => (
                        <circle
                          key={w.id}
                          cx={w.xMm}
                          cy={w.yMm}
                          r={Math.max(1.8, result.widthMm * 0.015)}
                          fill="rgba(245, 158, 11, 0.25)"
                          stroke="#D97706"
                          strokeWidth={Math.max(0.3, result.widthMm * 0.003)}
                        />
                      ))}
                    {showNodes &&
                      anchorNodes.map((n, idx) => (
                        <circle
                          key={`nd-${idx}`}
                          cx={n.x}
                          cy={n.y}
                          r={Math.max(0.4, result.widthMm * 0.0035)}
                          fill="#111827"
                        />
                      ))}
                  </svg>
                )}
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Bottom Engine Diagnostics Bar */}
      {result && (
        <footer className="px-4 py-2 bg-[#FFFFFF] dark:bg-[#121824] border-t border-[#E5E7EB] dark:border-[#232C3B] flex flex-wrap items-center justify-between gap-3 text-[11px] font-mono shrink-0">
          <div className="flex flex-wrap items-center gap-3 text-[#4B5563] dark:text-[#9CA3AF]">
            <span>
              MODE: <strong className="text-[#111827] dark:text-[#F3F4F6]">{result.resolvedMode}</strong>
            </span>
            <span>
              L/O/A/C:{' '}
              <strong className="text-[#111827] dark:text-[#F3F4F6]">
                {result.lineCount}/{result.circleCount}/{result.arcCount}/{result.bezierCount}
              </strong>
            </span>
            <span>
              LAYERS:{' '}
              <strong className="text-[#111827] dark:text-[#F3F4F6]">
                Outer {result.outerCount} · Pockets {result.holeCount} · Score {result.featureCount}
              </strong>
            </span>
            {result.hollowTextDetected && (
              <span className="px-1.5 py-0.5 rounded bg-[#F3F4F6] dark:bg-[#1B2230] text-[#111827] dark:text-[#F3F4F6]">
                HOLLOW TEXT
              </span>
            )}
            {result.autoGridDetected && (
              <span className="px-1.5 py-0.5 rounded bg-[#F3F4F6] dark:bg-[#1B2230] text-[#111827] dark:text-[#F3F4F6]">
                GRID {result.autoGridDetected.cols}×{result.autoGridDetected.rows}
              </span>
            )}
          </div>

          <div className="flex items-center gap-3">
            {result.validation.warnings.length > 0 && (
              <span className="inline-flex items-center gap-1 text-amber-700 dark:text-amber-400">
                <ShieldAlert className="w-3.5 h-3.5" />
                <span>{result.validation.warnings.length} CAM Hazard(s)</span>
              </span>
            )}
            <span className="inline-flex items-center gap-1 text-[#6B7280] dark:text-[#9CA3AF]">
              <Layers className="w-3.5 h-3.5" />
              <span>{result.elapsedMs.toFixed(0)} ms</span>
            </span>
            <span className="inline-flex items-center gap-1 text-[#6B7280] dark:text-[#9CA3AF]">
              <FileCode className="w-3.5 h-3.5" />
              <span>{(result.svgBytes / 1024).toFixed(1)} KB</span>
            </span>
          </div>
        </footer>
      )}
    </div>
  );
}
