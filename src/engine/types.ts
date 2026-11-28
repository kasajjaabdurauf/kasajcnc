export interface RasterBuffer {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}

export interface Point {
  x: number;
  y: number;
}

export type CncLayerName =
  | 'outer_perimeter'
  | 'inner_pockets'
  | 'centerlines_score'
  | 'outer_profile'
  | 'holes'
  | 'centerlines'
  | 'features';

export type EngineMode =
  | 'auto'
  | 'cad_centerline'
  | 'polygonal_fretwork'
  | 'contour_logo';

export type ResolvedMode =
  | 'cad_centerline'
  | 'polygonal_fretwork'
  | 'contour_logo';

export type CncPresetId = 'laser' | 'plasma' | 'router' | 'custom';
export type SymmetryMode = 'none' | 'mirror_x' | 'mirror_y' | 'quad_mirror';

export interface CncPresetSpec {
  id: CncPresetId;
  label: string;
  shortLabel: string;
  kerfMm: number;
  minBridgeMm: number;
  minHoleMm: number;
}

export const CNC_PRESETS: Record<Exclude<CncPresetId, 'custom'>, CncPresetSpec> = {
  laser: {
    id: 'laser',
    label: 'CO2 / Fiber Laser (0.2mm kerf / 1.0mm bridge)',
    shortLabel: 'Laser (0.2 / 1.0 mm)',
    kerfMm: 0.2,
    minBridgeMm: 1.0,
    minHoleMm: 0.8,
  },
  plasma: {
    id: 'plasma',
    label: 'Plasma Cutter (1.5mm kerf / 2.5mm bridge)',
    shortLabel: 'Plasma (1.5 / 2.5 mm)',
    kerfMm: 1.5,
    minBridgeMm: 2.5,
    minHoleMm: 3.0,
  },
  router: {
    id: 'router',
    label: 'CNC Router (3.175mm bit / 3.2mm bridge)',
    shortLabel: 'Router (3.175 / 3.2 mm)',
    kerfMm: 3.175,
    minBridgeMm: 3.2,
    minHoleMm: 3.2,
  },
};

export interface VectorizeOptions {
  /** Edge-preserving pre-smoothing radius in source pixels (recommended 0.5–1.2px). */
  smoothingRadiusPx?: number;
  /** Minimum enclosed area in source px² below which closed contours are discarded as noise. */
  minAreaPx2?: number;
  /** Maximum quantized colors in Graphic / Illustration Fill mode. */
  maxColors?: number;
  /** Snap straight CAD/Polygonal lines within ±1.5° of 0/22.5/30/45/60/67.5/90°. */
  angleSnap?: boolean;
  /** Snap circular hole diameters within ±0.15 mm to standard metric diameters. */
  snapHoleDiameters?: boolean;
  /** Physical RDP simplification tolerance in mm for polygonal/fretwork reconstruction. */
  polygonalToleranceMm?: number;
  /** Symmetry enforcement across X, Y, or both axes with 0.05 mm vertex welding. */
  symmetryMode?: SymmetryMode;
  /** Physical CNC machine validation thresholds (mm). */
  kerfMm?: number;
  minBridgeMm?: number;
  minHoleMm?: number;
}

export interface CncCircle {
  cx: number;
  cy: number;
  r: number;
  layer: CncLayerName;
  dashed?: boolean;
}

export interface CncPath {
  d: string;
  layer: CncLayerName;
  fill?: string;
  fillRule?: 'evenodd' | 'nonzero';
  stroke?: string;
  strokeWidth?: string;
  dashed?: boolean;
}

export type CncWarningKind = 'thin_bridge' | 'sub_kerf_hole' | 'micro_island';

export interface CncWarning {
  id: string;
  kind: CncWarningKind;
  severity: 'error' | 'warning';
  xMm: number;
  yMm: number;
  p1Mm?: Point;
  p2Mm?: Point;
  radiusMm?: number;
  actualMm: number;
  requiredMm: number;
  title: string;
  detail: string;
}

export interface CamValidationSummary {
  kerfMm: number;
  minBridgeMm: number;
  minHoleMm: number;
  thinBridgeCount: number;
  subKerfHoleCount: number;
  microIslandCount: number;
  warnings: CncWarning[];
}

export interface CncPreprocessResult {
  binaryMask: Uint8Array;
  edt: Float32Array;
  /** Continuous sub-pixel grayscale ink intensity field (0..255). */
  inkField: Float32Array;
  /** Optional upscaled & edge-preserving smoothed RGB buffer (3 bytes/px) for multi-color graphic mode. */
  smoothedRgb: Uint8Array | null;
  isColorImage: boolean;
  isoLevel: number;
  width: number;
  height: number;
  originalWidth: number;
  originalHeight: number;
  upscaleFactor: number;
  otsuThreshold: number;
  smoothingRadiusPx: number;
}

export interface CncVectorResult {
  svg: string;
  widthMm: number;
  heightMm: number;
  pixelWidth: number;
  pixelHeight: number;
  originalWidth: number;
  originalHeight: number;
  upscaleFactor: number;
  requestedMode: EngineMode;
  resolvedMode: ResolvedMode;
  outerCount: number;
  holeCount: number;
  featureCount: number;
  centerlineCount: number;
  lineCount: number;
  circleCount: number;
  arcCount: number;
  bezierCount: number;
  dedupedSegments: number;
  filteredNoiseCount: number;
  paletteColors: string[];
  otsuThreshold: number;
  smoothingRadiusPx: number;
  minAreaPx2: number;
  symmetryMode: SymmetryMode;
  validation: CamValidationSummary;
  svgBytes: number;
  elapsedMs: number;
  preprocessed: CncPreprocessResult;
}
