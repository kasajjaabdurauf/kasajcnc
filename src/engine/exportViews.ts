import { CncVectorResult, DualViewMode } from './types';

export type ExportViewId =
  | 'active'
  | 'centerline_only'
  | 'contour_only'
  | 'outer_only'
  | 'pockets_only'
  | 'score_only';

export interface ExportViewOption {
  id: ExportViewId;
  label: string;
  available: boolean;
}

export interface ResolvedExportPayload {
  svg: string;
  suffix: string;
  label: string;
}

const OUTER_LAYER_IDS = ['outer_perimeter', 'outer_profile'];
const POCKET_LAYER_IDS = ['inner_pockets', 'holes'];
const SCORE_LAYER_IDS = ['centerlines_score', 'centerlines', 'features'];

function readXmlAttr(attrs: string, name: string): string | null {
  const re = new RegExp(`\\b${name}\\s*=\\s*"([^"]*)"`, 'i');
  const m = attrs.match(re);
  return m ? m[1] : null;
}

/**
 * Checks whether any `<g id="...">` matching `layerIds` contains drawable vector primitives.
 */
export function hasSvgGeometryInLayers(svgXml: string | null | undefined, layerIds: string[]): boolean {
  if (!svgXml) return false;
  const keepSet = new Set(layerIds);
  const groupRe = /<g\b([^>]*?)(?:\s*\/>|>([\s\S]*?)<\/g>)/gi;
  let match: RegExpExecArray | null;
  while ((match = groupRe.exec(svgXml)) !== null) {
    const gid = readXmlAttr(match[1], 'id');
    const body = match[2] ?? '';
    if (gid && keepSet.has(gid) && /<(?:path|circle|line|polyline|polygon|rect)\b/i.test(body)) {
      return true;
    }
  }
  return false;
}

/**
 * Filters a VectorForge CNC SVG document so it contains only the requested `<g id="...">` layers
 * while keeping the XML declaration and exact millimeter `viewBox`/`width`/`height` attributes.
 */
export function filterCncSvgLayers(svgXml: string, keepLayerIds: string[]): string {
  if (!svgXml) return '';
  const svgOpenMatch = svgXml.match(/<svg\b[^>]*>/i);
  if (!svgOpenMatch) return svgXml;

  const keepSet = new Set(keepLayerIds);
  const keptGroups: string[] = [];
  const groupRe = /<g\b([^>]*?)(?:\s*\/>|>([\s\S]*?)<\/g>)/gi;
  let match: RegExpExecArray | null;
  while ((match = groupRe.exec(svgXml)) !== null) {
    const gid = readXmlAttr(match[1], 'id');
    if (gid && keepSet.has(gid)) {
      keptGroups.push(`  ${match[0].trim()}`);
    }
  }

  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    svgOpenMatch[0],
    ...keptGroups,
    '</svg>',
    '',
  ].join('\n');
}

export function getAvailableExportViews(
  result: CncVectorResult | null,
  dualViewMode: DualViewMode,
): ExportViewOption[] {
  if (!result) {
    return [
      { id: 'active', label: 'Active View', available: false },
      { id: 'centerline_only', label: 'Centerline View Only', available: false },
      { id: 'contour_only', label: 'Contour View Only', available: false },
      { id: 'outer_only', label: 'Outer Perimeter Only', available: false },
      { id: 'pockets_only', label: 'Inner Pockets Only', available: false },
      { id: 'score_only', label: 'Score / Etch Only', available: false },
    ];
  }

  const activeLabel = result.dualView?.available
    ? dualViewMode === 'centerline'
      ? 'Active (Centerline)'
      : dualViewMode === 'contour'
        ? 'Active (Contour)'
        : `Active (${result.dualView.defaultView === 'centerline' ? 'Centerline' : 'Contour'})`
    : 'Active View (All Layers)';

  const primarySvg =
    result.dualView?.available && dualViewMode === 'contour'
      ? result.dualView.contourSvg
      : result.dualView?.available && dualViewMode === 'centerline'
        ? result.dualView.centerlineSvg
        : result.svg;

  const hasOuter =
    hasSvgGeometryInLayers(primarySvg, OUTER_LAYER_IDS) ||
    hasSvgGeometryInLayers(result.svg, OUTER_LAYER_IDS);
  const hasPockets =
    hasSvgGeometryInLayers(primarySvg, POCKET_LAYER_IDS) ||
    hasSvgGeometryInLayers(result.dualView?.contourSvg, POCKET_LAYER_IDS) ||
    hasSvgGeometryInLayers(result.svg, POCKET_LAYER_IDS);
  const hasScore =
    hasSvgGeometryInLayers(result.dualView?.centerlineSvg, SCORE_LAYER_IDS) ||
    hasSvgGeometryInLayers(result.centerlineSvg, SCORE_LAYER_IDS) ||
    hasSvgGeometryInLayers(result.svg, SCORE_LAYER_IDS);

  const hasContour =
    Boolean(result.dualView?.available) ||
    Boolean(result.contourSvg) ||
    result.resolvedMode !== 'cad_centerline';

  return [
    { id: 'active', label: activeLabel, available: true },
    { id: 'centerline_only', label: 'Centerline View Only', available: true },
    { id: 'contour_only', label: 'Contour View Only', available: hasContour },
    { id: 'outer_only', label: 'Outer Perimeter Only', available: hasOuter },
    { id: 'pockets_only', label: 'Inner Pockets Only', available: hasPockets },
    { id: 'score_only', label: 'Score / Etch Only', available: hasScore },
  ];
}

export function resolveExportViewPayload(params: {
  exportView: ExportViewId;
  dualViewMode: DualViewMode;
  result: CncVectorResult;
  getFallbackCenterlineSvg?: () => string | null;
  getFallbackContourSvg?: () => string | null;
}): ResolvedExportPayload {
  const { exportView, dualViewMode, result, getFallbackCenterlineSvg, getFallbackContourSvg } = params;

  const activeBaseSvg =
    result.dualView?.available && dualViewMode === 'centerline'
      ? result.dualView.centerlineSvg
      : result.dualView?.available && dualViewMode === 'contour'
        ? result.dualView.contourSvg
        : result.svg;

  if (exportView === 'active') {
    const suffix =
      result.dualView?.available && dualViewMode !== 'split'
        ? dualViewMode
        : result.dualView?.available
          ? result.dualView.defaultView
          : '';
    return {
      svg: activeBaseSvg,
      suffix,
      label: 'Active View',
    };
  }

  if (exportView === 'centerline_only') {
    const clSvg =
      result.dualView?.centerlineSvg ??
      result.centerlineSvg ??
      (result.resolvedMode === 'cad_centerline' ? result.svg : getFallbackCenterlineSvg?.()) ??
      result.svg;
    return {
      svg: clSvg,
      suffix: 'centerline',
      label: 'Centerline View Only',
    };
  }

  if (exportView === 'contour_only') {
    const ctSvg =
      result.dualView?.contourSvg ??
      result.contourSvg ??
      (result.resolvedMode === 'cad_centerline' ? getFallbackContourSvg?.() : null) ??
      filterCncSvgLayers(result.svg, [...OUTER_LAYER_IDS, ...POCKET_LAYER_IDS]);
    return {
      svg: ctSvg,
      suffix: 'contour',
      label: 'Contour View Only',
    };
  }

  if (exportView === 'outer_only') {
    const sourceSvg = hasSvgGeometryInLayers(activeBaseSvg, OUTER_LAYER_IDS)
      ? activeBaseSvg
      : result.svg;
    return {
      svg: filterCncSvgLayers(sourceSvg, OUTER_LAYER_IDS),
      suffix: 'outer-perimeter',
      label: 'Outer Perimeter Only',
    };
  }

  if (exportView === 'pockets_only') {
    const sourceSvg = hasSvgGeometryInLayers(activeBaseSvg, POCKET_LAYER_IDS)
      ? activeBaseSvg
      : hasSvgGeometryInLayers(result.dualView?.contourSvg, POCKET_LAYER_IDS)
        ? result.dualView!.contourSvg
        : result.svg;
    return {
      svg: filterCncSvgLayers(sourceSvg, POCKET_LAYER_IDS),
      suffix: 'inner-pockets',
      label: 'Inner Pockets Only',
    };
  }

  const scoreSourceSvg = hasSvgGeometryInLayers(activeBaseSvg, SCORE_LAYER_IDS)
    ? activeBaseSvg
    : hasSvgGeometryInLayers(result.dualView?.centerlineSvg, SCORE_LAYER_IDS)
      ? result.dualView!.centerlineSvg
      : result.centerlineSvg && hasSvgGeometryInLayers(result.centerlineSvg, SCORE_LAYER_IDS)
        ? result.centerlineSvg
        : result.svg;

  return {
    svg: filterCncSvgLayers(scoreSourceSvg, SCORE_LAYER_IDS),
    suffix: 'score',
    label: 'Score / Etch Only',
  };
}

export function buildExportFilename(
  baseName: string,
  targetWidthMm: number,
  suffix: string,
  ext: 'svg' | 'dxf',
): string {
  const safeBase = baseName.trim() || 'cnc-part';
  const viewPart = suffix ? `-${suffix}` : '';
  return `${safeBase}-${targetWidthMm}mm${viewPart}.${ext}`;
}
