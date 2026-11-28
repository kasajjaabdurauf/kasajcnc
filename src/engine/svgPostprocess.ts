import { CncCircle, CncLayerName, CncPath } from './types';

export function formatCoord(val: number, decimals = 3): string {
  const factor = 10 ** decimals;
  const rounded = Math.round(val * factor) / factor;
  if (Object.is(rounded, -0) || rounded === 0) return '0';
  return Number(rounded.toFixed(decimals)).toString();
}

const LAYER_COLORS: Record<string, string> = {
  outer_perimeter: '#FF0000',
  outer_profile: '#FF0000',
  inner_pockets: '#0000FF',
  holes: '#0000FF',
  centerlines_score: '#00AA00',
  centerlines: '#00AA00',
  features: '#00AA00',
};

function serializeLayer(
  layerId: CncLayerName,
  circles: CncCircle[],
  paths: CncPath[],
  decimals: number,
  isFilledContourLayer = false,
): string {
  let attrs: string;
  if (isFilledContourLayer) {
    const firstFill = paths[0]?.fill ?? '#000000';
    const singleFill = paths.length > 0 && paths.every((p) => p.fill === firstFill);
    attrs = singleFill
      ? `id="${layerId}" fill-rule="evenodd" fill="${firstFill}" stroke="none"`
      : `id="${layerId}" fill-rule="evenodd" stroke="none"`;
  } else {
    const stroke = LAYER_COLORS[layerId] ?? '#000000';
    attrs = `id="${layerId}" fill="none" stroke="${stroke}" stroke-width="0.1" stroke-linecap="round" stroke-linejoin="round"`;
  }

  if (circles.length === 0 && paths.length === 0) {
    return `  <g ${attrs} />`;
  }
  const lines: string[] = [`  <g ${attrs}>`];
  for (const c of circles) {
    const dashAttr = c.dashed ? ' stroke-dasharray="2.5 1.5"' : '';
    lines.push(
      `    <circle cx="${formatCoord(c.cx, decimals)}" cy="${formatCoord(c.cy, decimals)}" r="${formatCoord(c.r, decimals)}"${dashAttr} />`,
    );
  }
  for (const p of paths) {
    if (p.fill && p.fill !== 'none') {
      const rule = p.fillRule ? ` fill-rule="${p.fillRule}"` : '';
      const stroke = p.stroke ?? 'none';
      lines.push(`    <path${rule} fill="${p.fill}" stroke="${stroke}" d="${p.d}" />`);
    } else {
      const dashAttr = p.dashed ? ' stroke-dasharray="2.5 1.5"' : '';
      lines.push(`    <path${dashAttr} d="${p.d}" />`);
    }
  }
  lines.push('  </g>');
  return lines.join('\n');
}

export function serializeCncSvg(params: {
  widthMm: number;
  heightMm: number;
  outerCircles: CncCircle[];
  outerPaths: CncPath[];
  pocketCircles: CncCircle[];
  pocketPaths: CncPath[];
  centerlinePaths: CncPath[];
  decimals?: number;
}): string {
  const decimals = params.decimals ?? 3;
  const wStr = formatCoord(params.widthMm, decimals);
  const hStr = formatCoord(params.heightMm, decimals);
  const isContourFilled =
    params.outerPaths.length > 0 &&
    params.outerPaths.every((p) => Boolean(p.fill && p.fill !== 'none'));

  const layers = [
    serializeLayer(
      'outer_perimeter',
      params.outerCircles,
      params.outerPaths,
      decimals,
      isContourFilled,
    ),
    serializeLayer('inner_pockets', params.pocketCircles, params.pocketPaths, decimals),
    serializeLayer('centerlines_score', [], params.centerlinePaths, decimals),
  ].join('\n');

  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${wStr} ${hStr}" width="${wStr}mm" height="${hStr}mm">`,
    layers,
    '</svg>',
    '',
  ].join('\n');
}
