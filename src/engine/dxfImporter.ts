import { CncLayerName, Point } from './types';
import {
  buildCircularArcSegment,
  buildContourFromPoints,
  buildVectorDocument,
  CircleEntity,
  computePrimitiveBoundsMm,
  ContourEntity,
  ContourSegment,
  EllipseEntity,
  GeometryEntity,
  GroupEntity,
  identityMatrix,
  InstanceEntity,
  layerToOperationType,
  LineEntity,
  Matrix2D,
  MotifDefinition,
  MotifInstanceRef,
  multiplyMatrices,
  PrimitiveGeometryEntity,
  rotationMatrix,
  scaleMatrix,
  transformPrimitiveEntity,
  translationMatrix,
  VectorDocument,
} from './vectorDocument';

interface DxfPair {
  code: number;
  value: string;
}

interface RawInsert {
  blockName: string;
  x: number;
  y: number;
  scaleX: number;
  scaleY: number;
  rotationDeg: number;
  layerName: string;
}

function insunitsToMmFactor(insunits: number | null, measurement: number | null): {
  factor: number;
  unitLabel: string;
} {
  switch (insunits) {
    case 1:
      return { factor: 25.4, unitLabel: 'in' };
    case 2:
      return { factor: 304.8, unitLabel: 'ft' };
    case 4:
      return { factor: 1, unitLabel: 'mm' };
    case 5:
      return { factor: 10, unitLabel: 'cm' };
    case 6:
      return { factor: 1000, unitLabel: 'm' };
    case 10:
      return { factor: 914.4, unitLabel: 'yd' };
    default:
      if (measurement === 0) return { factor: 25.4, unitLabel: 'in' };
      return { factor: 1, unitLabel: 'mm' };
  }
}

function classifyDxfLayerName(name: string): CncLayerName | 'auto' {
  const low = name.trim().toLowerCase();
  if (!low || low === '0' || low === 'default' || low === 'defpoints') return 'auto';
  if (/^(outer|perimeter|profile|outline|cut_outer|exterior|border)/.test(low)) {
    return 'outer_perimeter';
  }
  if (/^(inner|hole|pocket|slot|cut_inner|interior|pierce)/.test(low)) {
    return 'inner_pockets';
  }
  if (/^(score|etch|engrave|center|fold|bend|mark|scribe|dash)/.test(low)) {
    return 'centerlines_score';
  }
  return 'auto';
}

function sampleBSplinePoints(controlPts: Point[], degree: number, knots: number[]): Point[] {
  const n = controlPts.length - 1;
  if (n < 1) return controlPts;
  const p = Math.max(1, Math.min(degree, n));
  let uKnots = knots;
  if (uKnots.length !== n + p + 2) {
    uKnots = [];
    const total = n + p + 2;
    for (let i = 0; i < total; i++) {
      if (i <= p) uKnots.push(0);
      else if (i >= total - p - 1) uKnots.push(1);
      else uKnots.push((i - p) / (total - 2 * p - 1));
    }
  }
  const uMin = uKnots[p];
  const uMax = uKnots[n + 1];
  if (!(uMax > uMin)) return controlPts;

  const evalBasis = (u: number): Point => {
    // Cox-de Boor
    const N = new Array<number>(n + 1).fill(0);
    if (Math.abs(u - uMax) < 1e-9) {
      return controlPts[n];
    }
    for (let i = 0; i <= n; i++) {
      if (u >= uKnots[i] && u < uKnots[i + 1]) N[i] = 1;
    }
    for (let k = 1; k <= p; k++) {
      for (let i = 0; i <= n - k; i++) {
        const d1 = uKnots[i + k] - uKnots[i];
        const d2 = uKnots[i + k + 1] - uKnots[i + 1];
        const t1 = d1 > 1e-9 ? ((u - uKnots[i]) / d1) * N[i] : 0;
        const t2 = d2 > 1e-9 ? ((uKnots[i + k + 1] - u) / d2) * N[i + 1] : 0;
        N[i] = t1 + t2;
      }
    }
    let x = 0;
    let y = 0;
    for (let i = 0; i <= n; i++) {
      x += N[i] * controlPts[i].x;
      y += N[i] * controlPts[i].y;
    }
    return { x, y };
  };

  const steps = Math.max(12, Math.min(96, controlPts.length * 6));
  const out: Point[] = [controlPts[0]];
  for (let s = 1; s < steps; s++) {
    const u = uMin + ((uMax - uMin) * s) / steps;
    out.push(evalBasis(u));
  }
  out.push(controlPts[controlPts.length - 1]);
  return out;
}

function buildBulgeSegment(p1: Point, p2: Point, bulge: number): ContourSegment {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const chord = Math.hypot(dx, dy);
  if (chord < 1e-6 || Math.abs(bulge) < 1e-5) {
    return { kind: 'line', from: p1, to: p2 };
  }
  const theta = 4 * Math.atan(Math.abs(bulge));
  const sinHalf = Math.sin(theta * 0.5);
  if (sinHalf < 1e-6) {
    return { kind: 'line', from: p1, to: p2 };
  }
  const r = chord / (2 * sinHalf);
  const mx = (p1.x + p2.x) * 0.5;
  const my = (p1.y + p2.y) * 0.5;
  const ux = dx / chord;
  const uy = dy / chord;
  // In SVG Y-down (flipped from CAD Y-up), positive CAD bulge curves CCW in CAD -> center offset along (uy, -ux)
  const h = ((1 - bulge * bulge) / (2 * bulge)) * (chord * 0.5);
  const cx = mx + h * uy;
  const cy = my - h * ux;
  return buildCircularArcSegment({
    from: p1,
    to: p2,
    cx,
    cy,
    r,
    largeArc: Math.abs(bulge) > 1,
    sweep: bulge < 0,
  });
}

function parseDxfPairs(text: string): DxfPair[] {
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const pairs: DxfPair[] = [];
  for (let i = 0; i + 1 < lines.length; i += 2) {
    const code = parseInt(lines[i].trim(), 10);
    if (!Number.isFinite(code)) continue;
    pairs.push({ code, value: lines[i + 1].trim() });
  }
  return pairs;
}

export function importDxfToVectorDocument(
  dxfText: string,
  options: { marginMm?: number } = {},
): VectorDocument {
  const pairs = parseDxfPairs(dxfText);
  const marginMm = Math.max(0, options.marginMm ?? 5);

  let insunits: number | null = null;
  let measurement: number | null = null;

  let section = '';
  let i = 0;
  while (i < pairs.length) {
    const p = pairs[i];
    if (p.code === 0 && p.value === 'SECTION') {
      section = pairs[i + 1]?.value.toUpperCase() ?? '';
      i += 2;
      continue;
    }
    if (p.code === 0 && p.value === 'ENDSEC') {
      section = '';
      i += 1;
      continue;
    }
    if (section === 'HEADER' && p.code === 9) {
      const varName = p.value.toUpperCase();
      if (varName === '$INSUNITS' && pairs[i + 1]?.code === 70) {
        insunits = parseInt(pairs[i + 1].value, 10);
      } else if (varName === '$MEASUREMENT' && pairs[i + 1]?.code === 70) {
        measurement = parseInt(pairs[i + 1].value, 10);
      }
    }
    i++;
  }

  const { factor: unitScale, unitLabel } = insunitsToMmFactor(insunits, measurement);

  let seq = 1;
  const genId = (prefix: string) => `${prefix}-${seq++}`;

  const parseEntitiesBlock = (
    startIdx: number,
    stopOnEndblk: boolean,
  ): {
    nextIdx: number;
    primitives: PrimitiveGeometryEntity[];
    inserts: RawInsert[];
    rawLayers: Map<string, string>;
  } => {
    const primitives: PrimitiveGeometryEntity[] = [];
    const inserts: RawInsert[] = [];
    const rawLayers = new Map<string, string>();
    let idx = startIdx;

    const readEntityChunk = (): { kind: string; items: DxfPair[] } | null => {
      while (idx < pairs.length && pairs[idx].code !== 0) idx++;
      if (idx >= pairs.length) return null;
      const kind = pairs[idx].value.toUpperCase();
      if (kind === 'ENDSEC' || (stopOnEndblk && kind === 'ENDBLK')) {
        return null;
      }
      idx++;
      const items: DxfPair[] = [];
      while (idx < pairs.length && pairs[idx].code !== 0) {
        items.push(pairs[idx]);
        idx++;
      }
      return { kind, items };
    };

    const resolveEntLayer = (layerStr: string, defaultLayer: CncLayerName): CncLayerName => {
      const cls = classifyDxfLayerName(layerStr);
      return cls === 'auto' ? defaultLayer : cls;
    };

    while (idx < pairs.length) {
      const ent = readEntityChunk();
      if (!ent) break;
      const { kind, items } = ent;
      const layerRaw = items.find((it) => it.code === 8)?.value ?? '0';

      if (kind === 'INSERT') {
        const blockName = items.find((it) => it.code === 2)?.value ?? '';
        const x = (parseFloat(items.find((it) => it.code === 10)?.value ?? '0') || 0) * unitScale;
        const y = -(parseFloat(items.find((it) => it.code === 20)?.value ?? '0') || 0) * unitScale;
        const sx = parseFloat(items.find((it) => it.code === 41)?.value ?? '1') || 1;
        const sy = parseFloat(items.find((it) => it.code === 42)?.value ?? '1') || 1;
        const rot = parseFloat(items.find((it) => it.code === 50)?.value ?? '0') || 0;
        if (blockName) {
          inserts.push({ blockName, x, y, scaleX: sx, scaleY: sy, rotationDeg: rot, layerName: layerRaw });
        }
        continue;
      }

      if (kind === 'LINE') {
        const x1 = (parseFloat(items.find((it) => it.code === 10)?.value ?? '0') || 0) * unitScale;
        const y1 = -(parseFloat(items.find((it) => it.code === 20)?.value ?? '0') || 0) * unitScale;
        const x2 = (parseFloat(items.find((it) => it.code === 11)?.value ?? '0') || 0) * unitScale;
        const y2 = -(parseFloat(items.find((it) => it.code === 21)?.value ?? '0') || 0) * unitScale;
        if (Math.hypot(x2 - x1, y2 - y1) > 1e-6) {
          const layer = resolveEntLayer(layerRaw, 'centerlines_score');
          const id = genId('dxf-ln');
          rawLayers.set(id, layerRaw);
          const line: LineEntity = {
            id,
            kind: 'line',
            layer,
            from: { x: x1, y: y1 },
            to: { x: x2, y: y2 },
            semantic: { role: 'score' },
            manufacturing: {
              layer,
              operationType: layerToOperationType(layer),
              kerfSide: 'center',
            },
          };
          primitives.push(line);
        }
        continue;
      }

      if (kind === 'CIRCLE') {
        const cx = (parseFloat(items.find((it) => it.code === 10)?.value ?? '0') || 0) * unitScale;
        const cy = -(parseFloat(items.find((it) => it.code === 20)?.value ?? '0') || 0) * unitScale;
        const r = Math.abs(parseFloat(items.find((it) => it.code === 40)?.value ?? '0') || 0) * unitScale;
        if (r > 1e-5) {
          const layer = resolveEntLayer(layerRaw, 'inner_pockets');
          const id = genId('dxf-cir');
          rawLayers.set(id, layerRaw);
          const cir: CircleEntity = {
            id,
            kind: 'circle',
            layer,
            cx,
            cy,
            r,
            semantic: { role: layer === 'outer_perimeter' ? 'outer_boundary' : 'hole' },
            manufacturing: {
              layer,
              operationType: layerToOperationType(layer),
              kerfSide: layer === 'outer_perimeter' ? 'outside' : 'inside',
            },
          };
          primitives.push(cir);
        }
        continue;
      }

      if (kind === 'ARC') {
        const cx = (parseFloat(items.find((it) => it.code === 10)?.value ?? '0') || 0) * unitScale;
        const cy = -(parseFloat(items.find((it) => it.code === 20)?.value ?? '0') || 0) * unitScale;
        const r = Math.abs(parseFloat(items.find((it) => it.code === 40)?.value ?? '0') || 0) * unitScale;
        const startDeg = parseFloat(items.find((it) => it.code === 50)?.value ?? '0') || 0;
        const endDeg = parseFloat(items.find((it) => it.code === 51)?.value ?? '0') || 0;
        if (r > 1e-5) {
          const a0 = (startDeg * Math.PI) / 180;
          const a1 = (endDeg * Math.PI) / 180;
          let sweepDeg = ((endDeg - startDeg) % 360 + 360) % 360;
          if (sweepDeg < 1e-4) sweepDeg = 360;
          const from: Point = { x: cx + r * Math.cos(a0), y: cy - r * Math.sin(a0) };
          const to: Point = { x: cx + r * Math.cos(a1), y: cy - r * Math.sin(a1) };
          const seg = buildCircularArcSegment({
            from,
            to,
            cx,
            cy,
            r,
            largeArc: sweepDeg > 180,
            sweep: false,
          });
          const layer = resolveEntLayer(layerRaw, 'centerlines_score');
          const id = genId('dxf-arc');
          rawLayers.set(id, layerRaw);
          primitives.push({
            id,
            kind: 'circular_arc',
            layer,
            from: seg.from,
            to: seg.to,
            cx: seg.cx,
            cy: seg.cy,
            r: seg.r,
            largeArc: seg.largeArc,
            sweep: seg.sweep,
            startAngleRad: seg.startAngleRad,
            endAngleRad: seg.endAngleRad,
            semantic: { role: 'score' },
            manufacturing: {
              layer,
              operationType: layerToOperationType(layer),
              kerfSide: 'center',
            },
          });
        }
        continue;
      }

      if (kind === 'ELLIPSE') {
        const cx = (parseFloat(items.find((it) => it.code === 10)?.value ?? '0') || 0) * unitScale;
        const cy = -(parseFloat(items.find((it) => it.code === 20)?.value ?? '0') || 0) * unitScale;
        const mx = (parseFloat(items.find((it) => it.code === 11)?.value ?? '1') || 1) * unitScale;
        const my = -(parseFloat(items.find((it) => it.code === 21)?.value ?? '0') || 0) * unitScale;
        const ratio = Math.abs(parseFloat(items.find((it) => it.code === 40)?.value ?? '1') || 1);
        const rx = Math.hypot(mx, my);
        const ry = rx * ratio;
        if (rx > 1e-5 && ry > 1e-5) {
          const layer = resolveEntLayer(layerRaw, 'inner_pockets');
          const id = genId('dxf-ell');
          rawLayers.set(id, layerRaw);
          const ell: EllipseEntity = {
            id,
            kind: 'ellipse',
            layer,
            cx,
            cy,
            rx,
            ry,
            rotationRad: Math.atan2(my, mx),
            semantic: { role: layer === 'outer_perimeter' ? 'outer_boundary' : 'inner_pocket' },
            manufacturing: {
              layer,
              operationType: layerToOperationType(layer),
              kerfSide: layer === 'outer_perimeter' ? 'outside' : 'inside',
            },
          };
          primitives.push(ell);
        }
        continue;
      }

      if (kind === 'LWPOLYLINE') {
        const flags = parseInt(items.find((it) => it.code === 70)?.value ?? '0', 10) || 0;
        const closed = (flags & 1) === 1;
        const verts: Array<{ x: number; y: number; bulge: number }> = [];
        let cur: { x?: number; y?: number; bulge: number } = { bulge: 0 };
        for (const it of items) {
          if (it.code === 10) {
            if (cur.x !== undefined && cur.y !== undefined) {
              verts.push({ x: cur.x, y: cur.y, bulge: cur.bulge });
              cur = { bulge: 0 };
            }
            cur.x = (parseFloat(it.value) || 0) * unitScale;
          } else if (it.code === 20) {
            cur.y = -(parseFloat(it.value) || 0) * unitScale;
          } else if (it.code === 42) {
            cur.bulge = parseFloat(it.value) || 0;
          }
        }
        if (cur.x !== undefined && cur.y !== undefined) {
          verts.push({ x: cur.x, y: cur.y, bulge: cur.bulge });
        }
        if (verts.length >= 2) {
          const segs: ContourSegment[] = [];
          const count = closed ? verts.length : verts.length - 1;
          for (let v = 0; v < count; v++) {
            const a = verts[v];
            const b = verts[(v + 1) % verts.length];
            if (Math.hypot(b.x - a.x, b.y - a.y) < 1e-6) continue;
            segs.push(buildBulgeSegment({ x: a.x, y: a.y }, { x: b.x, y: b.y }, a.bulge));
          }
          if (segs.length > 0) {
            const layer = resolveEntLayer(layerRaw, closed ? 'outer_perimeter' : 'centerlines_score');
            const id = genId('dxf-lw');
            rawLayers.set(id, layerRaw);
            const cnt: ContourEntity = {
              id,
              kind: 'contour',
              layer,
              closed,
              segments: segs,
              semantic: { role: closed ? 'outer_boundary' : 'score' },
              manufacturing: {
                layer,
                operationType: layerToOperationType(layer),
                kerfSide: layer === 'outer_perimeter' ? 'outside' : layer === 'inner_pockets' ? 'inside' : 'center',
              },
            };
            primitives.push(cnt);
          }
        }
        continue;
      }

      if (kind === 'POLYLINE') {
        const flags = parseInt(items.find((it) => it.code === 70)?.value ?? '0', 10) || 0;
        const closed = (flags & 1) === 1;
        const verts: Array<{ x: number; y: number; bulge: number }> = [];
        while (idx < pairs.length) {
          const sub = readEntityChunk();
          if (!sub || sub.kind === 'SEQEND') break;
          if (sub.kind === 'VERTEX') {
            const vx = (parseFloat(sub.items.find((it) => it.code === 10)?.value ?? '0') || 0) * unitScale;
            const vy = -(parseFloat(sub.items.find((it) => it.code === 20)?.value ?? '0') || 0) * unitScale;
            const vb = parseFloat(sub.items.find((it) => it.code === 42)?.value ?? '0') || 0;
            verts.push({ x: vx, y: vy, bulge: vb });
          }
        }
        if (verts.length >= 2) {
          const segs: ContourSegment[] = [];
          const count = closed ? verts.length : verts.length - 1;
          for (let v = 0; v < count; v++) {
            const a = verts[v];
            const b = verts[(v + 1) % verts.length];
            if (Math.hypot(b.x - a.x, b.y - a.y) < 1e-6) continue;
            segs.push(buildBulgeSegment({ x: a.x, y: a.y }, { x: b.x, y: b.y }, a.bulge));
          }
          if (segs.length > 0) {
            const layer = resolveEntLayer(layerRaw, closed ? 'outer_perimeter' : 'centerlines_score');
            const id = genId('dxf-pl');
            rawLayers.set(id, layerRaw);
            primitives.push({
              id,
              kind: 'contour',
              layer,
              closed,
              segments: segs,
              semantic: { role: closed ? 'outer_boundary' : 'score' },
              manufacturing: {
                layer,
                operationType: layerToOperationType(layer),
                kerfSide: layer === 'outer_perimeter' ? 'outside' : layer === 'inner_pockets' ? 'inside' : 'center',
              },
            });
          }
        }
        continue;
      }

      if (kind === 'SPLINE') {
        const flags = parseInt(items.find((it) => it.code === 70)?.value ?? '0', 10) || 0;
        const closed = (flags & 1) === 1;
        const degree = parseInt(items.find((it) => it.code === 71)?.value ?? '3', 10) || 3;
        const knots = items.filter((it) => it.code === 40).map((it) => parseFloat(it.value) || 0);
        const xs = items.filter((it) => it.code === 10).map((it) => (parseFloat(it.value) || 0) * unitScale);
        const ys = items.filter((it) => it.code === 20).map((it) => -(parseFloat(it.value) || 0) * unitScale);
        const ctrl: Point[] = [];
        for (let k = 0; k < Math.min(xs.length, ys.length); k++) {
          ctrl.push({ x: xs[k], y: ys[k] });
        }
        if (ctrl.length >= 2) {
          const pts = sampleBSplinePoints(ctrl, degree, knots);
          const layer = resolveEntLayer(layerRaw, closed ? 'outer_perimeter' : 'centerlines_score');
          const id = genId('dxf-spl');
          rawLayers.set(id, layerRaw);
          const cnt = buildContourFromPoints({
            id,
            pts,
            closed,
            layer,
            manufacturing: {
              layer,
              operationType: layerToOperationType(layer),
              kerfSide: layer === 'outer_perimeter' ? 'outside' : layer === 'inner_pockets' ? 'inside' : 'center',
            },
          });
          if (cnt) primitives.push(cnt);
        }
      }
    }

    return { nextIdx: idx, primitives, inserts, rawLayers };
  };

  interface BlockDef {
    name: string;
    baseX: number;
    baseY: number;
    primitives: PrimitiveGeometryEntity[];
  }
  const blocks = new Map<string, BlockDef>();
  let mainPrimitives: PrimitiveGeometryEntity[] = [];
  let mainInserts: RawInsert[] = [];
  let mainRawLayers = new Map<string, string>();

  section = '';
  i = 0;
  while (i < pairs.length) {
    const p = pairs[i];
    if (p.code === 0 && p.value === 'SECTION') {
      section = pairs[i + 1]?.value.toUpperCase() ?? '';
      i += 2;
      continue;
    }
    if (p.code === 0 && p.value === 'ENDSEC') {
      section = '';
      i++;
      continue;
    }
    if (section === 'BLOCKS' && p.code === 0 && p.value.toUpperCase() === 'BLOCK') {
      i++;
      let name = '';
      let baseX = 0;
      let baseY = 0;
      while (i < pairs.length && pairs[i].code !== 0) {
        if (pairs[i].code === 2) name = pairs[i].value;
        else if (pairs[i].code === 10) baseX = (parseFloat(pairs[i].value) || 0) * unitScale;
        else if (pairs[i].code === 20) baseY = -(parseFloat(pairs[i].value) || 0) * unitScale;
        i++;
      }
      const res = parseEntitiesBlock(i, true);
      i = res.nextIdx;
      if (name && !name.startsWith('*Model_Space') && !name.startsWith('*Paper_Space') && res.primitives.length > 0) {
        blocks.set(name, { name, baseX, baseY, primitives: res.primitives });
      }
      continue;
    }
    if (section === 'ENTITIES') {
      const res = parseEntitiesBlock(i, false);
      mainPrimitives = res.primitives;
      mainInserts = res.inserts;
      mainRawLayers = res.rawLayers;
      i = res.nextIdx;
      continue;
    }
    i++;
  }

  // Build MotifDefinitions & InstanceEntities for referenced BLOCKs
  const protoEntities: GeometryEntity[] = [];
  const instanceEntities: InstanceEntity[] = [];
  const motifDefinitions: MotifDefinition[] = [];
  const motifInstances: MotifInstanceRef[] = [];
  const compiledBlocks = new Map<string, { protoId: string; layer: CncLayerName }>();

  for (const ins of mainInserts) {
    const blk = blocks.get(ins.blockName);
    if (!blk || blk.primitives.length === 0) continue;
    let entry = compiledBlocks.get(ins.blockName);
    if (!entry) {
      const protoId = `dxf-blk-${ins.blockName.replace(/[^a-zA-Z0-9_-]/g, '_')}`;
      const shiftToOrigin = translationMatrix(-blk.baseX, -blk.baseY);
      const localPrims = blk.primitives.map((pr, k) => {
        const shifted = transformPrimitiveEntity(pr, shiftToOrigin, `${protoId}-p${k + 1}`);
        shifted.parentId = blk.primitives.length === 1 ? '__proto__' : protoId;
        return shifted;
      });
      const defLayer = localPrims[0].layer;
      if (localPrims.length === 1) {
        localPrims[0].id = protoId;
        localPrims[0].parentId = '__proto__';
        protoEntities.push(localPrims[0]);
      } else {
        for (const lp of localPrims) protoEntities.push(lp);
        const grp: GroupEntity = {
          id: protoId,
          kind: 'group',
          name: ins.blockName,
          layer: defLayer,
          parentId: '__proto__',
          transform: identityMatrix(),
          childIds: localPrims.map((p) => p.id),
          semantic: { role: 'motif_master' },
          manufacturing: {
            layer: defLayer,
            operationType: layerToOperationType(defLayer),
          },
        };
        protoEntities.push(grp);
      }
      motifDefinitions.push({
        id: protoId,
        name: ins.blockName,
        layer: defLayer,
        origin: { x: 0, y: 0 },
        widthMm: 0,
        heightMm: 0,
        entities: localPrims,
      });
      entry = { protoId, layer: defLayer };
      compiledBlocks.set(ins.blockName, entry);
    }

    const mat: Matrix2D = multiplyMatrices(
      translationMatrix(ins.x, ins.y),
      multiplyMatrices(
        rotationMatrix((-ins.rotationDeg * Math.PI) / 180),
        scaleMatrix(ins.scaleX, ins.scaleY),
      ),
    );
    const layer =
      classifyDxfLayerName(ins.layerName) === 'auto'
        ? entry.layer
        : (classifyDxfLayerName(ins.layerName) as CncLayerName);
    const instId = genId('dxf-inst');
    instanceEntities.push({
      id: instId,
      kind: 'instance',
      layer,
      sourceId: entry.protoId,
      transform: mat,
      mirrored: ins.scaleX * ins.scaleY < 0,
      semantic: { role: 'motif_instance' },
      manufacturing: {
        layer,
        operationType: layerToOperationType(layer),
      },
    });
    motifInstances.push({
      id: instId,
      motifId: entry.protoId,
      layer,
      transform: {
        x: ins.x,
        y: ins.y,
        scaleX: Math.abs(ins.scaleX),
        scaleY: Math.abs(ins.scaleY),
        rotationDeg: -ins.rotationDeg,
        mirrorX: ins.scaleX < 0,
        mirrorY: ins.scaleY < 0,
      },
    });
  }

  // Auto-classify ambiguous closed primitives on generic Layer "0" by nesting/area
  const hasExplicitOuter = mainPrimitives.some(
    (p) => classifyDxfLayerName(mainRawLayers.get(p.id) ?? '0') === 'outer_perimeter',
  );
  if (!hasExplicitOuter) {
    const closedItems = mainPrimitives
      .filter((p) => p.kind === 'circle' || p.kind === 'ellipse' || (p.kind === 'contour' && p.closed))
      .map((p) => ({ ent: p, b: computePrimitiveBoundsMm(p) }))
      .sort((a, b) => b.b.areaApprox - a.b.areaApprox);
    if (closedItems.length > 0) {
      const topOuter = closedItems[0];
      topOuter.ent.layer = 'outer_perimeter';
      topOuter.ent.manufacturing = {
        ...topOuter.ent.manufacturing,
        layer: 'outer_perimeter',
        operationType: 'cut_outer',
        kerfSide: 'outside',
      };
      for (let k = 1; k < closedItems.length; k++) {
        const item = closedItems[k];
        const insideTop =
          item.b.minX >= topOuter.b.minX - 0.1 &&
          item.b.maxX <= topOuter.b.maxX + 0.1 &&
          item.b.minY >= topOuter.b.minY - 0.1 &&
          item.b.maxY <= topOuter.b.maxY + 0.1;
        const nextLayer: CncLayerName = insideTop ? 'inner_pockets' : 'outer_perimeter';
        item.ent.layer = nextLayer;
        item.ent.manufacturing = {
          ...item.ent.manufacturing,
          layer: nextLayer,
          operationType: layerToOperationType(nextLayer),
          kerfSide: nextLayer === 'outer_perimeter' ? 'outside' : 'inside',
        };
      }
    }
  }

  // Compute global bounds across primitives + resolved instances
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const expandBox = (b: { minX: number; minY: number; maxX: number; maxY: number }) => {
    if (!Number.isFinite(b.minX)) return;
    minX = Math.min(minX, b.minX);
    minY = Math.min(minY, b.minY);
    maxX = Math.max(maxX, b.maxX);
    maxY = Math.max(maxY, b.maxY);
  };
  for (const pr of mainPrimitives) {
    expandBox(computePrimitiveBoundsMm(pr));
  }
  const protoLookup = new Map<string, GeometryEntity>(protoEntities.map((p) => [p.id, p]));
  for (const inst of instanceEntities) {
    const src = protoLookup.get(inst.sourceId);
    if (!src) continue;
    if (src.kind === 'group') {
      for (const cid of src.childIds) {
        const ce = protoLookup.get(cid);
        if (ce && ce.kind !== 'group' && ce.kind !== 'instance') {
          expandBox(computePrimitiveBoundsMm(transformPrimitiveEntity(ce, inst.transform)));
        }
      }
    } else if (src.kind !== 'instance') {
      expandBox(computePrimitiveBoundsMm(transformPrimitiveEntity(src, inst.transform)));
    }
  }

  if (!Number.isFinite(minX)) {
    minX = 0;
    minY = 0;
    maxX = 100;
    maxY = 100;
  }

  const dx = -minX + marginMm;
  const dy = -minY + marginMm;
  const shiftMat = translationMatrix(dx, dy);

  const shiftedMain = mainPrimitives.map((pr) => transformPrimitiveEntity(pr, shiftMat));
  const shiftedInsts = instanceEntities.map((inst) => ({
    ...inst,
    transform: [
      inst.transform[0],
      inst.transform[1],
      inst.transform[2],
      inst.transform[3],
      inst.transform[4] + dx,
      inst.transform[5] + dy,
    ] as Matrix2D,
  }));

  const widthMm = Math.max(10, Number((maxX - minX + marginMm * 2).toFixed(3)));
  const heightMm = Math.max(10, Number((maxY - minY + marginMm * 2).toFixed(3)));

  return buildVectorDocument({
    widthMm,
    heightMm,
    decimals: 3,
    entities: [...shiftedMain, ...protoEntities, ...shiftedInsts],
    motifDefinitions: motifDefinitions.length > 0 ? motifDefinitions : undefined,
    motifInstances: motifInstances.length > 0 ? motifInstances : undefined,
    metadata: {
      sourceKind: 'dxf_vector',
      originalUnits: unitLabel,
    },
  });
}
