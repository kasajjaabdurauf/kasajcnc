import { CncLayerName, Point, RasterBuffer } from './types';
import {
  applyMatrixToPoint,
  buildVectorDocument,
  CircleEntity,
  CompoundPathEntity,
  computePrimitiveBoundsMm,
  ContourEntity,
  ContourSegment,
  GeometryEntity,
  identityMatrix,
  layerToOperationType,
  Matrix2D,
  multiplyMatrices,
  PrimitiveGeometryEntity,
  VectorDocument,
} from './vectorDocument';

const PT_TO_MM = 25.4 / 72;

export type PdfAnalysisResult =
  | {
      kind: 'vector';
      document: VectorDocument;
      widthMm: number;
      heightMm: number;
      pageCount: number;
    }
  | {
      kind: 'raster_buffer';
      raster: RasterBuffer;
      widthMm: number;
      heightMm: number;
      pageCount: number;
    }
  | {
      kind: 'raster_encoded';
      bytes: Uint8Array;
      mimeType: string;
      width: number;
      height: number;
      widthMm: number;
      heightMm: number;
      pageCount: number;
    };

interface PdfObjRecord {
  num: number;
  gen: number;
  headerText: string;
  dictText: string;
  rawStream: Uint8Array | null;
}

function bytesToLatin1(bytes: Uint8Array): string {
  // Chunked conversion avoids call-stack limits on large PDFs
  const chunk = 32768;
  const parts: string[] = [];
  for (let i = 0; i < bytes.length; i += chunk) {
    const sub = bytes.subarray(i, Math.min(bytes.length, i + chunk));
    parts.push(String.fromCharCode(...sub));
  }
  return parts.join('');
}

async function inflateDeflateBytes(raw: Uint8Array): Promise<Uint8Array | null> {
  if (typeof DecompressionStream !== 'undefined') {
    for (const fmt of ['deflate', 'deflate-raw'] as const) {
      try {
        const ds = new DecompressionStream(fmt);
        const writer = ds.writable.getWriter();
        const copy = new Uint8Array(raw.byteLength);
        copy.set(raw);
        await writer.write(copy);
        await writer.close();
        const ab = await new Response(ds.readable).arrayBuffer();
        return new Uint8Array(ab);
      } catch {
        // try alternate deflate framing
      }
    }
    return null;
  }

  try {
    const modName = 'node:' + 'zlib';
    const zlib = (await import(/* @vite-ignore */ modName)) as {
      inflateSync: (buf: Uint8Array) => Uint8Array;
      inflateRawSync: (buf: Uint8Array) => Uint8Array;
    };
    try {
      return new Uint8Array(zlib.inflateSync(raw));
    } catch {
      return new Uint8Array(zlib.inflateRawSync(raw));
    }
  } catch {
    return null;
  }
}

function parsePdfObjects(bytes: Uint8Array): Map<number, PdfObjRecord> {
  const text = bytesToLatin1(bytes);
  const objects = new Map<number, PdfObjRecord>();
  const objRe = /(?:^|[\r\n])\s*(\d+)\s+(\d+)\s+obj\b/g;
  let m: RegExpExecArray | null;

  while ((m = objRe.exec(text)) !== null) {
    const objNum = parseInt(m[1], 10);
    const genNum = parseInt(m[2], 10);
    const bodyStart = m.index + m[0].length;
    const endObjIdx = text.indexOf('endobj', bodyStart);
    if (endObjIdx < 0) continue;

    const bodyText = text.slice(bodyStart, endObjIdx);
    const streamKwIdx = bodyText.search(/\bstream(?:\r\n|\n|\r)/);
    let dictText = bodyText;
    let rawStream: Uint8Array | null = null;

    if (streamKwIdx >= 0) {
      dictText = bodyText.slice(0, streamKwIdx);
      const absKw = bodyStart + streamKwIdx;
      let sStart = absKw + 6; // after "stream"
      if (text[sStart] === '\r' && text[sStart + 1] === '\n') sStart += 2;
      else if (text[sStart] === '\n' || text[sStart] === '\r') sStart += 1;

      const endStreamIdx = text.indexOf('endstream', sStart);
      if (endStreamIdx >= 0 && endStreamIdx <= endObjIdx) {
        let sEnd = endStreamIdx;
        if (sEnd > sStart && text[sEnd - 1] === '\n') sEnd--;
        if (sEnd > sStart && text[sEnd - 1] === '\r') sEnd--;
        rawStream = bytes.subarray(sStart, sEnd);
      }
    }

    objects.set(objNum, {
      num: objNum,
      gen: genNum,
      headerText: m[0],
      dictText,
      rawStream,
    });
    objRe.lastIndex = endObjIdx + 6;
  }

  return objects;
}

async function decodeObjStream(obj: PdfObjRecord): Promise<Uint8Array | null> {
  if (!obj.rawStream) return null;
  if (/\/Filter\b[\s\S]*\/FlateDecode\b/.test(obj.dictText) && !/\/DCTDecode\b/.test(obj.dictText)) {
    const inflated = await inflateDeflateBytes(obj.rawStream);
    return inflated ?? obj.rawStream;
  }
  return obj.rawStream;
}

function extractRefNum(text: string, keyPattern: RegExp): number | null {
  const m = text.match(keyPattern);
  if (!m) return null;
  const num = parseInt(m[1], 10);
  return Number.isFinite(num) ? num : null;
}

function parseMediaBox(text: string): [number, number, number, number] | null {
  const m =
    text.match(/\/CropBox\s*\[\s*([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s*\]/) ??
    text.match(/\/MediaBox\s*\[\s*([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s*\]/);
  if (!m) return null;
  const nums = [Number(m[1]), Number(m[2]), Number(m[3]), Number(m[4])];
  if (nums.some((n) => !Number.isFinite(n))) return null;
  if (nums[2] <= nums[0] || nums[3] <= nums[1]) return null;
  return [nums[0], nums[1], nums[2], nums[3]];
}

function resolveInheritedMediaBox(
  pageObj: PdfObjRecord,
  objects: Map<number, PdfObjRecord>,
): [number, number, number, number] {
  let cur: PdfObjRecord | undefined = pageObj;
  let guard = 0;
  while (cur && guard < 12) {
    const box = parseMediaBox(cur.dictText);
    if (box) return box;
    const parentNum = extractRefNum(cur.dictText, /\/Parent\s+(\d+)\s+\d+\s+R/);
    cur = parentNum ? objects.get(parentNum) : undefined;
    guard++;
  }
  return [0, 0, 612, 792];
}

function extractRefList(text: string, key: string): number[] {
  const arrMatch = text.match(new RegExp(`\\/${key}\\s*\\[([^\\]]+)\\]`));
  if (arrMatch) {
    const refs: number[] = [];
    const rRe = /(\d+)\s+\d+\s+R/g;
    let m: RegExpExecArray | null;
    while ((m = rRe.exec(arrMatch[1])) !== null) {
      refs.push(parseInt(m[1], 10));
    }
    return refs;
  }
  const single = extractRefNum(text, new RegExp(`\\/${key}\\s+(\\d+)\\s+\\d+\\s+R`));
  return single !== null ? [single] : [];
}

function extractXObjectMap(
  pageObj: PdfObjRecord,
  objects: Map<number, PdfObjRecord>,
): Map<string, number> {
  const map = new Map<string, number>();
  const scanDict = (dict: string) => {
    const xoMatch = dict.match(/\/XObject\s*<<([\s\S]*?)>>/);
    if (xoMatch) {
      const pairRe = /\/([^\s/[\]<>()]+)\s+(\d+)\s+\d+\s+R/g;
      let m: RegExpExecArray | null;
      while ((m = pairRe.exec(xoMatch[1])) !== null) {
        map.set(m[1], parseInt(m[2], 10));
      }
    }
  };
  scanDict(pageObj.dictText);
  const resRef = extractRefNum(pageObj.dictText, /\/Resources\s+(\d+)\s+\d+\s+R/);
  if (resRef !== null) {
    const resObj = objects.get(resRef);
    if (resObj) {
      scanDict(resObj.dictText);
      const xoRef = extractRefNum(resObj.dictText, /\/XObject\s+(\d+)\s+\d+\s+R/);
      if (xoRef !== null && objects.get(xoRef)) {
        const pairRe = /\/([^\s/[\]<>()]+)\s+(\d+)\s+\d+\s+R/g;
        let m: RegExpExecArray | null;
        while ((m = pairRe.exec(objects.get(xoRef)!.dictText)) !== null) {
          map.set(m[1], parseInt(m[2], 10));
        }
      }
    }
  }
  const xoDirectRef = extractRefNum(pageObj.dictText, /\/XObject\s+(\d+)\s+\d+\s+R/);
  if (xoDirectRef !== null && objects.get(xoDirectRef)) {
    const pairRe = /\/([^\s/[\]<>()]+)\s+(\d+)\s+\d+\s+R/g;
    let m: RegExpExecArray | null;
    while ((m = pairRe.exec(objects.get(xoDirectRef)!.dictText)) !== null) {
      map.set(m[1], parseInt(m[2], 10));
    }
  }
  return map;
}

type PdfToken =
  | { kind: 'num'; val: number }
  | { kind: 'name'; val: string }
  | { kind: 'op'; val: string }
  | { kind: 'other'; val: string };

function tokenizePdfStream(streamText: string): PdfToken[] {
  const tokens: PdfToken[] = [];
  let i = 0;
  const n = streamText.length;
  const isDelim = (ch: string) =>
    ch === ' ' ||
    ch === '\t' ||
    ch === '\r' ||
    ch === '\n' ||
    ch === '\f' ||
    ch === '\0' ||
    ch === '(' ||
    ch === ')' ||
    ch === '<' ||
    ch === '>' ||
    ch === '[' ||
    ch === ']' ||
    ch === '/' ||
    ch === '%';

  while (i < n) {
    const ch = streamText[i];
    if (ch <= ' ') {
      i++;
      continue;
    }
    if (ch === '%') {
      while (i < n && streamText[i] !== '\n' && streamText[i] !== '\r') i++;
      continue;
    }
    if (ch === '(') {
      let depth = 1;
      i++;
      while (i < n && depth > 0) {
        if (streamText[i] === '\\') {
          i += 2;
          continue;
        }
        if (streamText[i] === '(') depth++;
        else if (streamText[i] === ')') depth--;
        i++;
      }
      tokens.push({ kind: 'other', val: 'str' });
      continue;
    }
    if (ch === '<') {
      if (streamText[i + 1] === '<') {
        i += 2;
        tokens.push({ kind: 'other', val: '<<' });
      } else {
        i++;
        while (i < n && streamText[i] !== '>') i++;
        i++;
        tokens.push({ kind: 'other', val: 'hex' });
      }
      continue;
    }
    if (ch === '>' && streamText[i + 1] === '>') {
      i += 2;
      tokens.push({ kind: 'other', val: '>>' });
      continue;
    }
    if (ch === '[' || ch === ']') {
      tokens.push({ kind: 'other', val: ch });
      i++;
      continue;
    }
    if (ch === '/') {
      i++;
      const start = i;
      while (i < n && !isDelim(streamText[i])) i++;
      tokens.push({ kind: 'name', val: streamText.slice(start, i) });
      continue;
    }
    const start = i;
    while (i < n && !isDelim(streamText[i])) i++;
    const word = streamText.slice(start, i);
    if (/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(word)) {
      tokens.push({ kind: 'num', val: Number(word) });
    } else if (word) {
      tokens.push({ kind: 'op', val: word });
    }
  }
  return tokens;
}

function rgbColorNearWhite(r: number, g: number, b: number): boolean {
  return r >= 0.96 && g >= 0.96 && b >= 0.96;
}

function tryDetectCubicCircle(subpath: {
  closed: boolean;
  segments: ContourSegment[];
}): { cx: number; cy: number; r: number } | null {
  if (!subpath.closed || subpath.segments.length !== 4) return null;
  if (!subpath.segments.every((s) => s.kind === 'cubic_bezier')) return null;
  const pts = subpath.segments.map((s) => s.from);
  const cx = (pts[0].x + pts[1].x + pts[2].x + pts[3].x) * 0.25;
  const cy = (pts[0].y + pts[1].y + pts[2].y + pts[3].y) * 0.25;
  const rs = pts.map((p) => Math.hypot(p.x - cx, p.y - cy));
  const rAvg = (rs[0] + rs[1] + rs[2] + rs[3]) * 0.25;
  if (rAvg < 0.2) return null;
  if (rs.some((r) => Math.abs(r - rAvg) > rAvg * 0.03)) return null;
  // Check orthogonality between opposite cardinal vertices
  const d02 = Math.hypot(pts[2].x - pts[0].x, pts[2].y - pts[0].y);
  const d13 = Math.hypot(pts[3].x - pts[1].x, pts[3].y - pts[1].y);
  if (Math.abs(d02 - 2 * rAvg) > rAvg * 0.05 || Math.abs(d13 - 2 * rAvg) > rAvg * 0.05) {
    return null;
  }
  return { cx, cy, r: rAvg };
}

export async function analyzeAndExtractPdf(bytes: Uint8Array): Promise<PdfAnalysisResult> {
  const objects = parsePdfObjects(bytes);
  const pages: PdfObjRecord[] = [];
  for (const obj of objects.values()) {
    if (/\/Type\s*\/Page\b(?!s)/.test(obj.dictText)) {
      pages.push(obj);
    }
  }
  const pageCount = Math.max(1, pages.length);
  const firstPage = pages[0];

  if (firstPage) {
    const mediaBox = resolveInheritedMediaBox(firstPage, objects);
    const [mbX0, mbY0, mbX1, mbY1] = mediaBox;
    const widthMm = Number(((mbX1 - mbX0) * PT_TO_MM).toFixed(3));
    const heightMm = Number(((mbY1 - mbY0) * PT_TO_MM).toFixed(3));

    const contentRefs = extractRefList(firstPage.dictText, 'Contents');
    const contentChunks: string[] = [];
    for (const ref of contentRefs) {
      const cObj = objects.get(ref);
      if (!cObj) continue;
      const decoded = await decodeObjStream(cObj);
      if (decoded) contentChunks.push(bytesToLatin1(decoded));
    }

    const xobjectMap = extractXObjectMap(firstPage, objects);
    const rootCtm: Matrix2D = [PT_TO_MM, 0, 0, -PT_TO_MM, -mbX0 * PT_TO_MM, mbY1 * PT_TO_MM];

    const entities: PrimitiveGeometryEntity[] = [];
    let seq = 1;
    const genId = (prefix: string) => `${prefix}-${seq++}`;

    interface GState {
      ctm: Matrix2D;
      dashed: boolean;
      fillWhite: boolean;
    }

    const interpretStream = async (
      text: string,
      initState: GState,
      depth: number,
    ): Promise<void> => {
      if (depth > 6) return;
      const tokens = tokenizePdfStream(text);
      const stack: GState[] = [initState];
      const top = () => stack[stack.length - 1];

      let subpaths: Array<{ start: Point; cur: Point; closed: boolean; segments: ContourSegment[] }> =
        [];
      let curSub: { start: Point; cur: Point; closed: boolean; segments: ContourSegment[] } | null =
        null;
      const operands: PdfToken[] = [];

      const popNums = (count: number): number[] | null => {
        if (operands.length < count) return null;
        const slice = operands.slice(operands.length - count);
        if (slice.some((t) => t.kind !== 'num')) return null;
        operands.length -= count;
        return slice.map((t) => (t as { kind: 'num'; val: number }).val);
      };

      const commitPath = (mode: 'stroke' | 'fill' | 'both', closeAll: boolean, fillRule: 'evenodd' | 'nonzero') => {
        if (subpaths.length === 0) return;
        const state = top();
        if (closeAll) {
          for (const sp of subpaths) {
            if (!sp.closed && sp.segments.length > 0) {
              if (Math.hypot(sp.start.x - sp.cur.x, sp.start.y - sp.cur.y) > 1e-4) {
                sp.segments.push({ kind: 'line', from: sp.cur, to: sp.start });
              }
              sp.closed = true;
            }
          }
        }

        // Skip white full-page background fills
        if (mode === 'fill' && state.fillWhite && subpaths.length === 1 && subpaths[0].closed) {
          const b = {
            minX: Infinity,
            minY: Infinity,
            maxX: -Infinity,
            maxY: -Infinity,
          };
          for (const seg of subpaths[0].segments) {
            b.minX = Math.min(b.minX, seg.from.x, seg.to.x);
            b.minY = Math.min(b.minY, seg.from.y, seg.to.y);
            b.maxX = Math.max(b.maxX, seg.from.x, seg.to.x);
            b.maxY = Math.max(b.maxY, seg.from.y, seg.to.y);
          }
          if (b.maxX - b.minX >= widthMm * 0.9 && b.maxY - b.minY >= heightMm * 0.9) {
            subpaths = [];
            curSub = null;
            return;
          }
        }

        const validSubs = subpaths.filter((s) => s.segments.length > 0);
        subpaths = [];
        curSub = null;
        if (validSubs.length === 0) return;

        if (validSubs.length === 1) {
          const sp = validSubs[0];
          const circleFit = tryDetectCubicCircle(sp);
          if (circleFit) {
            const cir: CircleEntity = {
              id: genId('pdf-cir'),
              kind: 'circle',
              layer: 'inner_pockets',
              cx: circleFit.cx,
              cy: circleFit.cy,
              r: circleFit.r,
              semantic: { role: 'hole', ...(state.dashed ? { dashed: true } : {}) },
              manufacturing: {
                layer: 'inner_pockets',
                operationType: 'cut_inner',
                kerfSide: 'inside',
                ...(state.dashed ? { dashed: true } : {}),
              },
            };
            entities.push(cir);
            return;
          }

          const layer: CncLayerName = sp.closed ? 'outer_perimeter' : 'centerlines_score';
          const cnt: ContourEntity = {
            id: genId('pdf-cnt'),
            kind: 'contour',
            layer,
            closed: sp.closed,
            segments: sp.segments,
            semantic: {
              role: sp.closed ? 'outer_boundary' : state.dashed ? 'dash_hidden' : 'score',
              ...(state.dashed ? { dashed: true } : {}),
            },
            manufacturing: {
              layer,
              operationType: layerToOperationType(layer),
              kerfSide: sp.closed ? 'outside' : 'center',
              ...(state.dashed ? { dashed: true } : {}),
            },
          };
          entities.push(cnt);
          return;
        }

        const cmpId = genId('pdf-cmp');
        const subsEntities: ContourEntity[] = validSubs.map((sp, idx) => ({
          id: `${cmpId}-sp${idx + 1}`,
          kind: 'contour',
          layer: 'outer_perimeter',
          parentId: cmpId,
          closed: sp.closed,
          segments: sp.segments,
          semantic: { role: idx === 0 ? 'outer_boundary' : 'inner_pocket' },
          manufacturing: {
            layer: 'outer_perimeter',
            operationType: 'cut_outer',
            fill: mode !== 'stroke' ? '#000000' : undefined,
            fillRule,
            kerfSide: idx === 0 ? 'outside' : 'inside',
          },
        }));
        const cmp: CompoundPathEntity = {
          id: cmpId,
          kind: 'compound_path',
          layer: 'outer_perimeter',
          fillRule,
          subpaths: subsEntities,
          semantic: { role: 'compound' },
          manufacturing: {
            layer: 'outer_perimeter',
            operationType: 'cut_outer',
            fill: mode !== 'stroke' ? '#000000' : undefined,
            fillRule,
            kerfSide: 'outside',
          },
        };
        entities.push(cmp);
      };

      for (const tok of tokens) {
        if (tok.kind !== 'op') {
          operands.push(tok);
          continue;
        }

        const op = tok.val;
        const st = top();

        if (op === 'q') {
          stack.push({ ctm: [...st.ctm], dashed: st.dashed, fillWhite: st.fillWhite });
        } else if (op === 'Q') {
          if (stack.length > 1) stack.pop();
        } else if (op === 'cm') {
          const vals = popNums(6);
          if (vals) {
            st.ctm = multiplyMatrices(st.ctm, [
              vals[0],
              vals[1],
              vals[2],
              vals[3],
              vals[4],
              vals[5],
            ]);
          }
        } else if (op === 'rg') {
          const vals = popNums(3);
          if (vals) st.fillWhite = rgbColorNearWhite(vals[0], vals[1], vals[2]);
        } else if (op === 'g') {
          const vals = popNums(1);
          if (vals) st.fillWhite = vals[0] >= 0.96;
        } else if (op === 'k') {
          const vals = popNums(4);
          if (vals) st.fillWhite = vals[0] < 0.04 && vals[1] < 0.04 && vals[2] < 0.04 && vals[3] < 0.04;
        } else if (op === 'd') {
          // Check dash array before clearing operands
          const closeBracket = operands.lastIndexOf(
            operands.slice().reverse().find((t) => t.val === ']')!,
          );
          const openBracket = operands.findIndex((t) => t.val === '[');
          if (openBracket >= 0 && closeBracket > openBracket) {
            const hasDash = operands
              .slice(openBracket + 1, closeBracket)
              .some((t) => t.kind === 'num' && t.val > 0);
            st.dashed = hasDash;
          }
        } else if (op === 'm') {
          const vals = popNums(2);
          if (vals) {
            const pt = applyMatrixToPoint({ x: vals[0], y: vals[1] }, st.ctm);
            curSub = { start: pt, cur: pt, closed: false, segments: [] };
            subpaths.push(curSub);
          }
        } else if (op === 'l') {
          const vals = popNums(2);
          if (vals && curSub) {
            const pt = applyMatrixToPoint({ x: vals[0], y: vals[1] }, st.ctm);
            if (Math.hypot(pt.x - curSub.cur.x, pt.y - curSub.cur.y) > 1e-5) {
              curSub.segments.push({ kind: 'line', from: curSub.cur, to: pt });
              curSub.cur = pt;
            }
          }
        } else if (op === 'c') {
          const vals = popNums(6);
          if (vals && curSub) {
            const cp1 = applyMatrixToPoint({ x: vals[0], y: vals[1] }, st.ctm);
            const cp2 = applyMatrixToPoint({ x: vals[2], y: vals[3] }, st.ctm);
            const to = applyMatrixToPoint({ x: vals[4], y: vals[5] }, st.ctm);
            curSub.segments.push({ kind: 'cubic_bezier', from: curSub.cur, cp1, cp2, to });
            curSub.cur = to;
          }
        } else if (op === 'v') {
          const vals = popNums(4);
          if (vals && curSub) {
            const cp2 = applyMatrixToPoint({ x: vals[0], y: vals[1] }, st.ctm);
            const to = applyMatrixToPoint({ x: vals[2], y: vals[3] }, st.ctm);
            curSub.segments.push({
              kind: 'cubic_bezier',
              from: curSub.cur,
              cp1: curSub.cur,
              cp2,
              to,
            });
            curSub.cur = to;
          }
        } else if (op === 'y') {
          const vals = popNums(4);
          if (vals && curSub) {
            const cp1 = applyMatrixToPoint({ x: vals[0], y: vals[1] }, st.ctm);
            const to = applyMatrixToPoint({ x: vals[2], y: vals[3] }, st.ctm);
            curSub.segments.push({
              kind: 'cubic_bezier',
              from: curSub.cur,
              cp1,
              cp2: to,
              to,
            });
            curSub.cur = to;
          }
        } else if (op === 're') {
          const vals = popNums(4);
          if (vals) {
            const [rx, ry, rw, rh] = vals;
            const p0 = applyMatrixToPoint({ x: rx, y: ry }, st.ctm);
            const p1 = applyMatrixToPoint({ x: rx + rw, y: ry }, st.ctm);
            const p2 = applyMatrixToPoint({ x: rx + rw, y: ry + rh }, st.ctm);
            const p3 = applyMatrixToPoint({ x: rx, y: ry + rh }, st.ctm);
            subpaths.push({
              start: p0,
              cur: p0,
              closed: true,
              segments: [
                { kind: 'line', from: p0, to: p1 },
                { kind: 'line', from: p1, to: p2 },
                { kind: 'line', from: p2, to: p3 },
                { kind: 'line', from: p3, to: p0 },
              ],
            });
            curSub = null;
          }
        } else if (op === 'h') {
          if (curSub && curSub.segments.length > 0) {
            if (Math.hypot(curSub.start.x - curSub.cur.x, curSub.start.y - curSub.cur.y) > 1e-4) {
              curSub.segments.push({ kind: 'line', from: curSub.cur, to: curSub.start });
              curSub.cur = curSub.start;
            }
            curSub.closed = true;
          }
        } else if (op === 'S') {
          commitPath('stroke', false, 'nonzero');
        } else if (op === 's') {
          commitPath('stroke', true, 'nonzero');
        } else if (op === 'f' || op === 'F') {
          commitPath('fill', true, 'nonzero');
        } else if (op === 'f*') {
          commitPath('fill', true, 'evenodd');
        } else if (op === 'B') {
          commitPath('both', false, 'nonzero');
        } else if (op === 'B*') {
          commitPath('both', false, 'evenodd');
        } else if (op === 'b') {
          commitPath('both', true, 'nonzero');
        } else if (op === 'b*') {
          commitPath('both', true, 'evenodd');
        } else if (op === 'n') {
          subpaths = [];
          curSub = null;
        } else if (op === 'Do') {
          const lastTok = operands[operands.length - 1];
          if (lastTok && lastTok.kind === 'name') {
            const refNum = xobjectMap.get(lastTok.val);
            const xoObj = refNum !== undefined ? objects.get(refNum) : undefined;
            if (xoObj && /\/Subtype\s*\/Form\b/.test(xoObj.dictText)) {
              const formBytes = await decodeObjStream(xoObj);
              if (formBytes) {
                const matMatch = xoObj.dictText.match(
                  /\/Matrix\s*\[\s*([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s*\]/,
                );
                const fMat: Matrix2D = matMatch
                  ? [
                      Number(matMatch[1]),
                      Number(matMatch[2]),
                      Number(matMatch[3]),
                      Number(matMatch[4]),
                      Number(matMatch[5]),
                      Number(matMatch[6]),
                    ]
                  : identityMatrix();
                await interpretStream(
                  bytesToLatin1(formBytes),
                  { ctm: multiplyMatrices(st.ctm, fMat), dashed: st.dashed, fillWhite: st.fillWhite },
                  depth + 1,
                );
              }
            }
          }
        }
        operands.length = 0;
      }
    };

    if (contentChunks.length > 0) {
      await interpretStream(contentChunks.join('\n'), { ctm: rootCtm, dashed: false, fillWhite: false }, 0);
    }

    if (entities.length > 0) {
      // Classify closed contours outer vs inner by area & bounding box nesting
      const closedList = entities
        .filter((e) => e.kind === 'circle' || (e.kind === 'contour' && e.closed))
        .map((e) => ({ ent: e, b: computePrimitiveBoundsMm(e) }))
        .sort((a, b) => b.b.areaApprox - a.b.areaApprox);

      if (closedList.length > 0) {
        closedList[0].ent.layer = 'outer_perimeter';
        closedList[0].ent.manufacturing = {
          ...closedList[0].ent.manufacturing,
          layer: 'outer_perimeter',
          operationType: 'cut_outer',
          kerfSide: 'outside',
        };
        for (let k = 1; k < closedList.length; k++) {
          const item = closedList[k];
          const insideAnyOuter = closedList.slice(0, k).some(
            (o) =>
              o.ent.layer === 'outer_perimeter' &&
              item.b.minX >= o.b.minX - 0.1 &&
              item.b.maxX <= o.b.maxX + 0.1 &&
              item.b.minY >= o.b.minY - 0.1 &&
              item.b.maxY <= o.b.maxY + 0.1,
          );
          const layer: CncLayerName = insideAnyOuter ? 'inner_pockets' : 'outer_perimeter';
          item.ent.layer = layer;
          item.ent.manufacturing = {
            ...item.ent.manufacturing,
            layer,
            operationType: layerToOperationType(layer),
            kerfSide: layer === 'outer_perimeter' ? 'outside' : 'inside',
          };
        }
      }

      const doc = buildVectorDocument({
        widthMm: Math.max(10, widthMm),
        heightMm: Math.max(10, heightMm),
        decimals: 3,
        entities: entities as GeometryEntity[],
        metadata: {
          sourceKind: 'pdf_vector',
          originalUnits: 'pt',
        },
      });
      return {
        kind: 'vector',
        document: doc,
        widthMm: doc.widthMm,
        heightMm: doc.heightMm,
        pageCount,
      };
    }

    // Fallback: PDF contains no vector geometry — scan embedded /Subtype /Image XObjects
    let bestImg: {
      obj: PdfObjRecord;
      w: number;
      h: number;
    } | null = null;
    for (const obj of objects.values()) {
      if (!/\/Subtype\s*\/Image\b/.test(obj.dictText) || !obj.rawStream) continue;
      const wM = obj.dictText.match(/\/Width\s+(\d+)/);
      const hM = obj.dictText.match(/\/Height\s+(\d+)/);
      const w = wM ? parseInt(wM[1], 10) : 0;
      const h = hM ? parseInt(hM[1], 10) : 0;
      if (w > 0 && h > 0 && (!bestImg || w * h > bestImg.w * bestImg.h)) {
        bestImg = { obj, w, h };
      }
    }

    if (bestImg) {
      const { obj, w, h } = bestImg;
      if (/\/DCTDecode\b/.test(obj.dictText)) {
        return {
          kind: 'raster_encoded',
          bytes: obj.rawStream!,
          mimeType: 'image/jpeg',
          width: w,
          height: h,
          widthMm,
          heightMm,
          pageCount,
        };
      }
      const decoded = await decodeObjStream(obj);
      if (decoded) {
        const pxCount = w * h;
        const rgba = new Uint8ClampedArray(pxCount * 4);
        if (decoded.length >= pxCount * 3) {
          for (let p = 0; p < pxCount; p++) {
            rgba[p * 4] = decoded[p * 3];
            rgba[p * 4 + 1] = decoded[p * 3 + 1];
            rgba[p * 4 + 2] = decoded[p * 3 + 2];
            rgba[p * 4 + 3] = 255;
          }
          return {
            kind: 'raster_buffer',
            raster: { width: w, height: h, data: rgba },
            widthMm,
            heightMm,
            pageCount,
          };
        }
        if (decoded.length >= pxCount) {
          for (let p = 0; p < pxCount; p++) {
            const g = decoded[p];
            rgba[p * 4] = g;
            rgba[p * 4 + 1] = g;
            rgba[p * 4 + 2] = g;
            rgba[p * 4 + 3] = 255;
          }
          return {
            kind: 'raster_buffer',
            raster: { width: w, height: h, data: rgba },
            widthMm,
            heightMm,
            pageCount,
          };
        }
      }
    }
  }

  throw new Error('No vector paths or supported embedded raster image found in PDF.');
}
