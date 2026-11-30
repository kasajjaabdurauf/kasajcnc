import {
  AlertTriangle,
  CheckCircle2,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { SheetCamPlan, ToolpathSegment } from '../engine/camToolpath';

interface ToolpathSimViewProps {
  plan: SheetCamPlan;
  zoomPct: number;
}

interface TimelineStep {
  opSeq: number;
  layer: string;
  seg: ToolpathSegment;
  cumStartMm: number;
  cumEndMm: number;
}

function segmentToSvgPath(seg: ToolpathSegment): string {
  if (seg.cx !== undefined && seg.cy !== undefined) {
    const r = Math.hypot(seg.x1 - seg.cx, seg.y1 - seg.cy);
    if (Math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1) < 1e-3 && r > 1e-3) {
      const mx = seg.cx * 2 - seg.x1;
      const my = seg.cy * 2 - seg.y1;
      return `M${seg.x1.toFixed(3)} ${seg.y1.toFixed(3)} A${r.toFixed(3)} ${r.toFixed(3)} 0 1 ${seg.cw ? 1 : 0} ${mx.toFixed(3)} ${my.toFixed(3)} A${r.toFixed(3)} ${r.toFixed(3)} 0 1 ${seg.cw ? 1 : 0} ${seg.x2.toFixed(3)} ${seg.y2.toFixed(3)}`;
    }
    const sweep = seg.cw ? 1 : 0;
    return `M${seg.x1.toFixed(3)} ${seg.y1.toFixed(3)} A${r.toFixed(3)} ${r.toFixed(3)} 0 0 ${sweep} ${seg.x2.toFixed(3)} ${seg.y2.toFixed(3)}`;
  }
  return `M${seg.x1.toFixed(3)} ${seg.y1.toFixed(3)} L${seg.x2.toFixed(3)} ${seg.y2.toFixed(3)}`;
}

function interpolateHead(steps: TimelineStep[], distMm: number): { x: number; y: number; activeKind: string; opSeq: number } | null {
  if (steps.length === 0) return null;
  if (distMm <= 0) {
    return { x: steps[0].seg.x1, y: steps[0].seg.y1, activeKind: steps[0].seg.kind, opSeq: steps[0].opSeq };
  }
  for (const st of steps) {
    if (distMm <= st.cumEndMm || st === steps[steps.length - 1]) {
      const span = Math.max(1e-5, st.cumEndMm - st.cumStartMm);
      const t = Math.max(0, Math.min(1, (distMm - st.cumStartMm) / span));
      if (st.seg.cx !== undefined && st.seg.cy !== undefined) {
        const r = Math.hypot(st.seg.x1 - st.seg.cx, st.seg.y1 - st.seg.cy);
        const a1 = Math.atan2(st.seg.y1 - st.seg.cy, st.seg.x1 - st.seg.cx);
        let a2 = Math.atan2(st.seg.y2 - st.seg.cy, st.seg.x2 - st.seg.cx);
        if (Math.hypot(st.seg.x2 - st.seg.x1, st.seg.y2 - st.seg.y1) < 1e-3) {
          a2 = a1 + (st.seg.cw ? Math.PI * 2 : -Math.PI * 2);
        } else {
          let d = a2 - a1;
          if (st.seg.cw && d < 0) d += Math.PI * 2;
          if (!st.seg.cw && d > 0) d -= Math.PI * 2;
          a2 = a1 + d;
        }
        const a = a1 + (a2 - a1) * t;
        return {
          x: st.seg.cx + r * Math.cos(a),
          y: st.seg.cy + r * Math.sin(a),
          activeKind: st.seg.kind,
          opSeq: st.opSeq,
        };
      }
      return {
        x: st.seg.x1 + (st.seg.x2 - st.seg.x1) * t,
        y: st.seg.y1 + (st.seg.y2 - st.seg.y1) * t,
        activeKind: st.seg.kind,
        opSeq: st.opSeq,
      };
    }
  }
  const last = steps[steps.length - 1];
  return { x: last.seg.x2, y: last.seg.y2, activeKind: last.seg.kind, opSeq: last.opSeq };
}

export function ToolpathSimView({ plan, zoomPct }: ToolpathSimViewProps) {
  const [playing, setPlaying] = useState(false);
  const [progressPct, setProgressPct] = useState(100);
  const [showNominal, setShowNominal] = useState(true);
  const [showRapids, setShowRapids] = useState(true);
  const [showSeqLabels, setShowSeqLabels] = useState(true);
  const [showGcodeDrawer, setShowGcodeDrawer] = useState(false);

  const { steps, totalDistMm } = useMemo(() => {
    const out: TimelineStep[] = [];
    let acc = 0;
    for (const op of plan.operations) {
      if (op.rapidFromPrev && op.rapidFromPrev.lengthMm > 1e-4) {
        const len = op.rapidFromPrev.lengthMm;
        out.push({ opSeq: op.seq, layer: op.layer, seg: op.rapidFromPrev, cumStartMm: acc, cumEndMm: acc + len });
        acc += len;
      }
      for (const sg of [...op.leadInSegments, ...op.cutSegments, ...op.leadOutSegments]) {
        const len = Math.max(0.01, sg.lengthMm);
        out.push({ opSeq: op.seq, layer: op.layer, seg: sg, cumStartMm: acc, cumEndMm: acc + len });
        acc += len;
      }
    }
    return { steps: out, totalDistMm: Math.max(0.01, acc) };
  }, [plan]);

  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let lastTs = performance.now();
    const tick = (now: number) => {
      const dt = (now - lastTs) / 1000;
      lastTs = now;
      setProgressPct((prev) => {
        const next = prev + dt * 18;
        if (next >= 100) {
          setPlaying(false);
          return 100;
        }
        return next;
      });
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing]);

  const currentDistMm = (progressPct / 100) * totalDistMm;
  const head = useMemo(() => interpolateHead(steps, currentDistMm), [steps, currentDistMm]);

  const pad = Math.max(6, Math.max(plan.widthMm, plan.heightMm) * 0.08);
  const vbX = -pad;
  const vbY = -pad;
  const vbW = plan.widthMm + pad * 2;
  const vbH = plan.heightMm + pad * 2;
  const strokeBase = Math.max(0.25, Math.max(plan.widthMm, plan.heightMm) * 0.0045);

  const layerColor = (layer: string) => {
    if (layer === 'outer_perimeter') return '#DC2626';
    if (layer === 'inner_pockets') return '#2563EB';
    return '#16A34A';
  };

  const statusClasses =
    plan.status === 'ready'
      ? 'bg-emerald-50 dark:bg-emerald-950/50 border-emerald-200 dark:border-emerald-800 text-emerald-800 dark:text-emerald-200'
      : plan.status === 'warning'
        ? 'bg-amber-50 dark:bg-amber-950/50 border-amber-200 dark:border-amber-800 text-amber-800 dark:text-amber-200'
        : 'bg-red-50 dark:bg-red-950/50 border-red-200 dark:border-red-800 text-red-800 dark:text-red-200';

  return (
    <div
      data-testid="vf-toolpath-sim-view"
      className="w-full max-w-[1320px] flex flex-col gap-3"
    >
      {/* Pre-Flight Status & Live CAM Telemetry Strip */}
      <div className="bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B] rounded-xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <span
            data-testid="vf-preflight-badge"
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-[11.5px] font-medium ${statusClasses}`}
          >
            {plan.status === 'ready' ? (
              <CheckCircle2 className="w-3.5 h-3.5" />
            ) : plan.status === 'warning' ? (
              <AlertTriangle className="w-3.5 h-3.5" />
            ) : (
              <ShieldAlert className="w-3.5 h-3.5" />
            )}
            <span>{plan.statusLabel}</span>
          </span>

          <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-[#4B5563] dark:text-[#9CA3AF]">
            <span>
              CUT: <strong className="text-[#111827] dark:text-[#F3F4F6]">{plan.totalCutLengthMm.toFixed(1)} mm</strong>
            </span>
            <span>
              RAPID: <strong className="text-[#111827] dark:text-[#F3F4F6]">{plan.totalRapidLengthMm.toFixed(1)} mm</strong>
            </span>
            <span>
              PIERCES: <strong data-testid="vf-pierce-count" className="text-[#111827] dark:text-[#F3F4F6]">{plan.pierceCount}</strong>
            </span>
            <span>
              EST. TIME: <strong className="text-[#111827] dark:text-[#F3F4F6]">{plan.estimatedTimeS.toFixed(1)}s</strong>
            </span>
            <span>
              KERF: <strong className="text-[#111827] dark:text-[#F3F4F6]">{plan.kerfMm.toFixed(2)} mm</strong>
            </span>
            <span>
              FEED: <strong className="text-[#111827] dark:text-[#F3F4F6]">{plan.feedRateMmMin.toFixed(0)} mm/min</strong>
            </span>
          </div>
        </div>

        {/* Simulation Playback Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            data-testid="vf-sim-play"
            onClick={() => {
              if (progressPct >= 99.5) setProgressPct(0);
              setPlaying((p) => !p);
            }}
            className="inline-flex items-center gap-1 h-7 px-2.5 rounded-md bg-[#111827] dark:bg-[#F3F4F6] text-white dark:text-[#111827] font-mono text-[11px] font-medium cursor-pointer"
          >
            {playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            <span>{playing ? 'Pause' : 'Play Sim'}</span>
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setProgressPct(0);
            }}
            className="inline-flex items-center gap-1 h-7 px-2 rounded-md bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11px] cursor-pointer"
            title="Restart simulation"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
          <input
            type="range"
            aria-label="Toolpath scrub slider"
            data-testid="vf-sim-scrub"
            min="0"
            max="100"
            step="0.5"
            value={progressPct}
            onChange={(e) => {
              setPlaying(false);
              setProgressPct(parseFloat(e.target.value));
            }}
            className="w-28 accent-[#111827] dark:accent-[#F3F4F6]"
          />
          <span className="font-mono text-[11px] w-10 text-right text-[#4B5563] dark:text-[#9CA3AF]">
            {Math.round(progressPct)}%
          </span>
        </div>
      </div>

      {/* Main Toolpath Sim Canvas + Layer/Check Legend */}
      <div className="grid grid-cols-1 lg:grid-cols-[1fr_280px] gap-3 items-start">
        <div className="bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B] rounded-xl p-3 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2 mb-2 border-b border-[#E5E7EB] dark:border-[#232C3B] text-[10.5px] font-mono text-[#6B7280] dark:text-[#9CA3AF]">
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-0.5 bg-[#16A34A]" /> Score (Pass 1)
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-0.5 bg-[#2563EB]" /> Inner Pockets (Pass 2)
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-0.5 bg-[#DC2626]" /> Outer Kerf Path (Pass 3)
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-2 h-2 rounded-full bg-[#F59E0B]" /> Pierce + Lead-In
              </span>
            </div>
            <div className="flex items-center gap-2">
              <label className="inline-flex items-center gap-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showNominal}
                  onChange={(e) => setShowNominal(e.target.checked)}
                />
                <span>Nominal</span>
              </label>
              <label className="inline-flex items-center gap-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showRapids}
                  onChange={(e) => setShowRapids(e.target.checked)}
                />
                <span>G0 Rapids</span>
              </label>
              <label className="inline-flex items-center gap-1 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showSeqLabels}
                  onChange={(e) => setShowSeqLabels(e.target.checked)}
                />
                <span>Seq #</span>
              </label>
            </div>
          </div>

          <div className="min-h-[440px] max-h-[560px] rounded-lg bg-[#FFFFFF] border border-[#E5E7EB] dark:border-[#232C3B] p-3 flex items-center justify-center overflow-auto">
            <svg
              data-testid="vf-toolpath-svg"
              viewBox={`${vbX} ${vbY} ${vbW} ${vbH}`}
              style={{ transform: `scale(${zoomPct / 100})`, transformOrigin: 'center center' }}
              className="max-h-[510px] w-full h-full transition-transform"
            >
              {/* Part Bounding Envelope */}
              <rect
                x={0}
                y={0}
                width={plan.widthMm}
                height={plan.heightMm}
                fill="none"
                stroke="#E5E7EB"
                strokeWidth={strokeBase * 0.7}
                strokeDasharray={`${strokeBase * 2} ${strokeBase * 2}`}
              />

              {/* Nominal CAD Geometry */}
              {showNominal &&
                plan.operations.map((op) =>
                  op.nominalCircle ? (
                    <circle
                      key={`nom-${op.id}`}
                      cx={op.nominalCircle.cx}
                      cy={op.nominalCircle.cy}
                      r={op.nominalCircle.r}
                      fill="none"
                      stroke="#9CA3AF"
                      strokeWidth={strokeBase * 0.65}
                      strokeDasharray={`${strokeBase * 1.4} ${strokeBase * 1.4}`}
                    />
                  ) : op.nominalPts.length >= 2 ? (
                    op.isClosed ? (
                      <polygon
                        key={`nom-${op.id}`}
                        points={op.nominalPts.map((p) => `${p.x},${p.y}`).join(' ')}
                        fill="none"
                        stroke="#9CA3AF"
                        strokeWidth={strokeBase * 0.65}
                        strokeDasharray={`${strokeBase * 1.4} ${strokeBase * 1.4}`}
                      />
                    ) : (
                      <polyline
                        key={`nom-${op.id}`}
                        points={op.nominalPts.map((p) => `${p.x},${p.y}`).join(' ')}
                        fill="none"
                        stroke="#9CA3AF"
                        strokeWidth={strokeBase * 0.65}
                        strokeDasharray={`${strokeBase * 1.4} ${strokeBase * 1.4}`}
                      />
                    )
                  ) : null,
                )}

              {/* Rapid G0 Lines */}
              {showRapids &&
                steps
                  .filter((st) => st.seg.kind === 'rapid')
                  .map((st, idx) => (
                    <line
                      key={`rap-${idx}`}
                      x1={st.seg.x1}
                      y1={st.seg.y1}
                      x2={st.seg.x2}
                      y2={st.seg.y2}
                      stroke="#94A3B8"
                      strokeWidth={strokeBase * 0.65}
                      strokeDasharray={`${strokeBase * 2} ${strokeBase * 1.6}`}
                      opacity={st.cumStartMm <= currentDistMm ? 0.9 : 0.3}
                    />
                  ))}

              {/* Kerf-Compensated Cut & Lead Paths */}
              {steps
                .filter((st) => st.seg.kind !== 'rapid')
                .map((st, idx) => {
                  const isActive = st.cumStartMm <= currentDistMm;
                  const strokeCol =
                    st.seg.kind === 'lead_in' || st.seg.kind === 'lead_out' || st.seg.kind === 'overcut'
                      ? '#D97706'
                      : layerColor(st.layer);
                  return (
                    <path
                      key={`cut-${idx}`}
                      d={segmentToSvgPath(st.seg)}
                      fill="none"
                      stroke={strokeCol}
                      strokeWidth={strokeBase * 1.15}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      opacity={isActive ? 1 : 0.25}
                    />
                  );
                })}

              {/* Pierce Markers & Cut Sequence Numbers */}
              {plan.operations.map((op) => (
                <g key={`pierce-${op.id}`}>
                  <circle
                    cx={op.piercePt.x}
                    cy={op.piercePt.y}
                    r={strokeBase * 1.45}
                    fill="#F59E0B"
                    stroke="#FFFFFF"
                    strokeWidth={strokeBase * 0.4}
                  />
                  {showSeqLabels && (
                    <text
                      x={op.piercePt.x + strokeBase * 1.8}
                      y={op.piercePt.y - strokeBase * 1.2}
                      fontSize={strokeBase * 3.8}
                      fontFamily="monospace"
                      fontWeight="bold"
                      fill="#111827"
                    >
                      {op.seq}
                    </text>
                  )}
                </g>
              ))}

              {/* Active Cutting Head Position */}
              {head && (
                <g>
                  <circle
                    cx={head.x}
                    cy={head.y}
                    r={strokeBase * 2.5}
                    fill={head.activeKind === 'rapid' ? 'rgba(100,116,139,0.22)' : 'rgba(239,68,68,0.25)'}
                    stroke={head.activeKind === 'rapid' ? '#475569' : '#DC2626'}
                    strokeWidth={strokeBase * 0.75}
                  />
                  <circle
                    cx={head.x}
                    cy={head.y}
                    r={strokeBase * 0.9}
                    fill={head.activeKind === 'rapid' ? '#475569' : '#EF4444'}
                  />
                </g>
              )}
            </svg>
          </div>
        </div>

        {/* Right Side Checks & Cut Sequence Summary */}
        <div className="bg-[#FFFFFF] dark:bg-[#121824] border border-[#E5E7EB] dark:border-[#232C3B] rounded-xl p-3 flex flex-col gap-3">
          <div>
            <div className="text-[11px] font-mono font-semibold text-[#111827] dark:text-[#F3F4F6] mb-1.5">
              PRE-FLIGHT CAM CHECKS
            </div>
            <div className="flex flex-col gap-1.5 max-h-[200px] overflow-auto">
              {plan.checks.map((chk) => (
                <div
                  key={chk.id}
                  className={`p-2 rounded-lg border text-[11px] ${
                    chk.severity === 'pass'
                      ? 'bg-emerald-50/70 dark:bg-emerald-950/30 border-emerald-200 dark:border-emerald-900'
                      : chk.severity === 'warning'
                        ? 'bg-amber-50/70 dark:bg-amber-950/30 border-amber-200 dark:border-amber-900'
                        : 'bg-red-50/70 dark:bg-red-950/30 border-red-200 dark:border-red-900'
                  }`}
                >
                  <div className="font-semibold text-[#111827] dark:text-[#F3F4F6]">{chk.title}</div>
                  <div className="text-[#4B5563] dark:text-[#9CA3AF] mt-0.5">{chk.detail}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="border-t border-[#E5E7EB] dark:border-[#232C3B] pt-2.5">
            <div className="text-[11px] font-mono font-semibold text-[#111827] dark:text-[#F3F4F6] mb-1.5">
              CUT SEQUENCE ({plan.operations.length})
            </div>
            <div className="flex flex-col gap-1 max-h-[180px] overflow-auto font-mono text-[10.5px]">
              {plan.operations.map((op) => (
                <div
                  key={op.id}
                  className="flex items-center justify-between px-2 py-1 rounded bg-[#F7F7F8] dark:bg-[#1B2230]"
                >
                  <span className="truncate">
                    #{op.seq} · {op.operationType === 'score' ? 'Score' : op.operationType === 'cut_inner' ? 'Inner' : 'Outer'}
                    {op.tabsApplied > 0 ? ` (${op.tabsApplied}T)` : ''}
                  </span>
                  <span className="text-[#6B7280] dark:text-[#9CA3AF]">{op.cutLengthMm.toFixed(1)}mm</span>
                </div>
              ))}
            </div>
          </div>

          <button
            type="button"
            onClick={() => setShowGcodeDrawer((v) => !v)}
            className="w-full h-7 rounded-md bg-[#F7F7F8] dark:bg-[#1B2230] border border-[#E5E7EB] dark:border-[#2A3342] font-mono text-[11px] cursor-pointer"
          >
            {showGcodeDrawer ? 'Hide G-Code Preview' : 'Inspect G-Code (.nc)'}
          </button>

          {showGcodeDrawer && (
            <pre className="max-h-[160px] overflow-auto p-2 rounded-md bg-[#0B0F17] text-[#E5E7EB] font-mono text-[10px] leading-relaxed">
              {plan.gcode}
            </pre>
          )}
        </div>
      </div>
    </div>
  );
}
