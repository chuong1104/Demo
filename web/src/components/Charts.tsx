"use client";

import React, { useEffect, useRef, useState } from "react";
import { ClassScore } from "@/lib/api";
import { computeEllipsePolygon } from "@/lib/ellipse";

export function IncrementalAccuracyChart({
  tasks,
}: {
  tasks: {
    task: number;
    variants: Record<string, { overall_acc: number; old_acc: number | null; new_acc: number | null }>;
  }[];
}) {
  if (!tasks.length) return null;
  const W = 720;
  const H = 300;
  const padL = 48;
  const padR = 24;
  const padT = 24;
  const padB = 38;

  const allVals = tasks.flatMap((t) => Object.values(t.variants).map((v) => v.overall_acc));
  const minY = Math.max(0, Math.floor((Math.min(...allVals) - 8) / 10) * 10);
  const maxY = Math.min(100, Math.ceil((Math.max(...allVals) + 5) / 10) * 10);

  const xOf = (idx: number) =>
    padL + (idx / Math.max(1, tasks.length - 1)) * (W - padL - padR);
  const yOf = (val: number) =>
    padT + (1 - (val - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);

  const series = [
    { key: "proposed", label: "Proposed (Real + Adversarial)", color: "#38bdf8" },
    { key: "real_only", label: "Real-only Transport", color: "#f59e0b" },
    { key: "no_adapt", label: "No Statistical Adaptation", color: "#f43f5e" },
  ];

  return (
    <div>
      <div className="flex flex-wrap gap-4 mb-2 text-xs">
        {series.map((s) => (
          <div key={s.key} className="flex items-center gap-1.5">
            <span className="w-3 h-3 rounded-full" style={{ backgroundColor: s.color }} />
            <span className="text-slate-300">{s.label}</span>
          </div>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto bg-slate-950/60 rounded-lg border border-slate-800">
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const val = minY + frac * (maxY - minY);
          const y = yOf(val);
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#1e293b" strokeWidth="1" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="11" fill="#94a3b8">
                {val.toFixed(0)}%
              </text>
            </g>
          );
        })}

        {tasks.map((t, i) => (
          <text
            key={t.task}
            x={xOf(i)}
            y={H - 12}
            textAnchor="middle"
            fontSize="11"
            fill="#94a3b8"
          >
            T{t.task}
          </text>
        ))}

        {series.map((s) => {
          const pts = tasks
            .filter((t) => t.variants[s.key] !== undefined)
            .map((t, i) => `${xOf(i)},${yOf(t.variants[s.key].overall_acc)}`)
            .join(" ");
          return (
            <g key={s.key}>
              <polyline fill="none" stroke={s.color} strokeWidth="2.6" points={pts} />
              {tasks.map((t, i) => {
                const v = t.variants[s.key]?.overall_acc;
                if (v === undefined) return null;
                return (
                  <circle key={i} cx={xOf(i)} cy={yOf(v)} r="4" fill={s.color}>
                    <title>{`${s.label} - Task ${t.task}: ${v.toFixed(2)}%`}</title>
                  </circle>
                );
              })}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function DistanceBarChart({
  items,
  threshold,
}: {
  items: ClassScore[];
  threshold?: number;
}) {
  if (!items.length) return null;
  const maxD = Math.max(...items.map((x) => x.distance), threshold || 0, 0.5);

  return (
    <div className="space-y-2.5 mt-3">
      {items.map((it, idx) => {
        const pct = Math.min(100, Math.max(4, (it.distance / maxD) * 100));
        return (
          <div key={it.class_id} className="text-xs">
            <div className="flex justify-between mb-1">
              <span className={idx === 0 ? "font-semibold text-sky-300" : "text-slate-300"}>
                #{idx + 1} {it.name}{" "}
                <span className="text-slate-500">(học ở Task {it.learned_at_task})</span>
              </span>
              <span className="font-mono text-slate-300">D = {it.distance.toFixed(4)}</span>
            </div>
            <div className="h-2.5 bg-slate-800 rounded overflow-hidden">
              <div
                className={`h-full rounded ${idx === 0 ? "bg-sky-500" : "bg-slate-600"}`}
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>
        );
      })}
      {threshold !== undefined && (
        <div className="text-[11px] text-slate-400 pt-1">
          Ngưỡng Open-set (Unknown): <span className="font-mono text-amber-300">{threshold.toFixed(4)}</span>{" "}
          (khoảng cách càng nhỏ càng khớp phân bố lớp).
        </div>
      )}
    </div>
  );
}

export function MatrixHeatmap({
  matrix,
  title,
}: {
  matrix: number[][];
  title: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hover, setHover] = useState<{ r: number; c: number; val: number } | null>(null);

  const rows = matrix.length;
  const cols = rows > 0 ? matrix[0].length : 0;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !rows || !cols) return;
    canvas.width = cols;
    canvas.height = rows;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let maxAbs = 1e-6;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const a = Math.abs(matrix[r][c]);
        if (a > maxAbs) maxAbs = a;
      }
    }

    const img = ctx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = Math.max(-1, Math.min(1, matrix[r][c] / maxAbs));
        // RdBu diverging: âm -> xanh dương, 0 -> nền tối, dương -> đỏ cam
        let red = 18,
          green = 24,
          blue = 38;
        if (v > 0) {
          red = Math.round(18 + v * 225);
          green = Math.round(24 + v * 70);
          blue = Math.round(38 + v * 40);
        } else if (v < 0) {
          const a = -v;
          red = Math.round(18 + a * 35);
          green = Math.round(24 + a * 145);
          blue = Math.round(38 + a * 215);
        }
        const i = (r * cols + c) * 4;
        img.data[i] = red;
        img.data[i + 1] = green;
        img.data[i + 2] = blue;
        img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [matrix, rows, cols]);

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!canvasRef.current || !rows || !cols) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const c = Math.min(cols - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * cols)));
    const r = Math.min(rows - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * rows)));
    setHover({ r, c, val: matrix[r][c] });
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-slate-200">{title}</span>
        <span className="font-mono text-slate-400">
          {hover ? `[${hover.r}, ${hover.c}] = ${hover.val.toFixed(5)}` : `Kích thước hiển thị: ${rows}×${cols}`}
        </span>
      </div>
      <div className="aspect-square max-h-[440px] w-full bg-slate-950 border border-slate-800 rounded-lg p-2 flex items-center justify-center">
        <canvas
          ref={canvasRef}
          onMouseMove={onMove}
          onMouseLeave={() => setHover(null)}
          className="w-full h-full object-contain rounded"
          style={{ imageRendering: "pixelated" }}
        />
      </div>
    </div>
  );
}

const PALETTE = [
  "#38bdf8",
  "#34d399",
  "#f472b6",
  "#facc15",
  "#a78bfa",
  "#fb923c",
  "#2dd4bf",
  "#f87171",
];

export function PcaEllipsePlot({
  data,
  showBefore,
  showEmpirical,
}: {
  data: {
    selected_classes: { class_id: number; name: string }[];
    points: [number, number][];
    labels: number[];
    before_means: Record<string, [number, number]>;
    before_covs: Record<string, [[number, number], [number, number]]>;
    after_means: Record<string, [number, number]>;
    after_covs: Record<string, [[number, number], [number, number]]>;
    empirical_means: Record<string, [number, number]>;
    empirical_covs: Record<string, [[number, number], [number, number]]>;
  };
  showBefore: boolean;
  showEmpirical: boolean;
}) {
  const W = 680;
  const H = 440;
  const pad = 36;

  if (!data.points.length) return null;
  const xs = data.points.map((p) => p[0]);
  const ys = data.points.map((p) => p[1]);
  const minX = Math.min(...xs) - 1.2;
  const maxX = Math.max(...xs) + 1.2;
  const minY = Math.min(...ys) - 1.2;
  const maxY = Math.max(...ys) + 1.2;

  const sx = (x: number) => pad + ((x - minX) / Math.max(1e-6, maxX - minX)) * (W - 2 * pad);
  const sy = (y: number) => H - pad - ((y - minY) / Math.max(1e-6, maxY - minY)) * (H - 2 * pad);

  const colorMap: Record<number, string> = {};
  data.selected_classes.forEach((c, idx) => {
    colorMap[c.class_id] = PALETTE[idx % PALETTE.length];
  });

  const polyStr = (pts: [number, number][]) => pts.map(([x, y]) => `${sx(x)},${sy(y)}`).join(" ");

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-3 text-xs">
        {data.selected_classes.map((c, idx) => (
          <span key={c.class_id} className="flex items-center gap-1.5 text-slate-300">
            <span
              className="w-2.5 h-2.5 rounded-full"
              style={{ backgroundColor: PALETTE[idx % PALETTE.length] }}
            />
            {c.name}
          </span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto bg-slate-950 rounded-lg border border-slate-800">
        {data.points.map((p, i) => {
          const col = colorMap[data.labels[i]] || "#94a3b8";
          return <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r="2.8" fill={col} fillOpacity="0.55" />;
        })}

        {data.selected_classes.map((c) => {
          const k = String(c.class_id);
          const col = colorMap[c.class_id];
          const befM = data.before_means[k];
          const befC = data.before_covs[k];
          const aftM = data.after_means[k];
          const aftC = data.after_covs[k];
          const empM = data.empirical_means[k];
          const empC = data.empirical_covs[k];

          return (
            <g key={k}>
              {showBefore && befM && befC && (
                <polyline
                  fill="none"
                  stroke={col}
                  strokeWidth="1.5"
                  strokeDasharray="5 4"
                  opacity="0.65"
                  points={polyStr(computeEllipsePolygon(befM, befC, 1.8))}
                />
              )}
              {showEmpirical && empM && empC && (
                <polyline
                  fill="none"
                  stroke="#ffffff"
                  strokeWidth="1.2"
                  strokeDasharray="2 3"
                  opacity="0.6"
                  points={polyStr(computeEllipsePolygon(empM, empC, 1.8))}
                />
              )}
              {aftM && aftC && (
                <>
                  <polyline
                    fill="none"
                    stroke={col}
                    strokeWidth="2.4"
                    points={polyStr(computeEllipsePolygon(aftM, aftC, 1.8))}
                  />
                  <circle cx={sx(aftM[0])} cy={sy(aftM[1])} r="5" fill={col} stroke="#0f172a" strokeWidth="1.5" />
                </>
              )}
            </g>
          );
        })}
      </svg>
      <div className="text-[11px] text-slate-400">
        Chú giải: <span className="text-slate-200 font-medium">Nét liền</span> = Ellipse Gaussian sau Transport;{" "}
        <span className="text-slate-200 font-medium">Nét đứt màu</span> = Trước cập nhật (lệch do drift);{" "}
        <span className="text-slate-200 font-medium">Chấm trắng</span> = Phân bố thực nghiệm trên tập test. (PCA 2D chỉ
        phục vụ trực quan hóa; phân loại thực tế chạy trên không gian 64 chiều).
      </div>
    </div>
  );
}

