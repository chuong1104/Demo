"use client";

import React, { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  Camera,
  Cpu,
  Film,
  GitCompare,
  Image as ImageIcon,
  Layers,
  Presentation,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";
import { DEFENSE_ROUTES, useApp } from "@/context/AppContext";

const ICONS = [
  BookOpen,
  Activity,
  GitCompare,
  ShieldAlert,
  Layers,
  ImageIcon,
  Film,
  Camera,
  Cpu,
];

const SYMBOLS = [
  { sym: "h_t(x) ∈ ℝ^512", desc: "Đặc trưng sau Backbone ResNet-18 (512 chiều)" },
  { sym: "z_t(x) ∈ ℝ^64", desc: "Đặc trưng sau Affine Projector: z = h Pᵀ + b (64 chiều)" },
  { sym: "m_c, μ_c, Σ_c", desc: "3 thống kê lưu cho mỗi lớp: Backbone mean, Projected prototype & Covariance" },
  { sym: "Φ_h (512×512), Φ_z (64×64)", desc: "2 ánh xạ transport tuyến tính có chính quy hóa hướng về ma trận đơn vị I" },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const {
    bundles,
    currentBundle,
    bundleName,
    setBundleName,
    task,
    setTask,
    variant,
    setVariant,
    presentationMode,
    setPresentationMode,
    apiOnline,
    reloadBundles,
  } = useApp();
  const [showGlossary, setShowGlossary] = useState(false);

  const normPath = pathname.endsWith("/") ? pathname : `${pathname}/`;

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-slate-950 text-slate-100">
      {!presentationMode && (
        <aside className="w-full lg:w-68 shrink-0 border-b lg:border-b-0 lg:border-r border-slate-800 bg-slate-900/70 p-4 flex flex-col justify-between">
          <div>
            <div className="mb-5 pb-4 border-b border-slate-800">
              <div className="text-xs font-semibold uppercase tracking-wider text-blue-400">
                EFCIL Defense System
              </div>
              <h1 className="text-lg font-bold text-white leading-snug mt-1">
                Identity-Regularized Transport
              </h1>
              <p className="text-xs text-slate-400 mt-1">
                Học tăng dần không lưu ảnh cũ &bull; Hướng tới Camera AI
              </p>
            </div>

            <nav className="space-y-1">
              {DEFENSE_ROUTES.map((r, i) => {
                const Icon = ICONS[i] || BookOpen;
                const active = r.path === "/" ? normPath === "/" : normPath === r.path;
                return (
                  <Link
                    key={r.path}
                    href={r.path}
                    className={`flex items-center justify-between px-3 py-2 rounded-lg text-sm transition ${
                      active
                        ? "bg-blue-600/20 text-blue-300 border border-blue-500/40 font-medium"
                        : "text-slate-300 hover:bg-slate-800/70"
                    }`}
                  >
                    <span className="flex items-center gap-2.5">
                      <Icon className="w-4 h-4 shrink-0" />
                      <span>{r.label}</span>
                    </span>
                    <span className="text-[10px] text-slate-500">{r.minute}</span>
                  </Link>
                );
              })}
            </nav>
          </div>

          <div className="mt-6 pt-4 border-t border-slate-800 text-xs text-slate-400 space-y-2">
            <button
              onClick={() => setShowGlossary((v) => !v)}
              className="w-full text-left px-2.5 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
            >
              {showGlossary ? "Ẩn bảng ký hiệu toán học" : "Bảng giải thích ký hiệu (m, μ, Σ, Φ)"}
            </button>
            {showGlossary && (
              <div className="space-y-1.5 p-2 rounded bg-slate-950 border border-slate-800">
                {SYMBOLS.map((s) => (
                  <div key={s.sym}>
                    <div className="font-mono text-blue-300 text-[11px]">{s.sym}</div>
                    <div className="text-[11px] text-slate-400">{s.desc}</div>
                  </div>
                ))}
              </div>
            )}
            <div className="text-[11px] text-slate-500">
              Phím tắt: nhấn <kbd className="px-1 py-0.5 bg-slate-800 rounded">P</kbd> bật chế độ trình chiếu,{" "}
              <kbd className="px-1 py-0.5 bg-slate-800 rounded">←/→</kbd> chuyển trang.
            </div>
          </div>
        </aside>
      )}

      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-900/90 backdrop-blur px-4 lg:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-1.5 text-xs">
              <span
                className={`w-2.5 h-2.5 rounded-full ${apiOnline ? "bg-emerald-400" : "bg-rose-500"}`}
              />
              <span className="text-slate-300">{apiOnline ? "FastAPI Online" : "API Offline"}</span>
            </div>

            {currentBundle?.is_simulated ? (
              <span className="px-2.5 py-0.5 rounded-full text-xs font-medium bg-amber-500/15 text-amber-300 border border-amber-500/30">
                Dữ liệu Mô phỏng (Chưa gắn bundle Colab)
              </span>
            ) : (
              <span className="px-2.5 py-0.5 rounded-full text-xs font-medium bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                Checkpoint Thực nghiệm (Colab GPU)
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <label className="flex items-center gap-1.5">
              <span className="text-slate-400">Bundle:</span>
              <select
                value={bundleName}
                onChange={(e) => setBundleName(e.target.value)}
                className="bg-slate-800 border border-slate-700 rounded px-2 py-1 text-slate-100"
              >
                {bundles.map((b) => (
                  <option key={b.name} value={b.name}>
                    {b.name} ({b.dataset})
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-1.5">
              <span className="text-slate-400">Task:</span>
              <select
                value={task}
                onChange={(e) => setTask(Number(e.target.value))}
                className="bg-slate-800 border border-slate-700 rounded px-2 py-1 text-slate-100"
              >
                {(currentBundle?.available_tasks || [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).map((t) => (
                  <option key={t} value={t}>
                    Task {t}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-1.5">
              <span className="text-slate-400">Variant:</span>
              <select
                value={variant}
                onChange={(e) => setVariant(e.target.value)}
                className="bg-slate-800 border border-slate-700 rounded px-2 py-1 text-slate-100"
              >
                {(currentBundle?.variants || ["proposed", "real_only", "no_adapt"]).map((v) => (
                  <option key={v} value={v}>
                    {v === "proposed"
                      ? "Proposed (Real + Adv)"
                      : v === "real_only"
                        ? "Real-only Transport"
                        : "No Adaptation"}
                  </option>
                ))}
              </select>
            </label>

            <button
              onClick={reloadBundles}
              title="Quét lại thư mục bundles/ sau khi đồng bộ từ Google Drive"
              className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>

            <button
              onClick={() => setPresentationMode(!presentationMode)}
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded border ${
                presentationMode
                  ? "bg-blue-600 border-blue-500 text-white"
                  : "bg-slate-800 border-slate-700 text-slate-200 hover:bg-slate-700"
              }`}
            >
              <Presentation className="w-3.5 h-3.5" />
              <span>{presentationMode ? "Thoát trình chiếu (P)" : "Trình chiếu (P)"}</span>
            </button>
          </div>
        </header>

        {!apiOnline && (
          <div className="bg-rose-950/80 border-b border-rose-800 px-6 py-2.5 text-xs text-rose-200 flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
            <span>
              Không kết nối được tới FastAPI (`http://localhost:8000`). Hãy bật backend bằng lệnh:{" "}
              <code className="px-1.5 py-0.5 bg-rose-900/70 rounded">
                uvicorn services.api.main:app --reload --port 8000
              </code>
            </span>
          </div>
        )}

        <main className="flex-1 p-4 lg:p-7 max-w-7xl w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}

