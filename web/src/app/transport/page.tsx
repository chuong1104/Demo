"use client";

import React, { useEffect, useState } from "react";
import { apiGet } from "@/lib/api";
import { useApp } from "@/context/AppContext";
import { MatrixHeatmap, PcaEllipsePlot } from "@/components/Charts";

interface TransportResp {
  space: string;
  original_shape: [number, number];
  returned_shape: [number, number];
  downsampled: boolean;
  frob_minus_identity: number;
  matrix: number[][];
}

export default function TransportAndGaussianPage() {
  const { bundleName, task } = useApp();
  const effectiveTask = task < 2 ? 2 : task;
  const [space, setSpace] = useState<"z" | "h">("z");
  const [subtractId, setSubtractId] = useState(true);
  const [zoomTopLeft, setZoomTopLeft] = useState(false);
  const [tp, setTp] = useState<TransportResp | null>(null);
  const [pca, setPca] = useState<any>(null);
  const [s2Meta, setS2Meta] = useState<any>(null);
  const [showBefore, setShowBefore] = useState(true);
  const [showEmpirical, setShowEmpirical] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setErr(null);
    const zoomQuery = space === "h" && zoomTopLeft ? "&r0=0&c0=0&size=64" : "";
    Promise.all([
      apiGet<TransportResp>(
        `/api/research/${bundleName}/transport?task=${effectiveTask}&space=${space}&subtract_identity=${subtractId}${zoomQuery}`
      ),
      apiGet<any>(`/api/research/${bundleName}/pca?task=${effectiveTask}`),
      apiGet<any>(`/api/research/${bundleName}/stage2?task=${effectiveTask}`),
    ])
      .then(([tData, pData, s2]) => {
        setTp(tData);
        setPca(pData);
        setS2Meta(s2);
      })
      .catch((e) => setErr(String(e)));
  }, [bundleName, effectiveTask, space, subtractId, zoomTopLeft]);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">
          4. Trực quan hóa Ánh xạ Transport & Phân bố Gaussian (Stage II.2 – II.3)
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Quan sát ma trận biến đổi tuyến tính được chính quy hóa về ma trận đồng nhất{" "}
          <code className="text-blue-300">Φ = (X⁻ᵀX⁻ + λI)⁻¹(X⁻ᵀX⁺ + λI)</code> và sự dịch chuyển của các ellipse hiệp
          phương sai lớp cũ.
        </p>
      </div>

      {err && <div className="p-4 rounded bg-rose-950/60 border border-rose-800 text-xs text-rose-200">{err}</div>}

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex gap-1.5">
              <button
                onClick={() => setSpace("z")}
                className={`px-3 py-1 rounded ${
                  space === "z" ? "bg-blue-600 text-white" : "bg-slate-800 text-slate-300"
                }`}
              >
                Φ_z (Projected Space)
              </button>
              <button
                onClick={() => setSpace("h")}
                className={`px-3 py-1 rounded ${
                  space === "h" ? "bg-blue-600 text-white" : "bg-slate-800 text-slate-300"
                }`}
              >
                Φ_h (Backbone Space)
              </button>
            </div>

            <div className="flex items-center gap-3">
              <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={subtractId}
                  onChange={(e) => setSubtractId(e.target.checked)}
                />
                <span>Vẽ hiệu (Φ − I)</span>
              </label>
              {space === "h" && (
                <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={zoomTopLeft}
                    onChange={(e) => setZoomTopLeft(e.target.checked)}
                  />
                  <span>Zoom góc 64×64</span>
                </label>
              )}
            </div>
          </div>

          {tp && (
            <>
              <MatrixHeatmap
                matrix={tp.matrix}
                title={`${subtractId ? `Φ_${space} − I` : `Φ_${space}`} (Task ${effectiveTask}) • ‖Φ_${space} − I‖_F = ${tp.frob_minus_identity}`}
              />
              {s2Meta && (
                <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 text-xs space-y-1.5">
                  <div className="flex justify-between text-slate-300">
                    <span>
                      Hệ số chính quy hóa chọn trên tập held-out:{" "}
                      <strong className="font-mono text-sky-300">
                        λ_{space} = {space === "z" ? s2Meta.lambda_z : s2Meta.lambda_h}
                      </strong>
                    </span>
                    <span className="text-slate-500">
                      Gốc: {tp.original_shape[0]}×{tp.original_shape[1]}
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-2 pt-1">
                    {Object.entries(
                      (space === "z" ? s2Meta.lambda_scores_z : s2Meta.lambda_scores_h) || {}
                    ).map(([lamKey, mseVal]) => {
                      const chosen =
                        Number(lamKey) === Number(space === "z" ? s2Meta.lambda_z : s2Meta.lambda_h);
                      return (
                        <span
                          key={lamKey}
                          className={`px-2 py-0.5 rounded font-mono text-[11px] ${
                            chosen
                              ? "bg-sky-500/20 border border-sky-500/50 text-sky-200"
                              : "bg-slate-900 text-slate-400"
                          }`}
                        >
                          λ={lamKey}: MSE={Number(mseVal).toFixed(4)}
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}
            </>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <h3 className="text-sm font-semibold text-white">
              PCA 2D của Đặc trưng Test & Ellipse Hiệp phương sai (Task {effectiveTask})
            </h3>
            <div className="flex items-center gap-3">
              <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showBefore}
                  onChange={(e) => setShowBefore(e.target.checked)}
                />
                <span>Hiện trước cập nhật</span>
              </label>
              <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showEmpirical}
                  onChange={(e) => setShowEmpirical(e.target.checked)}
                />
                <span>Hiện thực nghiệm test</span>
              </label>
            </div>
          </div>

          {pca && <PcaEllipsePlot data={pca} showBefore={showBefore} showEmpirical={showEmpirical} />}
        </div>
      </div>
    </div>
  );
}

