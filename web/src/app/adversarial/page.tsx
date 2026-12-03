"use client";

import React, { useEffect, useState } from "react";
import { API_URL, apiGet } from "@/lib/api";
import { useApp } from "@/context/AppContext";

interface CandidateRecord {
  candidate_index: number;
  initial_distance: number;
  final_distance: number;
  loss_trace: number[];
  ncm_pred_class: number;
  accepted: boolean;
  thumb_before: string | null;
  thumb_after: string | null;
}

interface Stage2Payload {
  r: number;
  K: number;
  eta: number;
  total_candidates: number;
  accepted_candidates: number;
  acceptance_rate: number;
  per_class: Record<
    string,
    {
      total: number;
      accepted: number;
      acceptance_rate: number;
      candidates: CandidateRecord[];
    }
  >;
}

export default function AdversarialVisualizationPage() {
  const { bundleName, task, setTask } = useApp();
  const effectiveTask = task < 2 ? 2 : task;
  const [stage2, setStage2] = useState<Stage2Payload | null>(null);
  const [classNames, setClassNames] = useState<Record<string, string>>({});
  const [selectedCls, setSelectedCls] = useState<string>("");
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setErr(null);
    Promise.all([
      apiGet<Stage2Payload>(`/api/research/${bundleName}/stage2?task=${effectiveTask}`),
      apiGet<{ class_id: number; name: string }[]>(`/api/bundles/${bundleName}/classes?task=${effectiveTask}`),
    ])
      .then(([s2, clsList]) => {
        setStage2(s2);
        const cmap: Record<string, string> = {};
        clsList.forEach((c) => {
          cmap[String(c.class_id)] = c.name;
        });
        setClassNames(cmap);
        const keys = Object.keys(s2.per_class || {});
        if (keys.length > 0 && (!selectedCls || !s2.per_class[selectedCls])) {
          setSelectedCls(keys[0]);
        }
      })
      .catch((e) => setErr(String(e)));
  }, [bundleName, effectiveTask]);

  const clsData = stage2?.per_class?.[selectedCls];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">
            3. Chọn ứng viên & Tối ưu Đối kháng hướng Prototype (Stage II.1)
          </h2>
          <p className="text-sm text-slate-400 mt-1">
            Ảnh thuộc Task hiện tại được chọn theo khoảng cách đến prototype cũ{" "}
            <code className="text-blue-300">μ_c^(t-1)</code>, tối ưu pixel dưới mô hình cũ cố định và lọc bằng NCM.
          </p>
        </div>
        {task === 1 && (
          <button
            onClick={() => setTask(2)}
            className="px-3 py-1.5 rounded bg-amber-500/20 border border-amber-500/40 text-amber-200 text-xs"
          >
            Task 1 chưa có lớp cũ → Đang hiển thị Task 2
          </button>
        )}
      </div>

      {err && <div className="p-4 rounded bg-rose-950/60 border border-rose-800 text-xs text-rose-200">{err}</div>}

      {stage2 && (
        <>
          <div className="grid gap-4 md:grid-cols-4 text-xs">
            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800">
              <div className="text-slate-400">Cấu hình tối ưu đối kháng</div>
              <div className="text-lg font-bold text-white mt-1 font-mono">
                r={stage2.r}, K={stage2.K}, η={stage2.eta}
              </div>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800">
              <div className="text-slate-400">Tổng số ứng viên (Task {effectiveTask})</div>
              <div className="text-lg font-bold text-slate-100 mt-1 font-mono">{stage2.total_candidates}</div>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800">
              <div className="text-slate-400">Số mẫu vượt qua bộ lọc NCM</div>
              <div className="text-lg font-bold text-emerald-400 mt-1 font-mono">{stage2.accepted_candidates}</div>
            </div>
            <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800">
              <div className="text-slate-400">Tỉ lệ chấp nhận (Acceptance Rate)</div>
              <div className="text-lg font-bold text-sky-400 mt-1 font-mono">
                {(stage2.acceptance_rate * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <label className="text-xs flex items-center gap-2">
                <span className="text-slate-300 font-medium">Chọn lớp mục tiêu cũ c ∈ C_(&le;t−1):</span>
                <select
                  value={selectedCls}
                  onChange={(e) => setSelectedCls(e.target.value)}
                  className="bg-slate-950 border border-slate-700 rounded px-3 py-1.5 text-slate-100"
                >
                  {Object.keys(stage2.per_class).map((cid) => (
                    <option key={cid} value={cid}>
                      #{cid} – {classNames[cid] || `Class_${cid}`} (Accept:{" "}
                      {(stage2.per_class[cid].acceptance_rate * 100).toFixed(0)}%)
                    </option>
                  ))}
                </select>
              </label>
              <span className="text-xs text-slate-400">
                Lưu ý: mục tiêu là kéo <strong>biểu diễn đặc trưng</strong> về gần prototype cũ, không biến đổi hình ảnh
                bằng mắt thường thành loài khác.
              </span>
            </div>

            {clsData && (
              <div className="grid gap-4 md:grid-cols-2">
                {clsData.candidates.slice(0, 6).map((cand, idx) => (
                  <div
                    key={idx}
                    className="rounded-lg border border-slate-800 bg-slate-950/80 p-4 flex flex-col justify-between gap-3 text-xs"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-slate-300">Candidate #{cand.candidate_index}</span>
                      {cand.accepted ? (
                        <span className="px-2 py-0.5 rounded bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 font-medium">
                          NCM Accepted
                        </span>
                      ) : (
                        <span className="px-2 py-0.5 rounded bg-rose-500/20 border border-rose-500/40 text-rose-300 font-medium">
                          NCM Rejected (gần #{cand.ncm_pred_class})
                        </span>
                      )}
                    </div>

                    <div className="grid grid-cols-2 gap-2 text-slate-300 font-mono">
                      <div>d₀ ban đầu: {cand.initial_distance.toFixed(3)}</div>
                      <div>d_K sau tối ưu: {cand.final_distance.toFixed(3)}</div>
                    </div>

                    <div>
                      <div className="text-[11px] text-slate-400 mb-1">
                        Quỹ đạo L_adv qua {cand.loss_trace.length - 1} bước cập nhật:
                      </div>
                      <div className="flex items-end gap-1.5 h-12 bg-slate-900 p-2 rounded">
                        {cand.loss_trace.map((lv, stepIdx) => {
                          const maxL = Math.max(...cand.loss_trace, 1e-4);
                          const hPct = Math.max(10, (lv / maxL) * 100);
                          return (
                            <div key={stepIdx} className="flex-1 flex flex-col items-center gap-1 h-full justify-end">
                              <div
                                className="w-full bg-sky-500/80 rounded-t"
                                style={{ height: `${hPct}%` }}
                                title={`Bước ${stepIdx}: ${lv}`}
                              />
                            </div>
                          );
                        })}
                      </div>
                      <div className="flex justify-between text-[10px] font-mono text-slate-500 mt-1">
                        {cand.loss_trace.map((lv, stepIdx) => (
                          <span key={stepIdx}>
                            k={stepIdx}: {lv.toFixed(1)}
                          </span>
                        ))}
                      </div>
                    </div>

                    {cand.thumb_before && cand.thumb_after && (
                      <div className="grid grid-cols-2 gap-3 pt-2 border-t border-slate-800">
                        <div>
                          <img
                            src={`${API_URL}/api/research/${bundleName}/adv-image/${effectiveTask}/${cand.thumb_before}`}
                            alt="Before"
                            className="w-full h-28 object-cover rounded border border-slate-800"
                          />
                          <div className="text-[10px] text-slate-400 text-center mt-1">Ảnh gốc x^(0)</div>
                        </div>
                        <div>
                          <img
                            src={`${API_URL}/api/research/${bundleName}/adv-image/${effectiveTask}/${cand.thumb_after}`}
                            alt="After"
                            className="w-full h-28 object-cover rounded border border-slate-800"
                          />
                          <div className="text-[10px] text-slate-400 text-center mt-1">Sau K bước x^(K)</div>
                        </div>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}

