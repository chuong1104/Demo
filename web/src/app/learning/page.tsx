"use client";

import React, { useEffect, useState } from "react";
import { apiGet } from "@/lib/api";
import { useApp } from "@/context/AppContext";
import { IncrementalAccuracyChart } from "@/components/Charts";

interface MetricsPayload {
  run_name: string;
  dataset: string;
  num_tasks: number;
  is_simulated: boolean;
  git_commit: string;
  summary: Record<string, { a_inc: number; a_last: number }>;
  paper_benchmarks: Record<string, { a_inc: number; a_last: number }>;
  tasks: {
    task: number;
    num_seen_classes: number;
    added_classes: { class_id: number; name: string }[];
    stage2_summary: Record<string, number>;
    variants: Record<string, { overall_acc: number; old_acc: number | null; new_acc: number | null }>;
  }[];
}

export default function LearningProcessPage() {
  const { bundleName, task, setTask } = useApp();
  const [data, setData] = useState<MetricsPayload | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setErr(null);
    apiGet<MetricsPayload>(`/api/research/${bundleName}/metrics`)
      .then(setData)
      .catch((e) => setErr(String(e)));
  }, [bundleName]);

  const activeTaskObj = data?.tasks.find((t) => t.task === task) || data?.tasks[data.tasks.length - 1];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">1. Quá trình Học tăng dần theo Task (Learning Process)</h2>
        <p className="text-sm text-slate-400 mt-1">
          Theo dõi độ chính xác qua từng Task (A_t), mức duy trì lớp cũ so với lớp mới và đối chiếu độc lập với bảng số
          liệu trong bài báo.
        </p>
      </div>

      {err && <div className="p-4 rounded-lg bg-rose-950/60 border border-rose-800 text-xs text-rose-200">{err}</div>}

      {data && (
        <>
          <div className="grid gap-4 md:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="text-xs text-slate-400">Proposed – A_inc (Trung bình)</div>
              <div className="text-2xl font-bold text-sky-400 mt-1">
                {data.summary.proposed?.a_inc.toFixed(2)}%
              </div>
              <div className="text-[11px] text-slate-500 mt-1">
                {data.is_simulated ? "Nguồn: Mô phỏng UI" : "Nguồn: Run thực nghiệm Colab"}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="text-xs text-slate-400">Proposed – A_last (Task cuối)</div>
              <div className="text-2xl font-bold text-emerald-400 mt-1">
                {data.summary.proposed?.a_last.toFixed(2)}%
              </div>
              <div className="text-[11px] text-slate-500 mt-1">Sau {data.tasks.length} Task liên tiếp</div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="text-xs text-slate-400">Real-only Transport – A_last</div>
              <div className="text-2xl font-bold text-amber-400 mt-1">
                {data.summary.real_only?.a_last.toFixed(2) ?? "–"}%
              </div>
              <div className="text-[11px] text-slate-500 mt-1">Không có mẫu đối kháng hướng prototype</div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <div className="text-xs text-slate-400">No Adaptation – A_last</div>
              <div className="text-2xl font-bold text-rose-400 mt-1">
                {data.summary.no_adapt?.a_last.toFixed(2) ?? "–"}%
              </div>
              <div className="text-[11px] text-slate-500 mt-1">Minh họa quên thảm họa khi không cập nhật</div>
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-3">
            <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-white">
                  Đường cong Accuracy qua các Task ({data.is_simulated ? "Dữ liệu Mô phỏng" : "Kết quả Demo Colab"})
                </h3>
                <span className="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                  Dataset: {data.dataset.toUpperCase()}
                </span>
              </div>
              <IncrementalAccuracyChart tasks={data.tasks} />
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <h3 className="text-sm font-semibold text-white mb-1">
                Số liệu tham chiếu trong Bài báo (Table 1)
              </h3>
              <p className="text-[11px] text-slate-400 mb-3">
                Trích nguyên văn từ PDF bài báo để đối chiếu độc lập, tách biệt với run hiện tại.
              </p>
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-slate-400 border-b border-slate-800">
                    <th className="text-left py-1.5">Phương pháp</th>
                    <th className="text-right py-1.5">A_last</th>
                    <th className="text-right py-1.5">A_inc</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {Object.entries(data.paper_benchmarks || {}).map(([name, val]) => (
                    <tr key={name} className={name.includes("Ours") ? "text-sky-300 font-semibold" : "text-slate-300"}>
                      <td className="py-2 pr-2">{name}</td>
                      <td className="py-2 text-right font-mono">{val.a_last.toFixed(1)}%</td>
                      <td className="py-2 text-right font-mono">{val.a_inc.toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {activeTaskObj && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-white">
                  Chi tiết Checkpoint đang chọn: Task {activeTaskObj.task} (Tổng {activeTaskObj.num_seen_classes} lớp
                  đã học)
                </h3>
                <div className="flex flex-wrap gap-1.5">
                  {data.tasks.map((t) => (
                    <button
                      key={t.task}
                      onClick={() => setTask(t.task)}
                      className={`px-2.5 py-1 rounded text-xs ${
                        t.task === activeTaskObj.task
                          ? "bg-blue-600 text-white"
                          : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                      }`}
                    >
                      T{t.task}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid gap-4 md:grid-cols-3 text-xs">
                <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-slate-400">Old-Class vs New-Class Accuracy (Proposed)</div>
                  <div className="mt-1.5 font-mono text-sm text-slate-100">
                    Old:{" "}
                    <span className="text-sky-300">
                      {activeTaskObj.variants.proposed?.old_acc !== null
                        ? `${activeTaskObj.variants.proposed?.old_acc}%`
                        : "N/A (Task 1)"}
                    </span>{" "}
                    &bull; New: <span className="text-emerald-300">{activeTaskObj.variants.proposed?.new_acc}%</span>
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-slate-400">Tỉ lệ mẫu đối kháng được NCM chấp nhận</div>
                  <div className="mt-1.5 font-mono text-sm text-slate-100">
                    {activeTaskObj.stage2_summary?.acceptance_rate !== undefined
                      ? `${(activeTaskObj.stage2_summary.acceptance_rate * 100).toFixed(1)}% (${activeTaskObj.stage2_summary.accepted_candidates}/${activeTaskObj.stage2_summary.total_candidates})`
                      : "Không chạy ở Task 1"}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-slate-400">Độ lệch khỏi Identity ‖Φ_h − I‖_F / ‖Φ_z − I‖_F</div>
                  <div className="mt-1.5 font-mono text-sm text-slate-100">
                    {activeTaskObj.stage2_summary?.frob_phi_h_minus_I !== undefined
                      ? `${activeTaskObj.stage2_summary.frob_phi_h_minus_I} / ${activeTaskObj.stage2_summary.frob_phi_z_minus_I}`
                      : "–"}
                  </div>
                </div>
              </div>

              <div>
                <div className="text-xs text-slate-400 mb-2">
                  Các lớp mới được giới thiệu ở Task {activeTaskObj.task} ({activeTaskObj.added_classes.length} lớp,
                  không giao với Task trước):
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {activeTaskObj.added_classes.map((c) => (
                    <span
                      key={c.class_id}
                      className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-[11px] text-slate-200"
                    >
                      #{c.class_id} {c.name}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

