"use client";

import React, { useEffect, useState } from "react";
import { API_URL, apiGet, apiPostForm, CompareMatrixResponse, DemoSample } from "@/lib/api";
import { useApp } from "@/context/AppContext";

export default function ForgettingComparisonPage() {
  const { bundleName } = useApp();
  const [samples, setSamples] = useState<DemoSample[]>([]);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [trueClassId, setTrueClassId] = useState<string>("");
  const [selectedLabel, setSelectedLabel] = useState<string>("");
  const [matrix, setMatrix] = useState<CompareMatrixResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    apiGet<DemoSample[]>("/api/demo-samples")
      .then(setSamples)
      .catch(() => setSamples([]));
  }, []);

  const runCompareWithFile = async (file: File, knownClsId?: number, labelText?: string) => {
    setLoading(true);
    setErr(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("bundle", bundleName);
      const cidToUse = knownClsId !== undefined ? String(knownClsId) : trueClassId.trim();
      if (cidToUse !== "") {
        fd.append("true_class_id", cidToUse);
      }
      if (labelText) setSelectedLabel(labelText);
      const res = await apiPostForm<CompareMatrixResponse>("/api/predict/compare", fd);
      setMatrix(res);
    } catch (e) {
      setErr(String(e));
    } finally {
      setLoading(false);
    }
  };

  const handlePickSample = async (s: DemoSample) => {
    const fullUrl = `${API_URL}${s.url}`;
    setPreviewUrl(fullUrl);
    setTrueClassId(String(s.class_id));
    const resp = await fetch(fullUrl);
    const blob = await resp.blob();
    const file = new File([blob], s.filename, { type: "image/png" });
    await runCompareWithFile(file, s.class_id, `${s.name} (Học ở Task ${s.learned_at_task})`);
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setPreviewUrl(URL.createObjectURL(f));
    await runCompareWithFile(f, undefined, f.name);
  };

  const cellLookup = (t: number, v: string) =>
    matrix?.cells.find((c) => c.task === t && c.variant === v);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">
          2. Ma trận So sánh Hiện tượng Quên qua các Task (Forgetting Comparison)
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Đưa một ảnh thuộc lớp cũ (ví dụ học từ Task 1) qua toàn bộ chuỗi mô hình từ Task 1 đến Task 10 để quan sát sự
          khác biệt trực diện giữa <strong>No Adaptation</strong>, <strong>Real-only</strong> và{" "}
          <strong>Proposed</strong>.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <div>
            <div className="text-xs font-semibold text-slate-200 mb-2">
              Chọn nhanh ảnh mẫu thuộc lớp cũ (khuyến nghị khi trình bày):
            </div>
            <div className="grid grid-cols-2 gap-2">
              {samples.slice(0, 4).map((s) => (
                <button
                  key={s.filename}
                  onClick={() => handlePickSample(s)}
                  className="text-left p-2 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-800 transition text-xs"
                >
                  <div className="font-medium text-sky-300 truncate">{s.name}</div>
                  <div className="text-[10px] text-slate-400">Học ở Task {s.learned_at_task}</div>
                </button>
              ))}
            </div>
          </div>

          <div className="pt-3 border-t border-slate-800 space-y-2 text-xs">
            <label className="block text-slate-300 font-medium">Hoặc tải ảnh của bạn lên:</label>
            <input
              type="file"
              accept="image/*"
              onChange={handleUpload}
              className="block w-full text-xs text-slate-300 file:mr-3 file:py-1.5 file:px-3 file:rounded file:border-0 file:bg-blue-600 file:text-white hover:file:bg-blue-500"
            />
            <label className="block pt-1">
              <span className="text-slate-400">ID lớp thật (tùy chọn, để tô màu Đúng/Sai):</span>
              <input
                type="number"
                value={trueClassId}
                onChange={(e) => setTrueClassId(e.target.value)}
                placeholder="VD: 12"
                className="mt-1 w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-800 text-slate-200"
              />
            </label>
          </div>

          {previewUrl && (
            <div className="pt-2">
              <img src={previewUrl} alt="Test input" className="w-44 h-44 object-cover rounded-lg mx-auto border border-slate-700" />
              <div className="text-center text-xs text-slate-300 mt-2">{selectedLabel}</div>
            </div>
          )}
        </div>

        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-5 overflow-x-auto">
          {loading && <div className="text-sm text-sky-300 py-8 text-center">Đang chạy suy luận qua 10 Task...</div>}
          {err && <div className="text-xs text-rose-300 p-3 bg-rose-950/60 rounded">{err}</div>}
          {!loading && !matrix && (
            <div className="text-sm text-slate-400 py-14 text-center">
              Hãy bấm vào một <strong>ảnh mẫu Task 1</strong> ở cột bên trái để xem ma trận dự đoán qua 10 Task.
            </div>
          )}

          {matrix && (
            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>
                  Bundle: <strong className="text-slate-200">{matrix.bundle}</strong>
                </span>
                <span>Tổng thời gian quét {matrix.cells.length} cấu hình: {matrix.latency_ms.toFixed(1)} ms</span>
              </div>

              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-300">
                    <th className="py-2 px-2 text-left">Task</th>
                    {matrix.variants.map((v) => (
                      <th key={v} className="py-2 px-2 text-left">
                        {v === "proposed"
                          ? "Proposed (Real + Adv)"
                          : v === "real_only"
                            ? "Real-only Transport"
                            : "No Adaptation"}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {matrix.tasks.map((t) => (
                    <tr key={t}>
                      <td className="py-2 px-2 font-mono text-slate-300 whitespace-nowrap">Task {t}</td>
                      {matrix.variants.map((v) => {
                        const cell = cellLookup(t, v);
                        if (!cell) return <td key={v} className="py-2 px-2">–</td>;
                        const badgeCls =
                          cell.correct === true
                            ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-200"
                            : cell.correct === false
                              ? "bg-rose-500/15 border-rose-500/40 text-rose-200"
                              : "bg-slate-800/80 border-slate-700 text-slate-200";
                        return (
                          <td key={v} className="py-1.5 px-2">
                            <div className={`px-2.5 py-1.5 rounded border ${badgeCls}`}>
                              <div className="font-medium truncate max-w-[180px]">{cell.top1.name}</div>
                              <div className="text-[10px] opacity-80 font-mono">
                                D={cell.top1.distance.toFixed(3)} &bull; Lớp #{cell.top1.class_id}
                              </div>
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

