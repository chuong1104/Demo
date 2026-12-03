"use client";

import React, { useEffect, useState } from "react";
import { API_URL, apiGet, apiPostForm, DemoSample, ImagePredictionResponse } from "@/lib/api";
import { useApp } from "@/context/AppContext";
import { DistanceBarChart } from "@/components/Charts";

export default function ImageRecognitionPage() {
  const { bundleName, currentBundle, task, setTask, variant } = useApp();
  const [samples, setSamples] = useState<DemoSample[]>([]);
  const [currentFile, setCurrentFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [pred, setPred] = useState<ImagePredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    apiGet<DemoSample[]>("/api/demo-samples")
      .then(setSamples)
      .catch(() => setSamples([]));
  }, []);

  const runInfer = async (file: File, tOverride?: number) => {
    setLoading(true);
    setErr(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("bundle", bundleName);
      fd.append("task", String(tOverride ?? task));
      fd.append("variant", variant);
      fd.append("topk", "5");
      const res = await apiPostForm<ImagePredictionResponse>("/api/predict/image", fd);
      setPred(res);
    } catch (e) {
      setErr(String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (currentFile) {
      runInfer(currentFile);
    }
  }, [bundleName, task, variant]);

  const onPickSample = async (s: DemoSample) => {
    const url = `${API_URL}${s.url}`;
    setPreview(url);
    const r = await fetch(url);
    const blob = await r.blob();
    const f = new File([blob], s.filename, { type: "image/png" });
    setCurrentFile(f);
    await runInfer(f);
  };

  const onUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setPreview(URL.createObjectURL(f));
    setCurrentFile(f);
    await runInfer(f);
  };

  const maxTask =
    currentBundle?.available_tasks[currentBundle.available_tasks.length - 1] || 10;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">
          5. Nhận diện Ảnh bằng Bộ phân loại Mahalanobis (Image Recognition)
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Chuẩn hóa đặc trưng <code className="text-blue-300">ẑ_t(x)</code> và tính khoảng cách Mahalanobis nhận biết
          hiệp phương sai tới toàn bộ lớp đã thấy tính đến Task đang chọn.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <div className="text-xs font-semibold text-slate-200">Thư viện ảnh mẫu (chạy offline không cần mạng):</div>
          <div className="grid grid-cols-3 gap-2">
            {samples.map((s) => (
              <button
                key={s.filename}
                onClick={() => onPickSample(s)}
                className="p-2 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-800 text-left text-xs transition"
              >
                <div className="font-medium text-sky-300 truncate">{s.name}</div>
                <div className="text-[10px] text-slate-400">Task {s.learned_at_task}</div>
              </button>
            ))}
          </div>

          <div className="pt-3 border-t border-slate-800 space-y-2">
            <label className="block text-xs text-slate-300 font-medium">Tải ảnh thực tế từ máy tính:</label>
            <input
              type="file"
              accept="image/*"
              onChange={onUpload}
              className="block w-full text-xs text-slate-300 file:mr-3 file:py-1.5 file:px-3 file:rounded file:border-0 file:bg-blue-600 file:text-white hover:file:bg-blue-500"
            />
          </div>

          <div className="pt-2 space-y-1.5">
            <div className="flex justify-between text-xs">
              <span className="text-slate-300">Thanh trượt chọn Checkpoint: Task {task}</span>
              <span className="text-slate-500">1 &rarr; {maxTask}</span>
            </div>
            <input
              type="range"
              min={1}
              max={maxTask}
              value={task}
              onChange={(e) => setTask(Number(e.target.value))}
              className="w-full accent-blue-500"
            />
          </div>

          {preview && (
            <div className="pt-2">
              <img
                src={preview}
                alt="Selected"
                className="max-h-64 mx-auto rounded-xl border border-slate-700 object-contain"
              />
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          {loading && <div className="text-sm text-sky-300 py-12 text-center">Đang trích xuất đặc trưng & phân loại...</div>}
          {err && <div className="text-xs text-rose-300 p-3 bg-rose-950/60 rounded">{err}</div>}
          {!loading && !pred && (
            <div className="text-sm text-slate-400 py-16 text-center">
              Chọn một ảnh mẫu hoặc tải ảnh lên để xem kết quả Top-5 khoảng cách Mahalanobis.
            </div>
          )}

          {pred && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-800">
                <div>
                  <div className="text-xs text-slate-400">Nhãn dự đoán gần nhất (Top-1)</div>
                  <div className="text-2xl font-bold text-white mt-0.5">{pred.top1.name}</div>
                  <div className="text-xs text-slate-400 mt-1">
                    Được học từ <strong className="text-slate-200">Task {pred.top1.learned_at_task}</strong> &bull; Lớp
                    #{pred.top1.class_id}
                  </div>
                </div>
                <div className="text-right space-y-1">
                  {pred.is_unknown ? (
                    <span className="inline-block px-2.5 py-1 rounded bg-amber-500/20 border border-amber-500/40 text-amber-300 text-xs font-medium">
                      Cảnh báo Open-set: Unknown
                    </span>
                  ) : (
                    <span className="inline-block px-2.5 py-1 rounded bg-emerald-500/20 border border-emerald-500/40 text-emerald-300 text-xs font-medium">
                      Known Class (In-Distribution)
                    </span>
                  )}
                  <div className="text-[11px] font-mono text-slate-400">
                    Runtime: {pred.runtime} &bull; {pred.latency_ms.toFixed(1)} ms
                  </div>
                </div>
              </div>

              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Top-5 lớp có khoảng cách Mahalanobis nhỏ nhất
                </h3>
                <DistanceBarChart items={pred.topk} threshold={pred.threshold} />
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

