"use client";

import React, { useState } from "react";
import { apiGet, apiPostForm, VideoJobResponse } from "@/lib/api";
import { useApp } from "@/context/AppContext";
import { DistanceBarChart } from "@/components/Charts";

export default function VideoRecognitionPage() {
  const { bundleName, task, variant } = useApp();
  const [job, setJob] = useState<VideoJobResponse | null>(null);
  const [fpsSample, setFpsSample] = useState<string>("1.0");
  const [selectedFrameIdx, setSelectedFrameIdx] = useState<number>(0);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const pollJob = async (jid: string) => {
    for (let i = 0; i < 120; i++) {
      const res = await apiGet<VideoJobResponse>(`/api/video/jobs/${jid}`);
      setJob(res);
      if (res.status === "done" || res.status === "failed") {
        setSelectedFrameIdx(0);
        return;
      }
      await new Promise((r) => setTimeout(r, 700));
    }
  };

  const handleUploadVideo = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setErr(null);
    setVideoPreviewUrl(URL.createObjectURL(f));
    try {
      const fd = new FormData();
      fd.append("file", f);
      fd.append("bundle", bundleName);
      fd.append("task", String(task));
      fd.append("variant", variant);
      fd.append("fps_sample", fpsSample);
      const created = await apiPostForm<VideoJobResponse>("/api/video/jobs", fd);
      setJob(created);
      await pollJob(created.job_id);
    } catch (ex) {
      setErr(String(ex));
    }
  };

  const handleSimulateClip = async () => {
    setErr(null);
    setVideoPreviewUrl(null);
    try {
      const fd = new FormData();
      fd.append("bundle", bundleName);
      fd.append("task", String(task));
      fd.append("variant", variant);
      const res = await apiPostForm<VideoJobResponse>("/api/video/demo-clip", fd);
      setJob(res);
      setSelectedFrameIdx(0);
    } catch (ex) {
      setErr(String(ex));
    }
  };

  const curFrame = job?.frames?.[selectedFrameIdx];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">
          6. Nhận diện Video qua Lấy mẫu Frame & Tổng hợp Median [Mở rộng Demo]
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Giải mã video bằng OpenCV, suy luận theo lô (batch inference) cho từng timestamp và tổng hợp mức video bằng{" "}
          <code className="text-blue-300">S_c(V) = median_i D_c(x_i)</code>.
        </p>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4 text-xs">
          <button
            onClick={handleSimulateClip}
            className="w-full py-2.5 px-3 rounded-lg bg-blue-600 hover:bg-blue-500 text-white font-medium transition"
          >
            Chạy thử Clip mẫu 12 giây (tức thì)
          </button>

          <div className="pt-3 border-t border-slate-800 space-y-2">
            <label className="block font-medium text-slate-200">Tải file video MP4 / AVI:</label>
            <input
              type="file"
              accept="video/*"
              onChange={handleUploadVideo}
              className="block w-full text-slate-300 file:mr-3 file:py-1.5 file:px-3 file:rounded file:border-0 file:bg-slate-800 file:text-slate-100 hover:file:bg-slate-700"
            />
            <label className="block pt-1">
              <span className="text-slate-400">Tần suất lấy mẫu (frame/giây):</span>
              <input
                type="number"
                step="0.5"
                min="0.5"
                max="5"
                value={fpsSample}
                onChange={(e) => setFpsSample(e.target.value)}
                className="mt-1 w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-800 text-slate-100"
              />
            </label>
          </div>

          {videoPreviewUrl && (
            <video src={videoPreviewUrl} controls className="w-full rounded-lg border border-slate-800 mt-2" />
          )}

          <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 text-[11px] text-slate-400">
            <strong>Lưu ý phạm vi khoa học:</strong> Bài báo xử lý ảnh tĩnh. Phần video này lấy frame có cùng ontology
            đối tượng (loài chim) để chứng minh khả năng tích hợp vào luồng hình ảnh liên tục, không tuyên bố là mô hình
            temporal action recognition.
          </div>
        </div>

        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          {err && <div className="p-3 rounded bg-rose-950/60 text-xs text-rose-200">{err}</div>}
          {job && job.status === "processing" && (
            <div className="py-10 text-center space-y-2">
              <div className="text-sm text-sky-300">
                Đang xử lý batch frame... {(job.progress * 100).toFixed(0)}%
              </div>
              <div className="w-64 mx-auto h-2 bg-slate-800 rounded overflow-hidden">
                <div className="h-full bg-sky-500" style={{ width: `${job.progress * 100}%` }} />
              </div>
            </div>
          )}
          {job && job.status === "failed" && (
            <div className="p-4 rounded bg-rose-950/60 border border-rose-800 text-xs text-rose-200">{job.error}</div>
          )}

          {job && job.status === "done" && job.aggregated_top1 && (
            <>
              <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-xs text-slate-400">Nhãn tổng hợp toàn Video (Median Mahalanobis)</div>
                  <div className="text-xl font-bold text-emerald-400 mt-0.5">{job.aggregated_top1.name}</div>
                </div>
                <div className="text-xs font-mono text-slate-400">
                  Số frame lấy mẫu: {job.sampled_frames} &bull; Median D ={" "}
                  {job.aggregated_top1.distance.toFixed(4)}
                </div>
              </div>

              <div>
                <div className="text-xs font-medium text-slate-300 mb-2">
                  Timeline dự đoán theo từng giây (bấm vào mốc thời gian để xem Top-5 của frame đó):
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {job.frames.map((fr, idx) => {
                    const matchAgg = fr.top1.class_id === job.aggregated_top1?.class_id;
                    return (
                      <button
                        key={fr.frame_index}
                        onClick={() => setSelectedFrameIdx(idx)}
                        className={`px-2.5 py-1.5 rounded border text-xs font-mono transition ${
                          idx === selectedFrameIdx
                            ? "bg-blue-600 border-blue-400 text-white"
                            : matchAgg
                              ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-200"
                              : "bg-amber-500/15 border-amber-500/40 text-amber-200"
                        }`}
                      >
                        {fr.timestamp_sec.toFixed(1)}s
                      </button>
                    );
                  })}
                </div>
              </div>

              {curFrame && (
                <div className="pt-3 border-t border-slate-800">
                  <div className="text-xs text-slate-300 font-semibold">
                    Chi tiết tại t = {curFrame.timestamp_sec.toFixed(1)}s &rarr; Top-1: {curFrame.top1.name}
                  </div>
                  <DistanceBarChart items={curFrame.topk} />
                </div>
              )}
            </>
          )}

          {!job && (
            <div className="py-16 text-center text-sm text-slate-400">
              Bấm <strong>Chạy thử Clip mẫu 12 giây</strong> hoặc tải một file video để xem timeline nhận diện.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

