"use client";

import React, { useEffect, useRef, useState } from "react";
import { ClassScore, getWsPredictUrl } from "@/lib/api";
import { useApp } from "@/context/AppContext";
import { DistanceBarChart } from "@/components/Charts";

interface LiveResult {
  frame_id: number;
  top1: ClassScore;
  topk: ClassScore[];
  is_unknown: boolean;
  threshold: number;
  runtime: string;
  latency_ms: number;
}

export default function LiveCameraPage() {
  const { bundleName, task, variant } = useApp();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [running, setRunning] = useState(false);
  const [emaAlpha, setEmaAlpha] = useState(0.35);
  const [live, setLive] = useState<LiveResult | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const stopCamera = () => {
    setRunning(false);
    wsRef.current?.close();
    wsRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
  };

  const startCamera = async () => {
    setErr(null);
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = media;
      if (videoRef.current) {
        videoRef.current.srcObject = media;
        await videoRef.current.play();
      }

      const ws = new WebSocket(getWsPredictUrl());
      wsRef.current = ws;
      setRunning(true);

      const sendNextFrame = () => {
        const v = videoRef.current;
        const c = canvasRef.current;
        if (!v || !c || ws.readyState !== WebSocket.OPEN || v.videoWidth === 0) return;
        c.width = 320;
        c.height = Math.round((320 * v.videoHeight) / v.videoWidth);
        const ctx = c.getContext("2d");
        if (!ctx) return;
        ctx.drawImage(v, 0, 0, c.width, c.height);
        c.toBlob(
          (blob) => {
            if (blob && ws.readyState === WebSocket.OPEN) {
              ws.send(blob);
            }
          },
          "image/jpeg",
          0.78
        );
      };

      ws.onopen = () => {
        ws.send(JSON.stringify({ bundle: bundleName, task, variant, ema_alpha: emaAlpha }));
        setTimeout(sendNextFrame, 120);
      };

      ws.onmessage = (ev) => {
        const parsed = JSON.parse(ev.data);
        if (parsed.error) {
          setErr(parsed.error);
          stopCamera();
          return;
        }
        setLive(parsed);
        // Cơ chế backpressure: chỉ gửi frame mới sau khi server xử lý xong frame trước
        requestAnimationFrame(sendNextFrame);
      };

      ws.onerror = () => {
        setErr("Lỗi kết nối WebSocket /ws/predict tới FastAPI.");
        stopCamera();
      };
    } catch (ex) {
      setErr(
        `Không mở được webcam (${String(ex)}). Lưu ý: trình duyệt chỉ cấp quyền webcam trên localhost hoặc HTTPS.`
      );
      stopCamera();
    }
  };

  useEffect(() => {
    if (running && wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ bundle: bundleName, task, variant, ema_alpha: emaAlpha }));
    }
  }, [bundleName, task, variant, emaAlpha, running]);

  useEffect(() => {
    return () => stopCamera();
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">
          7. Nhận diện Webcam Thời gian thực qua WebSocket [Mở rộng Demo]
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Truyền luồng JPEG nhị phân có kiểm soát hàng đợi (backpressure) và làm mượt khoảng cách bằng trung bình trượt
          mũ (EMA) để chống nhấp nháy nhãn.
        </p>
      </div>

      {err && <div className="p-4 rounded bg-rose-950/60 border border-rose-800 text-xs text-rose-200">{err}</div>}

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            {!running ? (
              <button
                onClick={startCamera}
                className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-medium"
              >
                Bật Webcam & Kết nối WebSocket
              </button>
            ) : (
              <button
                onClick={stopCamera}
                className="px-4 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-sm font-medium"
              >
                Dừng Webcam
              </button>
            )}

            <label className="text-xs flex items-center gap-2 text-slate-300">
              <span>Hệ số EMA α = {emaAlpha.toFixed(2)}</span>
              <input
                type="range"
                min={0.1}
                max={1.0}
                step={0.05}
                value={emaAlpha}
                onChange={(e) => setEmaAlpha(Number(e.target.value))}
                className="accent-blue-500"
              />
            </label>
          </div>

          <div className="relative rounded-xl overflow-hidden bg-slate-950 border border-slate-800 aspect-video flex items-center justify-center">
            <video ref={videoRef} muted playsInline className="w-full h-full object-cover" />
            <canvas ref={canvasRef} className="hidden" />
            {!running && <span className="absolute text-xs text-slate-500">Webcam đang tắt</span>}
            {running && live && (
              <div className="absolute left-3 top-3 rounded-lg bg-slate-950/80 backdrop-blur px-3 py-2 border border-slate-700">
                <div className="text-sm font-bold text-sky-300">
                  {live.is_unknown ? `Unknown (${live.top1.name}?)` : live.top1.name}
                </div>
                <div className="text-[11px] font-mono text-slate-300">
                  D={live.top1.distance.toFixed(3)} &bull; {live.latency_ms.toFixed(1)} ms &bull; Frame #{live.frame_id}
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <h3 className="text-sm font-semibold text-white mb-2">Phân bố Khoảng cách Mahalanobis Trực tiếp</h3>
          {live ? (
            <DistanceBarChart items={live.topk} threshold={live.threshold} />
          ) : (
            <div className="text-xs text-slate-400 py-16 text-center">
              Bật webcam để quan sát điểm số phân loại thời gian thực (có thể giơ ảnh loài chim trên điện thoại trước
              camera).
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

