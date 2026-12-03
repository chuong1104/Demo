"use client";

import React, { useEffect, useState } from "react";
import { apiGet, apiPostJson } from "@/lib/api";
import { useApp } from "@/context/AppContext";

interface CameraDevice {
  camera_id: string;
  name: string;
  source: string;
  location: string;
  bundle: string;
  task: number;
  runtime: string;
  status: string;
  last_seen: string;
}

interface CameraEvent {
  event_id: string;
  camera_id: string;
  timestamp: string;
  top1_name: string;
  class_id: number;
  distance: number;
  is_unknown: boolean;
  assigned_new_label: string | null;
}

export default function EdgeCamerasPage() {
  const { bundleName, task } = useApp();
  const [cameras, setCameras] = useState<CameraDevice[]>([]);
  const [events, setEvents] = useState<CameraEvent[]>([]);
  const [manifest, setManifest] = useState<any>(null);
  const [labelInputs, setLabelInputs] = useState<Record<string, string>>({});
  const [msg, setMsg] = useState<string | null>(null);

  const loadAll = async () => {
    const [cams, evts, mf] = await Promise.all([
      apiGet<CameraDevice[]>("/api/cameras"),
      apiGet<CameraEvent[]>("/api/cameras/events"),
      apiGet<any>(`/api/cameras/ota/manifest?bundle=${bundleName}&task=${task}`),
    ]);
    setCameras(cams);
    setEvents(evts);
    setManifest(mf);
  };

  useEffect(() => {
    loadAll().catch(() => {});
  }, [bundleName, task]);

  const handleOtaPush = async (camId: string) => {
    await apiPostJson(`/api/cameras/${camId}/ota-push?bundle=${bundleName}&task=${task}`, {});
    setMsg(`Đã phát lệnh cập nhật OTA (${bundleName} / Task ${task}) tới thiết bị ${camId}.`);
    await loadAll();
  };

  const handleAssignUnknown = async (evtId: string) => {
    const val = (labelInputs[evtId] || "").trim();
    if (!val) return;
    await apiPostJson(`/api/cameras/events/${evtId}/assign-label`, { new_class_name: val });
    setMsg(`Đã gán nhãn lớp mới "${val}" cho sự kiện ${evtId} -> sẵn sàng đưa vào Task EFCIL kế tiếp.`);
    await loadAll();
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">
          8. Quản trị Thiết bị Camera AI & Vòng lặp Học tăng dần Edge–Cloud [Định hướng Mở rộng]
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Minh họa kiến trúc tích hợp phần cứng (Jetson Orin / Raspberry Pi + Hailo): thiết bị biên chạy ONNX/TensorRT,
          phát hiện đối tượng lạ (Unknown), gửi dữ liệu lớp mới lên Cloud huấn luyện Task tiếp theo và nhận Bundle mới
          qua OTA.
        </p>
      </div>

      {msg && (
        <div className="p-3 rounded-lg bg-emerald-950/60 border border-emerald-700 text-xs text-emerald-200">{msg}</div>
      )}

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white">Danh sách Node Camera AI ở Biên</h3>
          <div className="space-y-3">
            {cameras.map((c) => (
              <div
                key={c.camera_id}
                className="p-4 rounded-lg bg-slate-950 border border-slate-800 flex flex-wrap items-center justify-between gap-3 text-xs"
              >
                <div className="space-y-1">
                  <div className="font-semibold text-slate-100 flex items-center gap-2">
                    <span className="w-2 h-2 rounded-full bg-emerald-400" />
                    {c.name}
                  </div>
                  <div className="text-slate-400 font-mono">
                    {c.source} &bull; Runtime: <span className="text-sky-300">{c.runtime}</span>
                  </div>
                  <div className="text-slate-400">
                    Đang chạy: <strong className="text-white">{c.bundle}</strong> (Task {c.task})
                  </div>
                </div>
                <button
                  onClick={() => handleOtaPush(c.camera_id)}
                  className="px-3 py-1.5 rounded bg-blue-600 hover:bg-blue-500 text-white font-medium transition"
                >
                  Cập nhật OTA &rarr; Task {task}
                </button>
              </div>
            ))}
          </div>

          {manifest && (
            <div className="pt-3 border-t border-slate-800 text-xs space-y-2">
              <div className="font-semibold text-slate-200">
                OTA Bundle Manifest kiểm tra toàn vẹn SHA-256 ({bundleName} / Task {task}):
              </div>
              <pre className="p-3 rounded bg-slate-950 border border-slate-800 font-mono text-[11px] text-slate-300 overflow-x-auto max-h-48">
                {JSON.stringify(manifest, null, 2)}
              </pre>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white">
            Nhật ký Sự kiện từ Camera & Hàng đợi Gán nhãn Lớp mới (Unknown Queue)
          </h3>
          <div className="space-y-3 text-xs">
            {events.map((ev) => (
              <div key={ev.event_id} className="p-3.5 rounded-lg bg-slate-950 border border-slate-800 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-slate-400">
                    [{ev.camera_id}] {ev.timestamp}
                  </span>
                  {ev.is_unknown ? (
                    <span className="px-2 py-0.5 rounded bg-amber-500/20 border border-amber-500/40 text-amber-300">
                      Unknown (D={ev.distance.toFixed(3)})
                    </span>
                  ) : (
                    <span className="px-2 py-0.5 rounded bg-emerald-500/20 border border-emerald-500/40 text-emerald-300">
                      Known (D={ev.distance.toFixed(3)})
                    </span>
                  )}
                </div>
                <div className="text-slate-200 font-medium">{ev.top1_name}</div>

                {ev.is_unknown && (
                  <div className="pt-2 border-t border-slate-800 flex flex-wrap items-center gap-2">
                    {ev.assigned_new_label ? (
                      <span className="text-emerald-300">
                        Đã gán nhãn lớp mới cho Task kế tiếp: <strong>{ev.assigned_new_label}</strong>
                      </span>
                    ) : (
                      <>
                        <input
                          type="text"
                          placeholder="Nhập tên loài mới cho Task T+1..."
                          value={labelInputs[ev.event_id] || ""}
                          onChange={(e) =>
                            setLabelInputs((p) => ({ ...p, [ev.event_id]: e.target.value }))
                          }
                          className="flex-1 px-2.5 py-1 rounded bg-slate-900 border border-slate-700 text-slate-100"
                        />
                        <button
                          onClick={() => handleAssignUnknown(ev.event_id)}
                          className="px-3 py-1 rounded bg-amber-600 hover:bg-amber-500 text-white font-medium"
                        >
                          Đưa vào Task T+1
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

