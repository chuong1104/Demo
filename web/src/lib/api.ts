export const API_URL =
  process.env.NEXT_PUBLIC_API_URL !== undefined
    ? process.env.NEXT_PUBLIC_API_URL
    : typeof window !== "undefined" && window.location.port === "3000"
      ? "http://localhost:8000"
      : "";

export interface ClassScore {
  class_id: number;
  name: string;
  learned_at_task: number;
  distance: number;
}

export interface BundleInfo {
  name: string;
  dataset: string;
  num_tasks: number;
  available_tasks: number[];
  variants: string[];
  is_simulated: boolean;
  has_onnx: boolean;
  has_pt: boolean;
  git_commit: string;
}

export interface ImagePredictionResponse {
  bundle: string;
  task: number;
  variant: string;
  runtime: string;
  top1: ClassScore;
  topk: ClassScore[];
  is_unknown: boolean;
  threshold: number;
  latency_ms: number;
}

export interface CompareCell {
  task: number;
  variant: string;
  top1: ClassScore;
  correct: boolean | null;
}

export interface CompareMatrixResponse {
  bundle: string;
  true_class_id: number | null;
  tasks: number[];
  variants: string[];
  cells: CompareCell[];
  latency_ms: number;
}

export interface VideoJobResponse {
  job_id: string;
  status: "queued" | "processing" | "done" | "failed";
  progress: number;
  fps_video: number | null;
  sampled_frames: number;
  aggregated_top1: ClassScore | null;
  frames: {
    frame_index: number;
    timestamp_sec: number;
    top1: ClassScore;
    topk: ClassScore[];
  }[];
  error: string | null;
}

export interface DemoSample {
  filename: string;
  url: string;
  class_id: number;
  name: string;
  learned_at_task: number;
}

export async function apiGet<T>(path: string): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, { cache: "no-store" });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export async function apiPostForm<T>(path: string, fd: FormData): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, { method: "POST", body: fd });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export async function apiPostJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export function getWsPredictUrl(): string {
  const base = API_URL || (typeof window !== "undefined" ? window.location.origin : "http://localhost:8000");
  return base.replace(/^http/, "ws") + "/ws/predict";
}

