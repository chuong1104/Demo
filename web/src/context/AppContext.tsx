"use client";

import React, { createContext, useContext, useEffect, useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import { apiGet, apiPostJson, BundleInfo } from "@/lib/api";

export const DEFENSE_ROUTES = [
  { path: "/", label: "0. Tổng quan", minute: "Phút 0–1" },
  { path: "/learning/", label: "1. Quá trình học", minute: "Phút 1–3" },
  { path: "/forgetting/", label: "2. So sánh chống quên", minute: "Phút 3–5" },
  { path: "/adversarial/", label: "3. Tối ưu đối kháng & NCM", minute: "Phút 5–7" },
  { path: "/transport/", label: "4. Transport & Gaussian", minute: "Phút 7–9" },
  { path: "/recognize/", label: "5. Nhận diện ảnh", minute: "Phút 9–10" },
  { path: "/video/", label: "6. Nhận diện video", minute: "Phút 10–11" },
  { path: "/live/", label: "7. Live Webcam", minute: "Phút 11–12" },
  { path: "/cameras/", label: "8. Hệ thống Camera AI", minute: "Mở rộng Edge" },
];

interface AppState {
  bundles: BundleInfo[];
  currentBundle: BundleInfo | null;
  bundleName: string;
  setBundleName: (name: string) => void;
  task: number;
  setTask: (t: number) => void;
  variant: string;
  setVariant: (v: string) => void;
  presentationMode: boolean;
  setPresentationMode: (v: boolean) => void;
  apiOnline: boolean;
  reloadBundles: () => Promise<void>;
}

const Ctx = createContext<AppState | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [bundles, setBundles] = useState<BundleInfo[]>([]);
  const [bundleName, setBundleName] = useState<string>("cub200_demo");
  const [task, setTask] = useState<number>(10);
  const [variant, setVariant] = useState<string>("proposed");
  const [presentationMode, setPresentationMode] = useState<boolean>(false);
  const [apiOnline, setApiOnline] = useState<boolean>(true);

  const router = useRouter();
  const pathname = usePathname();

  const fetchBundles = async () => {
    try {
      const list = await apiGet<BundleInfo[]>("/api/bundles");
      setBundles(list);
      setApiOnline(true);
      if (list.length > 0) {
        const found = list.find((b) => b.name === bundleName) || list[0];
        setBundleName(found.name);
        const maxT = found.available_tasks[found.available_tasks.length - 1] || 1;
        if (!found.available_tasks.includes(task)) {
          setTask(maxT);
        }
      }
    } catch {
      setApiOnline(false);
    }
  };

  const reloadBundles = async () => {
    try {
      await apiPostJson("/api/bundles/reload", {});
      await fetchBundles();
    } catch {
      setApiOnline(false);
    }
  };

  useEffect(() => {
    fetchBundles();
  }, []);

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.body.classList.toggle("presentation-mode", presentationMode);
    }
  }, [presentationMode]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "p" || e.key === "P") {
        setPresentationMode((v) => !v);
      } else if (presentationMode && (e.key === "ArrowRight" || e.key === "ArrowLeft")) {
        const norm = pathname.endsWith("/") ? pathname : `${pathname}/`;
        const idx = DEFENSE_ROUTES.findIndex((r) => (r.path === "/" ? norm === "/" : norm === r.path));
        if (idx >= 0) {
          const nextIdx =
            e.key === "ArrowRight"
              ? Math.min(DEFENSE_ROUTES.length - 1, idx + 1)
              : Math.max(0, idx - 1);
          if (nextIdx !== idx) router.push(DEFENSE_ROUTES[nextIdx].path);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [presentationMode, pathname, router]);

  const currentBundle = bundles.find((b) => b.name === bundleName) || null;

  return (
    <Ctx.Provider
      value={{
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
      }}
    >
      {children}
    </Ctx.Provider>
  );
}

export function useApp() {
  const v = useContext(Ctx);
  if (!v) throw new Error("useApp must be used inside AppProvider");
  return v;
}

