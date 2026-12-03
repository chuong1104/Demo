"use client";

import React from "react";
import Link from "next/link";
import { ArrowRight, CheckCircle2, Cpu, Database, Lock, Sparkles } from "lucide-react";
import { useApp } from "@/context/AppContext";

const PIPELINE_STEPS = [
  {
    stage: "Stage I",
    title: "Representation Learning (theo AdaGauss)",
    desc: "Huấn luyện ResNet-18 (d=512) + Affine Projector (S=64) chỉ trên ảnh của Task hiện tại D_t, kết hợp Cross-Entropy, Knowledge Distillation và Anti-Collapse.",
  },
  {
    stage: "Stage II.1",
    title: "Candidate Selection & Prototype Adversarial",
    desc: "Chọn r ảnh hiện tại gần prototype lớp cũ μ_c^{t-1} nhất dưới mô hình cũ, cập nhật pixel bằng normalized gradient descent rồi lọc qua bộ phân loại NCM.",
  },
  {
    stage: "Stage II.2",
    title: "Identity-Regularized Linear Transport",
    desc: "Kết hợp ảnh thật và mẫu đối kháng được chấp nhận để giải nghiệm đóng Φ_h (512×512) và Φ_z (64×64) với phạt chuẩn Frobenius hướng về ma trận đơn vị I.",
  },
  {
    stage: "Stage II.3",
    title: "Moment-Specific Adaptation & Mahalanobis",
    desc: "Cập nhật mean qua không gian backbone + projector hiện tại (m_c^t = m_c^{t-1}Φ_h), cập nhật giải tích covariance Σ_c^t = Φ_zᵀ Σ_c^{t-1} Φ_z không cần lấy mẫu lại.",
  },
];

export default function OverviewPage() {
  const { currentBundle, task, variant } = useApp();

  return (
    <div className="space-y-7">
      <section className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 via-slate-900 to-blue-950/40 p-6 lg:p-8">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-500/15 border border-blue-500/30 text-blue-300 text-xs font-medium">
          <Sparkles className="w-3.5 h-3.5" />
          Exemplar-Free Class-Incremental Learning (EFCIL)
        </div>
        <h2 className="text-2xl lg:text-3xl font-bold text-white mt-3">
          Identity-Regularized Transport cho Thích nghi Thống kê Gaussian
        </h2>
        <p className="text-slate-300 mt-3 max-w-4xl leading-relaxed text-sm lg:text-base">
          Hệ thống minh họa cách mô hình học tuần tự các nhóm lớp mới qua từng Task mà{" "}
          <strong className="text-white">tuyệt đối không lưu trữ lại ảnh huấn luyện cũ</strong>. Khi không gian đặc
          trưng trôi dạt (representation drift), hệ thống ước lượng hai phép biến đổi tuyến tính được chính quy hóa về
          ma trận đơn vị để bảo toàn vùng không gian ít quan sát và cập nhật giải tích các thống kê Gaussian{" "}
          <code className="text-blue-300">(m_c, μ_c, Σ_c)</code>.
        </p>

        <div className="flex flex-wrap gap-3 mt-5">
          <Link
            href="/forgetting/"
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium transition"
          >
            Xem ngay So sánh Chống quên <ArrowRight className="w-4 h-4" />
          </Link>
          <Link
            href="/recognize/"
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-100 text-sm font-medium transition"
          >
            Thử Nhận diện Ảnh loài chim
          </Link>
          <Link
            href="/learning/"
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-100 text-sm font-medium transition"
          >
            Xem Đường cong Học tăng dần
          </Link>
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex items-center gap-2 text-emerald-400 text-sm font-semibold">
            <Lock className="w-4 h-4" /> Bảo vệ quyền riêng tư (Zero Exemplars)
          </div>
          <p className="text-xs text-slate-400 mt-2 leading-relaxed">
            Không lưu ảnh lịch sử hay mẫu đối kháng giữa các Task. Bộ nhớ thống kê cho 200 lớp chỉ tốn{" "}
            <code className="text-slate-200">O(|C|(d + S + S²)) ≈ 3.7 MB</code> (float32).
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex items-center gap-2 text-sky-400 text-sm font-semibold">
            <Database className="w-4 h-4" /> Tách biệt không gian Mean & Covariance
          </div>
          <p className="text-xs text-slate-400 mt-2 leading-relaxed">
            Mean được vận chuyển trong không gian backbone 512 chiều rồi chiếu qua projector hiện tại; Covariance được
            cập nhật giải tích trực tiếp ở không gian 64 chiều, loại bỏ nhiễu lấy mẫu lại Gaussian.
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex items-center gap-2 text-amber-400 text-sm font-semibold">
            <Cpu className="w-4 h-4" /> Sẵn sàng cho Camera AI ở biên
          </div>
          <p className="text-xs text-slate-400 mt-2 leading-relaxed">
            Mỗi Task xuất ra một <strong>Model Bundle</strong> độc lập gồm ONNX + tham số Mahalanobis tính sẵn{" "}
            <code className="text-slate-200">(μ̂_c, R_c⁻¹)</code>, chạy nhẹ trên CPU, Jetson hoặc Raspberry Pi.
          </p>
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-6">
        <h3 className="text-lg font-semibold text-white mb-4">Luồng xử lý 2 giai đoạn của phương pháp</h3>
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          {PIPELINE_STEPS.map((s) => (
            <div key={s.title} className="rounded-lg border border-slate-800 bg-slate-950/70 p-4 flex flex-col">
              <span className="text-[11px] font-mono uppercase text-blue-400">{s.stage}</span>
              <h4 className="text-sm font-semibold text-slate-100 mt-1">{s.title}</h4>
              <p className="text-xs text-slate-400 mt-2 leading-relaxed flex-1">{s.desc}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 flex flex-wrap items-center justify-between gap-4 text-xs">
        <div className="flex items-center gap-2 text-slate-300">
          <CheckCircle2 className="w-4 h-4 text-emerald-400" />
          <span>
            Trạng thái phiên hiện tại: Bundle <strong className="text-white">{currentBundle?.name || "..."}</strong>{" "}
            &bull; Checkpoint <strong className="text-white">Task {task}</strong> &bull; Chế độ{" "}
            <strong className="text-white">{variant}</strong>
          </span>
        </div>
        <div className="text-slate-400">
          Phân biệt rõ: Video, Live Webcam, Open-set & OTA Camera là <strong>phần mở rộng kỹ thuật của đồ án</strong>{" "}
          trên nền bộ phân loại ảnh của bài báo.
        </div>
      </section>
    </div>
  );
}

