import type { Metadata } from "next";
import "./globals.css";
import { AppProvider } from "@/context/AppContext";
import { AppShell } from "@/components/AppShell";

export const metadata: Metadata = {
  title: "EFCIL Demo – Identity-Regularized Transport",
  description:
    "Hệ thống trực quan hóa Exemplar-Free Class-Incremental Learning & Nhận diện Ảnh/Video/Camera AI",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="vi">
      <body>
        <AppProvider>
          <AppShell>{children}</AppShell>
        </AppProvider>
      </body>
    </html>
  );
}

