import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "HalalLens-JP — Deteksi Hidangan Jepang",
  description:
    "Deteksi 24 hidangan Jepang dengan YOLOv11 dan cek status kehalalannya.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="id" className="h-full antialiased">
      <body className="min-h-full bg-zinc-50 text-zinc-900">{children}</body>
    </html>
  );
}
