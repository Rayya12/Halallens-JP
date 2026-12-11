import type { Metadata, Viewport } from "next";
import { Noto_Sans_JP, Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";

// Font dimuat lewat next/font (bawaan Next.js), tanpa paket npm tambahan.
const jakarta = Plus_Jakarta_Sans({ subsets: ["latin"], variable: "--font-jakarta" });
const notoJp = Noto_Sans_JP({ weight: ["500", "700"], preload: false, variable: "--font-noto-jp" });

export const metadata: Metadata = {
  title: "HalalLens-JP: cek hidangan Jepang dari foto",
  description:
    "Foto hidangan Jepang, lalu lihat mana yang umumnya berbahan babi, mana yang perlu ditanyakan ke pelayan.",
};

export const viewport: Viewport = {
  themeColor: "#18264a",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="id" className={`${jakarta.variable} ${notoJp.variable} antialiased`}>
      <body className="min-h-dvh bg-kami text-ai-950">{children}</body>
    </html>
  );
}
