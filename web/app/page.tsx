import Link from "next/link";
import { DetectWorkbench } from "@/components/DetectWorkbench";

export default function Home() {
  return (
    <main className="mx-auto min-h-screen w-full max-w-5xl px-4 py-8 sm:px-6">
      <header className="mb-6 flex flex-wrap items-center justify-between gap-3 border-b border-zinc-200 pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-zinc-900">
            HalalLens-JP
          </h1>
          <p className="text-sm text-zinc-600">
            Deteksi 24 hidangan Jepang (YOLOv11) dan cek status kehalalannya
          </p>
        </div>
        <Link
          href="/evaluasi"
          className="rounded-lg border border-zinc-300 bg-white px-3.5 py-2 text-sm font-medium text-zinc-800 hover:bg-zinc-50 transition-colors"
        >
          Lihat Evaluasi Model
        </Link>
      </header>

      <DetectWorkbench />
    </main>
  );
}
