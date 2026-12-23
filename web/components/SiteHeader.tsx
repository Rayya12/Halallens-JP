import Link from "next/link";

export function SiteHeader() {
  return (
    <header className="bg-ai-900 text-kami">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <Link href="/" className="flex items-baseline gap-2 rounded">
          <span className="text-lg font-extrabold tracking-tight">HalalLens</span>
          <span lang="ja" className="font-jp text-sm font-medium text-ai-300">
            ハラールレンズ
          </span>
        </Link>
        <nav aria-label="Navigasi utama" className="flex items-center gap-1 text-sm font-semibold">
          <Link
            href="/"
            className="rounded-lg px-3 py-1.5 text-ai-100 transition-colors hover:bg-ai-700 hover:text-white"
          >
            Deteksi
          </Link>
          <Link
            href="/evaluasi"
            className="rounded-lg px-3 py-1.5 text-ai-100 transition-colors hover:bg-ai-700 hover:text-white"
          >
            Evaluasi
          </Link>
        </nav>
      </div>
    </header>
  );
}
