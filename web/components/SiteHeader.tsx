import Link from "next/link";

export function SiteHeader() {
  return (
    <header className="bg-ai-900 text-kami">
      <div className="mx-auto flex max-w-6xl items-center gap-4 px-4 py-3 sm:px-6">
        <Link href="/" className="flex items-baseline gap-2 rounded">
          <span className="text-lg font-extrabold tracking-tight">HalalLens</span>
          <span lang="ja" className="font-jp text-sm font-medium text-ai-300">
            ハラールレンズ
          </span>
        </Link>
      </div>
    </header>
  );
}
