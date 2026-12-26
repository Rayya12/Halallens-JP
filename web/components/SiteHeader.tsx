import Link from "next/link";

const NAV = [
  { key: "deteksi", href: "/", label: "Deteksi" },
  { key: "peta", href: "/peta", label: "Peta halal" },
] as const;

export function SiteHeader({ current }: { current?: (typeof NAV)[number]["key"] }) {
  return (
    <header className="bg-ai-900 text-kami">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <Link href="/" className="flex items-baseline gap-2 rounded">
          <span className="text-lg font-extrabold tracking-tight">HalalLens</span>
          <span lang="ja" className="hidden font-jp text-sm font-medium text-ai-300 sm:inline">
            ハラールレンズ
          </span>
        </Link>
        <nav aria-label="Navigasi utama" className="flex items-center gap-1 text-sm font-semibold">
          {NAV.map((item) => (
            <Link
              key={item.key}
              href={item.href}
              aria-current={current === item.key ? "page" : undefined}
              className={`whitespace-nowrap rounded-lg px-3 py-2.5 transition-colors ${
                current === item.key
                  ? "bg-ai-700 text-white"
                  : "text-ai-100 hover:bg-ai-700 hover:text-white"
              }`}
            >
              {item.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
