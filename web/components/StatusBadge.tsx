import type { HalalStatus } from "@/lib/halal/types";

interface StatusBadgeProps {
  status: HalalStatus;
  uncertain?: boolean;
}

const BADGE_STYLES: Record<HalalStatus, string> = {
  MERAH: "bg-red-100 text-red-800 border-red-300",
  KUNING: "bg-amber-100 text-amber-800 border-amber-300",
  HIJAU: "bg-emerald-100 text-emerald-800 border-emerald-300",
};

const STATUS_LABELS: Record<HalalStatus, string> = {
  MERAH: "MERAH · Mengandung Babi / Haram",
  KUNING: "KUNING · Perlu Dicek",
  HIJAU: "HIJAU · Bahan Dasar Aman",
};

export function StatusBadge({ status, uncertain = false }: StatusBadgeProps) {
  const isGrayUncertain = uncertain && status !== "MERAH";
  const styleClass = isGrayUncertain
    ? "bg-zinc-200 text-zinc-800 border-zinc-400"
    : BADGE_STYLES[status];

  const label = isGrayUncertain
    ? `${STATUS_LABELS[status]} (Tidak Yakin)`
    : STATUS_LABELS[status];

  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${styleClass}`}
    >
      {label}
    </span>
  );
}
