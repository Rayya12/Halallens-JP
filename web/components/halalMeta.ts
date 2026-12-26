import type { HalalLevel } from "@/lib/places/types";

export const HALAL_META: Record<HalalLevel, { heading: string; chip: string }> = {
  certified: {
    heading: "Merek bersertifikat halal",
    chip: "bg-hijau text-white",
  },
  claimed: {
    heading: "Disebut halal, belum terbukti",
    chip: "bg-kuning text-ai-950",
  },
  unknown: {
    heading: "Belum ada data halal",
    chip: "bg-[#6b7280] text-white",
  },
};

export const HALAL_ORDER: HalalLevel[] = ["certified", "claimed", "unknown"];
