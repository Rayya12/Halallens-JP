import type { HalalStatus } from "@/lib/halal/types";

/** Teks dan warna tiap status, dipakai bersama oleh semua komponen UI. */
export const STATUS_META: Record<
  HalalStatus,
  {
    short: string;
    verdict: string;
    advice: string;
    stroke: string;
    chip: string;
    panel: string;
    dot: string;
  }
> = {
  MERAH: {
    short: "Umumnya berbabi",
    verdict: "Ada hidangan yang umumnya berbahan babi.",
    advice:
      "Hindari hidangan bertanda merah. Hidangan kuning tetap perlu ditanyakan ke pelayan.",
    stroke: "#b8322a",
    chip: "bg-merah text-white",
    panel: "bg-merah text-white",
    dot: "bg-merah text-white",
  },
  KUNING: {
    short: "Tanya dulu",
    verdict: "Tanyakan dulu ke pelayan sebelum makan.",
    advice:
      "Bahan hidangan kuning bisa berbeda tiap restoran, misalnya memakai mirin, sake, atau kaldu babi.",
    stroke: "#e2a72e",
    chip: "bg-kuning text-kuning-ink",
    panel: "bg-kuning text-ai-950",
    dot: "bg-kuning text-kuning-ink",
  },
  HIJAU: {
    short: "Umumnya aman",
    verdict: "Tidak ada hidangan berbabi yang terdeteksi.",
    advice:
      "Bahan dasarnya umumnya aman. Bumbu seperti kecap atau mirin tetap bisa mengandung alkohol.",
    stroke: "#2f7a57",
    chip: "bg-hijau text-white",
    panel: "bg-hijau text-white",
    dot: "bg-hijau text-white",
  },
};

export const STATUS_ORDER: Record<HalalStatus, number> = {
  MERAH: 0,
  KUNING: 1,
  HIJAU: 2,
};

export const DISCLAIMER =
  "Perkiraan dari tampilan foto, bukan sertifikasi halal. Jika ragu, tanyakan bahannya ke pelayan.";
