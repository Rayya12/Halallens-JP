import type { DishResult } from "./types";

export const STAFF_INTRO_JA = "私はムスリムです。豚肉とアルコールは食べられません。";
export const STAFF_INTRO_ID = "Saya Muslim. Saya tidak bisa makan daging babi dan alkohol.";

export type StaffReplyId = "free" | "adjustable" | "contains" | "unsure";
export type StaffReplyTone = "safe" | "caution" | "danger";

export interface StaffReplyOption {
  id: StaffReplyId;
  labelJa: string;
  detailJa: string;
  labelId: string;
}

export interface StaffReplyOutcome {
  replyId: StaffReplyId;
  tone: StaffReplyTone;
  headline: string;
  detail: string;
  shortLabel: string;
}

export interface VoiceLike {
  lang: string;
}

export const STAFF_REPLY_OPTIONS: readonly StaffReplyOption[] = [
  {
    id: "free",
    labelJa: "入っていません",
    detailJa: "豚肉・お酒・みりん不使用",
    labelId: "Tanpa babi, alkohol, & mirin",
  },
  {
    id: "adjustable",
    labelJa: "抜く・変更できます",
    detailJa: "ソース別添え・具材抜き可能",
    labelId: "Bisa tanpa / disesuaikan",
  },
  {
    id: "contains",
    labelJa: "入っています",
    detailJa: "豚肉・お酒・みりん等あり",
    labelId: "Mengandung babi / alkohol / mirin",
  },
  {
    id: "unsure",
    labelJa: "わかりません",
    detailJa: "確認が必要・不明",
    labelId: "Tidak yakin / perlu dicek",
  },
];

const MEAT_CHECK_KEYS = new Set([
  "oyakodon",
  "gyudon",
  "karaage",
  "yakitori",
  "beef_curry",
  "sukiyaki",
  "oden",
  "omurice",
  "onigiri",
]);

/** URL file suara MP3 pra-render untuk tiap kelas hidangan. */
export function getStaffAudioUrl(classKey: string): string {
  return `/audio/ask-staff/${encodeURIComponent(classKey)}.mp3`;
}

/** Menyusun kalimat bahasa Jepang yang dibacakan suara (TTS) kepada pelayan. */
export function buildStaffSpeechText(dish: Pick<DishResult, "name_ja" | "ask_staff">): string {
  return `${STAFF_INTRO_JA} ${dish.name_ja}。${dish.ask_staff}`;
}

/** Memilih voice bahasa Jepang terbaik yang tersedia pada perangkat. */
export function pickJapaneseVoice<T extends VoiceLike>(voices: readonly T[]): T | null {
  const exactJp = voices.find((v) => v.lang.toLowerCase().replace("_", "-") === "ja-jp");
  if (exactJp) {
    return exactJp;
  }
  const anyJp = voices.find((v) => v.lang.toLowerCase().startsWith("ja"));
  return anyJp ?? null;
}

/**
 * Menerjemahkan pilihan jawaban pelayan ke panduan pengguna tanpa pernah
 * mengabaikan risiko MERAH, kehalalan daging, atau keraguan deteksi.
 */
export function evaluateStaffReply(
  dish: Pick<DishResult, "class_key" | "status" | "escalated" | "uncertain">,
  replyId: StaffReplyId,
): StaffReplyOutcome {
  if (replyId === "contains") {
    return {
      replyId,
      tone: "danger",
      headline: "Jangan dikonsumsi — mengandung babi, alkohol, atau mirin",
      detail: "Pelayan mengonfirmasi hidangan ini memakai babi, alkohol, atau mirin.",
      shortLabel: "Pelayan: ada babi/alkohol",
    };
  }
  if (replyId === "unsure") {
    return {
      replyId,
      tone: "caution",
      headline: "Pelayan tidak yakin — lebih aman pilih menu lain",
      detail: "Pelayan tidak dapat memastikan bahannya. Jika ragu, sebaiknya jangan dipesan.",
      shortLabel: "Pelayan: belum pasti",
    };
  }
  if (replyId === "adjustable") {
    return {
      replyId,
      tone: "caution",
      headline: "Bisa disesuaikan — pastikan bahan penggantinya",
      detail:
        "Pelayan menyatakan bahan berisiko bisa dihilangkan atau dipisah. Konfirmasi lagi agar saus atau kuah penggantinya bebas babi dan alkohol.",
      shortLabel: "Pelayan: bisa disesuaikan",
    };
  }

  if (dish.status === "MERAH" || dish.escalated) {
    return {
      replyId,
      tone: "caution",
      headline: "Klaim bebas babi & alkohol — tetap waspada",
      detail:
        "Hidangan ini umumnya berbahan babi atau mirip menu berbabi. Pastikan tidak memakai kaldu babi maupun alat masak/minyak yang tercampur.",
      shortLabel: "Pelayan: klaim bebas babi/alkohol",
    };
  }

  if (MEAT_CHECK_KEYS.has(dish.class_key)) {
    return {
      replyId,
      tone: "caution",
      headline: "Bebas babi & alkohol — cek kehalalan daging",
      detail:
        "Pelayan menyatakan tidak memakai babi, alkohol, atau mirin. Pastikan daging ayam atau sapinya juga bersertifikat halal.",
      shortLabel: "Pelayan: bebas babi (cek daging)",
    };
  }

  if (dish.uncertain) {
    return {
      replyId,
      tone: "caution",
      headline: "Bebas babi & alkohol — cek ulang nama hidangan",
      detail:
        "Model kurang yakin pada foto ini. Pastikan kembali menu yang dimaksud pelayan sudah sesuai dengan hidangan di depan Anda.",
      shortLabel: "Pelayan: bebas babi/alkohol",
    };
  }

  return {
    replyId,
    tone: "safe",
    headline: "Menurut pelayan bebas babi, alkohol, dan mirin",
    detail: "Bila perlu, pastikan juga alat masak dan minyak tidak dipakai bersama daging non-halal.",
    shortLabel: "Pelayan: bebas babi & alkohol",
  };
}
