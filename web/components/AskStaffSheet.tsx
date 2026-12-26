"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  buildStaffSpeechText,
  evaluateStaffReply,
  getStaffAudioUrl,
  pickJapaneseVoice,
  STAFF_INTRO_ID,
  STAFF_INTRO_JA,
  STAFF_REPLY_OPTIONS,
  type StaffReplyId,
  type StaffReplyTone,
} from "@/lib/halal/askStaff";
import type { DishResult } from "@/lib/halal/types";

interface AskStaffSheetProps {
  dish: DishResult | null;
  selectedReply: StaffReplyId | null;
  onSelectReply: (reply: StaffReplyId | null) => void;
  onClose: () => void;
}

const OUTCOME_STYLE: Record<StaffReplyTone, string> = {
  safe: "bg-hijau-soft text-hijau-ink",
  caution: "bg-kuning-soft text-kuning-ink",
  danger: "bg-merah-soft text-merah-ink",
};

const ACTIVE_BUTTON_STYLE: Record<StaffReplyId, string> = {
  free: "bg-hijau-soft text-hijau-ink shadow-[inset_0_0_0_2px_var(--color-hijau)]",
  adjustable: "bg-kuning-soft text-kuning-ink shadow-[inset_0_0_0_2px_var(--color-kuning)]",
  contains: "bg-merah-soft text-merah-ink shadow-[inset_0_0_0_2px_var(--color-merah)]",
  unsure: "bg-kuning-soft text-kuning-ink shadow-[inset_0_0_0_2px_var(--color-kuning)]",
};

/**
 * Layar besar untuk diperlihatkan atau dibacakan ke pelayan, beserta tombol
 * jawaban bahasa Jepang agar pelayan bisa langsung mengetuk konfirmasinya.
 */
export function AskStaffSheet({
  dish,
  selectedReply,
  onSelectReply,
  onClose,
}: AskStaffSheetProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [speaking, setSpeaking] = useState(false);
  const [speechNote, setSpeechNote] = useState<string | null>(null);

  const stopSpeech = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
      audioRef.current = null;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeaking(false);
  }, []);

  const handleClose = useCallback(() => {
    stopSpeech();
    setSpeechNote(null);
    onClose();
  }, [onClose, stopSpeech]);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (dish && !dialog.open) dialog.showModal();
    if (!dish && dialog.open) dialog.close();
    if (dish && typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.getVoices();
    }
  }, [dish]);

  useEffect(() => {
    return () => {
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current = null;
      }
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  function speakWithWebSpeech(activeDish: DishResult) {
    if (
      typeof window === "undefined" ||
      !("speechSynthesis" in window) ||
      typeof SpeechSynthesisUtterance === "undefined"
    ) {
      setSpeaking(false);
      setSpeechNote(
        "Pemutar suara otomatis tidak didukung di browser ini. Perlihatkan teks Jepang di atas ke pelayan.",
      );
      return;
    }

    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(buildStaffSpeechText(activeDish));
    utterance.lang = "ja-JP";
    utterance.rate = 0.92;

    const voices = window.speechSynthesis.getVoices();
    const jpVoice = pickJapaneseVoice(voices);
    if (jpVoice) {
      utterance.voice = jpVoice;
    } else if (voices.length > 0) {
      setSpeechNote(
        "Suara bahasa Jepang tidak terpasang di perangkat ini; jika pelafalan kurang jelas, perlihatkan teks di atas.",
      );
    }

    utterance.onstart = () => setSpeaking(true);
    utterance.onend = () => setSpeaking(false);
    utterance.onerror = (event) => {
      setSpeaking(false);
      if (event.error !== "canceled" && event.error !== "interrupted") {
        setSpeechNote(
          "Suara gagal diputar di perangkat ini. Perlihatkan teks Jepang di atas ke pelayan.",
        );
      }
    };

    setSpeaking(true);
    window.speechSynthesis.speak(utterance);
  }

  function toggleSpeech() {
    if (!dish) return;

    if (speaking) {
      stopSpeech();
      return;
    }

    stopSpeech();
    setSpeechNote(null);

    if (typeof Audio === "undefined") {
      speakWithWebSpeech(dish);
      return;
    }

    const audio = new Audio(getStaffAudioUrl(dish.class_key));
    audioRef.current = audio;

    const handleAudioFallback = () => {
      if (audioRef.current !== audio) return;
      audioRef.current = null;
      speakWithWebSpeech(dish);
    };

    audio.onended = () => {
      if (audioRef.current !== audio) return;
      audioRef.current = null;
      setSpeaking(false);
    };
    audio.onerror = handleAudioFallback;

    setSpeaking(true);
    void audio.play().catch(handleAudioFallback);
  }

  const outcome = dish && selectedReply ? evaluateStaffReply(dish, selectedReply) : null;

  return (
    <dialog
      ref={ref}
      onClose={handleClose}
      onClick={(e) => {
        if (e.target === ref.current) handleClose();
      }}
      aria-labelledby="ask-staff-title"
      className="m-auto max-h-[92dvh] w-[min(100%-1.5rem,42rem)] overflow-y-auto rounded-2xl bg-kami-raised p-0 text-ai-950 backdrop:bg-ai-950/70"
    >
      {dish && (
        <div className="p-5 sm:p-8">
          <p id="ask-staff-title" className="text-sm font-semibold text-ai-500">
            Perlihatkan atau putar suara ini ke pelayan
          </p>

          <div lang="ja" className="mt-4 font-jp [line-break:strict] [text-wrap:balance]">
            <p className="text-base font-medium text-ai-700 sm:text-lg">{STAFF_INTRO_JA}</p>
            <p className="mt-3 text-3xl font-bold leading-snug sm:text-5xl">{dish.name_ja}</p>
            <p className="mt-2 text-xl font-bold leading-snug sm:text-3xl">{dish.ask_staff}</p>
          </div>

          <div className="mt-4">
            <button
              type="button"
              onClick={toggleSpeech}
              aria-pressed={speaking}
              className={`inline-flex w-full items-center justify-center gap-2 rounded-xl px-4 py-3 text-sm font-bold transition-colors sm:w-auto ${
                speaking
                  ? "bg-merah text-white hover:bg-merah-ink"
                  : "bg-ai-900 text-white hover:bg-ai-700"
              }`}
            >
              <SpeakerIcon speaking={speaking} />
              {speaking ? "Hentikan suara" : "Putar suara (Bahasa Jepang)"}
            </button>
            {speechNote && (
              <p className="mt-2 text-xs leading-relaxed text-ai-700">{speechNote}</p>
            )}
          </div>

          <div className="mt-4 border-t border-ai-100 pt-3 text-xs leading-relaxed text-ai-700 sm:text-sm">
            <p>{STAFF_INTRO_ID}</p>
            <p className="mt-1">
              Tentang <strong>{dish.display_name}</strong>: {dish.reason}
            </p>
          </div>

          <div className="mt-5 border-t border-ai-100 pt-4">
            <p className="text-sm font-bold text-ai-950">
              <span lang="ja" className="block font-jp text-base">
                店員の方へ：当てはまるものをタップしてください
              </span>
              <span className="mt-0.5 block text-xs font-normal text-ai-500">
                Untuk pelayan: silakan ketuk salah satu jawaban di bawah
              </span>
            </p>

            <div className="mt-3 grid gap-2 sm:grid-cols-2">
              {STAFF_REPLY_OPTIONS.map((option) => {
                const active = selectedReply === option.id;
                return (
                  <button
                    key={option.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => onSelectReply(active ? null : option.id)}
                    className={`rounded-xl p-3 text-left transition-colors ${
                      active
                        ? ACTIVE_BUTTON_STYLE[option.id]
                        : "bg-kami text-ai-950 shadow-[inset_0_0_0_1px_var(--color-ai-100)] hover:bg-ai-100"
                    }`}
                  >
                    <span lang="ja" className="block font-jp text-base font-bold leading-snug">
                      {option.labelJa}
                    </span>
                    <span lang="ja" className="mt-0.5 block font-jp text-xs opacity-85">
                      {option.detailJa}
                    </span>
                    <span className="mt-1.5 block text-[11px] font-semibold opacity-75">
                      {option.labelId}
                    </span>
                  </button>
                );
              })}
            </div>

            {outcome && (
              <div
                aria-live="polite"
                className={`mt-3 rounded-xl p-3.5 text-sm ${OUTCOME_STYLE[outcome.tone]}`}
              >
                <div className="flex items-start justify-between gap-2">
                  <p className="font-bold">{outcome.headline}</p>
                  <button
                    type="button"
                    onClick={() => onSelectReply(null)}
                    className="shrink-0 text-xs font-semibold underline underline-offset-2 opacity-85 hover:opacity-100"
                  >
                    Reset
                  </button>
                </div>
                <p className="mt-1 text-xs leading-relaxed sm:text-sm">{outcome.detail}</p>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={handleClose}
            className="mt-5 w-full rounded-lg bg-ai-100 py-3 text-sm font-bold text-ai-900 hover:bg-ai-300"
          >
            Tutup
          </button>
        </div>
      )}
    </dialog>
  );
}

function SpeakerIcon({ speaking }: { speaking: boolean }) {
  if (speaking) {
    return (
      <svg aria-hidden="true" viewBox="0 0 24 24" className="size-4 fill-current">
        <rect x="6" y="6" width="12" height="12" rx="2" />
      </svg>
    );
  }
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 24 24"
      className="size-4 fill-none stroke-current stroke-2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
      <path d="M15.5 8.5a5 5 0 0 1 0 7" />
      <path d="M19 5a10 10 0 0 1 0 14" />
    </svg>
  );
}
