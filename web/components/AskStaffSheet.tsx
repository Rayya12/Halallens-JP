"use client";

import { useEffect, useRef } from "react";
import type { DishResult } from "@/lib/halal/types";

interface AskStaffSheetProps {
  dish: DishResult | null;
  onClose: () => void;
}

const INTRO_JA = "私はムスリムです。豚肉とアルコールは食べられません。";
const INTRO_ID = "Saya Muslim. Saya tidak bisa makan daging babi dan alkohol.";

/**
 * Layar besar untuk diperlihatkan ke pelayan. Teks Jepang dibuat besar supaya
 * bisa dibaca dari seberang meja.
 */
export function AskStaffSheet({ dish, onClose }: AskStaffSheetProps) {
  const ref = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (dish && !dialog.open) dialog.showModal();
    if (!dish && dialog.open) dialog.close();
  }, [dish]);

  return (
    <dialog
      ref={ref}
      onClose={onClose}
      onClick={(e) => {
        if (e.target === ref.current) onClose();
      }}
      aria-labelledby="ask-staff-title"
      className="m-auto w-[min(100%-2rem,40rem)] rounded-2xl bg-kami-raised p-0 text-ai-950 backdrop:bg-ai-950/70"
    >
      {dish && (
        <div className="p-6 sm:p-8">
          <p id="ask-staff-title" className="text-sm font-semibold text-ai-500">
            Perlihatkan layar ini ke pelayan
          </p>

          <div lang="ja" className="mt-5 font-jp [line-break:strict] [text-wrap:balance]">
            <p className="text-lg font-medium text-ai-700">{INTRO_JA}</p>
            <p className="mt-4 text-4xl font-bold leading-snug sm:text-5xl">{dish.name_ja}</p>
            <p className="mt-2 text-2xl font-bold leading-snug sm:text-3xl">{dish.ask_staff}</p>
          </div>

          <div className="mt-6 border-t border-ai-100 pt-4 text-sm leading-relaxed text-ai-700">
            <p>{INTRO_ID}</p>
            <p className="mt-1">
              Pertanyaan tentang bahan <strong>{dish.display_name}</strong>. {dish.reason}
            </p>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="mt-6 w-full rounded-lg bg-ai-900 py-3 text-base font-semibold text-white hover:bg-ai-700"
          >
            Tutup
          </button>
        </div>
      )}
    </dialog>
  );
}
