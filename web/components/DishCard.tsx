"use client";

import { useState } from "react";
import type { DishResult } from "@/lib/halal/types";
import { StatusBadge } from "./StatusBadge";

interface DishCardProps {
  dish: DishResult;
}

export function DishCard({ dish }: DishCardProps) {
  const [showAskStaff, setShowAskStaff] = useState(false);

  return (
    <div className="rounded-xl border border-zinc-200 bg-white p-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-base font-semibold text-zinc-900">
            {dish.display_name}{" "}
            <span className="ml-1 text-sm font-normal text-zinc-500">
              {dish.name_ja}
            </span>
          </h3>
          <p className="text-xs text-zinc-500">
            Keyakinan model: {(dish.confidence * 100).toFixed(1)}%
          </p>
        </div>
        <StatusBadge status={dish.status} uncertain={dish.uncertain} />
      </div>

      <p className="mt-2.5 text-sm text-zinc-700">{dish.reason}</p>

      {(dish.escalated || dish.uncertain) && (
        <div className="mt-2 flex flex-wrap gap-1.5">
          {dish.escalated && (
            <span className="rounded bg-amber-50 px-2 py-0.5 text-xs font-medium text-amber-800 border border-amber-200">
              Eskalasi keselamatan aktif
            </span>
          )}
          {dish.uncertain && (
            <span className="rounded bg-zinc-100 px-2 py-0.5 text-xs font-medium text-zinc-700 border border-zinc-200">
              Label: Tidak yakin
            </span>
          )}
        </div>
      )}

      <div className="mt-3">
        <button
          type="button"
          onClick={() => setShowAskStaff((prev) => !prev)}
          className="rounded-lg border border-zinc-300 bg-zinc-50 px-3 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-100 transition-colors"
        >
          {showAskStaff ? "Tutup pertanyaan pelayan" : "Tanya pelayan (Bahasa Jepang)"}
        </button>

        {showAskStaff && (
          <div className="mt-2 rounded-lg border border-zinc-200 bg-zinc-50 p-3 text-sm text-zinc-900">
            <p className="text-xs font-medium text-zinc-500">
              Tunjukkan kalimat ini ke pelayan:
            </p>
            <p className="mt-1 text-base font-medium">{dish.ask_staff}</p>
          </div>
        )}
      </div>
    </div>
  );
}
