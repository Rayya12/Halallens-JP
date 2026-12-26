"use client";

import {
  evaluateStaffReply,
  type StaffReplyId,
  type StaffReplyTone,
} from "@/lib/halal/askStaff";
import type { DishResult } from "@/lib/halal/types";
import { StatusBadge } from "./StatusBadge";
import { STATUS_META } from "./statusMeta";

interface DishCardProps {
  dish: DishResult;
  index: number;
  active: boolean;
  staffReply?: StaffReplyId | null;
  onActivate: (index: number | null) => void;
  onAskStaff: (dish: DishResult) => void;
}

const REPLY_CHIP_STYLE: Record<StaffReplyTone, string> = {
  safe: "bg-hijau-soft text-hijau-ink",
  caution: "bg-kuning-soft text-kuning-ink",
  danger: "bg-merah-soft text-merah-ink",
};

export function DishCard({
  dish,
  index,
  active,
  staffReply = null,
  onActivate,
  onAskStaff,
}: DishCardProps) {
  const meta = STATUS_META[dish.status];
  const replyOutcome = staffReply ? evaluateStaffReply(dish, staffReply) : null;

  return (
    <li
      id={`dish-${index}`}
      onMouseEnter={() => onActivate(index)}
      onMouseLeave={() => onActivate(null)}
      onFocus={() => onActivate(index)}
      className={`grid grid-cols-[auto_1fr] gap-x-3 rounded-xl bg-kami-raised p-4 transition-shadow ${
        active ? "shadow-[0_0_0_2px_var(--color-ai-700)]" : "shadow-[0_0_0_1px_var(--color-ai-100)]"
      }`}
    >
      <span
        aria-hidden="true"
        className={`flex size-8 items-center justify-center rounded-lg text-sm font-extrabold ${meta.dot}`}
      >
        {index + 1}
      </span>

      <div className="min-w-0">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <h3 className="text-base font-bold">{dish.display_name}</h3>
          <span lang="ja" className="font-jp text-sm text-ai-500">
            {dish.name_ja}
          </span>
        </div>

        <div className="mt-1.5">
          <StatusBadge status={dish.status} uncertain={dish.uncertain} />
        </div>

        <p className="mt-2.5 text-sm leading-relaxed text-ai-700">{dish.reason}</p>

        {dish.escalated && (
          <p className="mt-1.5 text-sm leading-relaxed text-kuning-ink">
            Tampilannya mirip hidangan berbabi, jadi statusnya kami naikkan ke kuning.
          </p>
        )}

        {replyOutcome && (
          <p
            className={`mt-2 inline-block rounded-lg px-2.5 py-1 text-xs font-semibold ${REPLY_CHIP_STYLE[replyOutcome.tone]}`}
          >
            {replyOutcome.shortLabel}
          </p>
        )}

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => onAskStaff(dish)}
            className="rounded-lg px-3 py-2 text-sm font-semibold text-ai-900 shadow-[inset_0_0_0_1.5px_var(--color-ai-300)] transition-colors hover:bg-ai-100"
          >
            Tanya pelayan
          </button>
          <span className="text-xs text-ai-500">
            Keyakinan model {Math.round(dish.confidence * 100)}%
          </span>
        </div>
      </div>
    </li>
  );
}
