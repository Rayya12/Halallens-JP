"use client";

import type { DishResult } from "@/lib/halal/types";
import { STATUS_META } from "./statusMeta";

interface ImageCanvasProps {
  imageUrl: string;
  width: number;
  height: number;
  dishes: DishResult[];
  activeIndex: number | null;
  onSelect: (index: number) => void;
}

/**
 * Foto dengan kotak deteksi. Nomor di pojok kotak sama dengan nomor di daftar
 * hidangan, supaya pengguna tahu kotak mana yang sedang dibahas.
 */
export function ImageCanvas({
  imageUrl,
  width,
  height,
  dishes,
  activeIndex,
  onSelect,
}: ImageCanvasProps) {
  const unit = Math.max(width, height) / 100; // 1% dari sisi terpanjang
  const stroke = Math.max(2, unit * 0.6);
  const tag = Math.max(18, unit * 5.5);

  return (
    <figure className="relative overflow-hidden rounded-2xl bg-ai-950">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={imageUrl}
        alt={`Foto yang diunggah, ${dishes.length} hidangan terdeteksi`}
        className="block h-auto w-full select-none"
      />
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="absolute inset-0 h-full w-full"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {dishes.map((dish, idx) => {
          const [x1, y1, x2, y2] = dish.box;
          const color = STATUS_META[dish.status].stroke;
          const dimmed = activeIndex !== null && activeIndex !== idx;
          const tagX = Math.min(Math.max(x1, 0), width - tag);
          const tagY = Math.min(Math.max(y1, 0), height - tag);
          return (
            <g
              key={`${dish.class_key}-${idx}`}
              onClick={() => onSelect(idx)}
              style={{
                cursor: "pointer",
                opacity: dimmed ? 0.35 : 1,
                transition: "opacity 150ms",
              }}
            >
              <rect
                x={x1}
                y={y1}
                width={Math.max(1, x2 - x1)}
                height={Math.max(1, y2 - y1)}
                fill={activeIndex === idx ? `${color}22` : "transparent"}
                stroke={color}
                strokeWidth={activeIndex === idx ? stroke * 1.6 : stroke}
                strokeDasharray={dish.uncertain ? `${stroke * 3} ${stroke * 2}` : undefined}
                rx={stroke * 2}
              />
              <rect x={tagX} y={tagY} width={tag} height={tag} rx={tag * 0.22} fill={color} />
              <text
                x={tagX + tag / 2}
                y={tagY + tag / 2}
                textAnchor="middle"
                dominantBaseline="central"
                fontSize={tag * 0.62}
                fontWeight={800}
                fill={dish.status === "KUNING" ? "#101a33" : "#ffffff"}
                fontFamily="var(--font-jakarta), sans-serif"
              >
                {idx + 1}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}
