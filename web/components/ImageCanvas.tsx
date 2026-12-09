"use client";

import type { DishResult, HalalStatus } from "@/lib/halal/types";

interface ImageCanvasProps {
  imageUrl: string;
  width: number;
  height: number;
  dishes: DishResult[];
}

const BOX_COLORS: Record<HalalStatus, string> = {
  MERAH: "#dc2626",
  KUNING: "#d97706",
  HIJAU: "#16a34a",
};

export function ImageCanvas({
  imageUrl,
  width,
  height,
  dishes,
}: ImageCanvasProps) {
  return (
    <div className="relative w-full overflow-hidden rounded-xl border border-zinc-200 bg-zinc-950">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={imageUrl}
        alt="Foto hidangan yang diunggah"
        className="block h-auto w-full select-none"
      />
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="pointer-events-none absolute inset-0 h-full w-full"
        preserveAspectRatio="none"
      >
        {dishes.map((dish, idx) => {
          const [x1, y1, x2, y2] = dish.box;
          const boxW = Math.max(1, x2 - x1);
          const boxH = Math.max(1, y2 - y1);
          const strokeColor =
            dish.uncertain && dish.status !== "MERAH"
              ? "#6b7280"
              : BOX_COLORS[dish.status];
          const label = `${dish.display_name} (${Math.round(dish.confidence * 100)}%)`;
          const labelY = Math.max(22, y1);

          return (
            <g key={`${dish.class_key}-${idx}`}>
              <rect
                x={x1}
                y={y1}
                width={boxW}
                height={boxH}
                fill="none"
                stroke={strokeColor}
                strokeWidth={Math.max(2, width * 0.005)}
                rx={4}
              />
              <rect
                x={x1}
                y={labelY - 22}
                width={Math.min(width - x1, Math.max(90, label.length * 8.5))}
                height={22}
                fill={strokeColor}
                rx={3}
              />
              <text
                x={x1 + 6}
                y={labelY - 6}
                fill="#ffffff"
                fontSize={13}
                fontWeight={600}
              >
                {label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
