"use client";

import { useEffect, useRef, useState } from "react";
import type { DetectResponse, HalalStatus } from "@/lib/halal/types";
import { DishCard } from "./DishCard";
import { ImageCanvas } from "./ImageCanvas";

const BANNER_STYLES: Record<HalalStatus, string> = {
  MERAH: "border-red-300 bg-red-50 text-red-900",
  KUNING: "border-amber-300 bg-amber-50 text-amber-900",
  HIJAU: "border-emerald-300 bg-emerald-50 text-emerald-900",
};

const BANNER_TEXT: Record<HalalStatus, string> = {
  MERAH: "Peringatan MERAH: Terdeteksi hidangan yang umumnya mengandung babi atau bahan haram.",
  KUNING: "Perhatian KUNING: Ada hidangan yang perlu dikonfirmasi bahannya ke pelayan.",
  HIJAU: "Status HIJAU: Tidak terdeteksi hidangan berbabi/beralkohol pada daftar kelas.",
};

export function DetectWorkbench() {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<DetectResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  async function handleFile(file: File) {
    setError(null);
    setResult(null);

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    const nextUrl = URL.createObjectURL(file);
    setPreviewUrl(nextUrl);
    setLoading(true);

    try {
      const formData = new FormData();
      formData.append("image", file);

      const res = await fetch("/api/detect", {
        method: "POST",
        body: formData,
      });
      const data = (await res.json()) as DetectResponse & { error?: string };

      if (!res.ok) {
        setError(data.error ?? `Gagal memproses gambar (HTTP ${res.status}).`);
        return;
      }

      setResult(data);
    } catch {
      setError("Terjadi gangguan jaringan saat mengirim gambar ke server.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const dropped = e.dataTransfer.files[0];
          if (dropped) {
            void handleFile(dropped);
          }
        }}
        className={`rounded-2xl border-2 border-dashed p-6 text-center transition-colors ${
          dragging
            ? "border-zinc-900 bg-zinc-100"
            : "border-zinc-300 bg-white"
        }`}
      >
        <p className="text-sm font-medium text-zinc-800">
          Seret dan lepas foto hidangan ke sini, atau pilih dari perangkat
        </p>
        <p className="mt-1 text-xs text-zinc-500">
          Format gambar umum (JPG, PNG, WebP), maksimal 10 MB
        </p>

        <div className="mt-4 flex flex-wrap justify-center gap-3">
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="rounded-lg bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-800 transition-colors"
          >
            Pilih Foto
          </button>
          <button
            type="button"
            onClick={() => cameraInputRef.current?.click()}
            className="rounded-lg border border-zinc-300 bg-white px-4 py-2 text-sm font-medium text-zinc-800 hover:bg-zinc-50 transition-colors"
          >
            Ambil dari Kamera
          </button>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) {
              void handleFile(file);
            }
          }}
        />
        <input
          ref={cameraInputRef}
          type="file"
          accept="image/*"
          capture="environment"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) {
              void handleFile(file);
            }
          }}
        />
      </div>

      {loading && (
        <div className="rounded-xl border border-zinc-200 bg-white p-4 text-sm text-zinc-700">
          Sedang menganalisis hidangan dengan model YOLOv11 ONNX...
        </div>
      )}

      {error && (
        <div className="rounded-xl border border-red-300 bg-red-50 p-4 text-sm text-red-800">
          {error}
        </div>
      )}

      {result && previewUrl && (
        <div className="space-y-4">
          <div
            className={`rounded-xl border p-4 ${BANNER_STYLES[result.worst_status]}`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-sm font-semibold">
                {BANNER_TEXT[result.worst_status]}
              </p>
              <span className="text-xs opacity-80">
                {result.model_version} · {result.latency_ms} ms
              </span>
            </div>
            <p className="mt-1.5 text-xs opacity-90">
              Catatan: Hasil ini adalah perkiraan berbasis tampilan visual, bukan
              sertifikasi halal resmi. Selalu konfirmasi bahan ke pelayan jika
              ragu.
            </p>
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <ImageCanvas
              imageUrl={previewUrl}
              width={result.image.width}
              height={result.image.height}
              dishes={result.dishes}
            />

            <div className="space-y-3">
              <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
                Hidangan Terdeteksi ({result.dishes.length})
              </h2>
              {result.dishes.length === 0 ? (
                <div className="rounded-xl border border-zinc-200 bg-white p-4 text-sm text-zinc-600">
                  Tidak ada hidangan dari 24 kelas yang terdeteksi di atas
                  ambang kepercayaan. Coba ambil foto lebih dekat dan terang.
                </div>
              ) : (
                result.dishes.map((dish, idx) => (
                  <DishCard key={`${dish.class_key}-${idx}`} dish={dish} />
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
