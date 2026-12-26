"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import type { StaffReplyId } from "@/lib/halal/askStaff";
import type { DetectResponse, HalalStatus, PreprocessMode } from "@/lib/halal/types";
import { AskStaffSheet } from "./AskStaffSheet";
import { DishCard } from "./DishCard";
import { ImageCanvas } from "./ImageCanvas";
import { LiveCamera } from "./LiveCamera";
import { DISCLAIMER, STATUS_META, STATUS_ORDER } from "./statusMeta";

const MAX_BYTES = 10 * 1024 * 1024;

const LEGEND: { status: HalalStatus; examples: string }[] = [
  { status: "MERAH", examples: "katsudon, gyoza, ramen" },
  { status: "KUNING", examples: "ikan teriyaki, sup miso, udon" },
  { status: "HIJAU", examples: "nasi, sashimi, salmon panggang" },
];

export function DetectWorkbench() {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<DetectResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const [askIndex, setAskIndex] = useState<number | null>(null);
  const [staffReplies, setStaffReplies] = useState<Record<number, StaffReplyId>>({});
  const [lowQualityMode, setLowQualityMode] = useState(false);
  const [lastFile, setLastFile] = useState<File | null>(null);
  const [cameraOpen, setCameraOpen] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  // Urutkan dari yang paling berisiko supaya hidangan merah terbaca lebih dulu.
  const dishes = useMemo(() => {
    if (!result) return [];
    return [...result.dishes].sort(
      (a, b) => STATUS_ORDER[a.status] - STATUS_ORDER[b.status] || b.confidence - a.confidence,
    );
  }, [result]);

  async function runDetection(file: File, mode: PreprocessMode) {
    setLoading(true);

    let res: Response;
    try {
      const formData = new FormData();
      formData.append("image", file);
      formData.append("mode", mode);
      res = await fetch("/api/detect", { method: "POST", body: formData });
    } catch {
      setError("Tidak bisa menghubungi server. Pastikan npm run dev masih berjalan di terminal, lalu coba lagi.");
      setLoading(false);
      return;
    }

    try {
      let data: (DetectResponse & { error?: string }) | null = null;
      try {
        data = (await res.json()) as DetectResponse & { error?: string };
      } catch {
        data = null;
      }
      if (!res.ok || !data) {
        setError(
          data?.error ??
            `Server membalas dengan error (HTTP ${res.status}). Lihat pesan error di terminal tempat npm run dev berjalan.`,
        );
        return;
      }
      setResult(data);
    } finally {
      setLoading(false);
    }
  }

  async function handleFile(file: File) {
    setError(null);
    setResult(null);
    setActiveIndex(null);
    setAskIndex(null);
    setStaffReplies({});

    if (!file.type.startsWith("image/")) {
      setError("File ini bukan gambar. Pilih foto JPG, PNG, atau WebP.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setError("Foto lebih dari 10 MB. Pilih foto yang lebih kecil atau kurangi resolusinya.");
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(URL.createObjectURL(file));
    setLastFile(file);

    await runDetection(file, lowQualityMode ? "low_quality" : "standard");
  }

  async function reanalyzeWithMode(mode: PreprocessMode) {
    if (!lastFile || loading) return;
    setLowQualityMode(mode === "low_quality");
    setError(null);
    setResult(null);
    setActiveIndex(null);
    setAskIndex(null);
    setStaffReplies({});
    await runDetection(lastFile, mode);
  }

  function openCamera() {
    setError(null);
    // Di alamat HTTP selain localhost, browser menutup akses kamera live.
    // Pakai kamera bawaan HP lewat input file sebagai gantinya.
    if (typeof navigator.mediaDevices?.getUserMedia === "function") {
      setCameraOpen(true);
    } else {
      cameraInputRef.current?.click();
    }
  }

  function reset() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setLastFile(null);
    setResult(null);
    setError(null);
    setActiveIndex(null);
  }

  function selectFromImage(index: number) {
    setActiveIndex(index);
    document.getElementById(`dish-${index}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  const pickers = (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="sr-only"
        tabIndex={-1}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void handleFile(file);
          e.target.value = "";
        }}
      />
      <input
        ref={cameraInputRef}
        type="file"
        accept="image/*"
        capture="environment"
        className="sr-only"
        tabIndex={-1}
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) void handleFile(file);
          e.target.value = "";
        }}
      />
    </>
  );

  if (cameraOpen) {
    return (
      <LiveCamera
        mode={lowQualityMode ? "low_quality" : "standard"}
        onCapture={(file) => {
          setCameraOpen(false);
          void handleFile(file);
        }}
        onClose={() => setCameraOpen(false)}
      />
    );
  }

  // ---------------------------------------------------------------- belum ada foto
  if (!previewUrl) {
    return (
      <section
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const dropped = e.dataTransfer.files[0];
          if (dropped) void handleFile(dropped);
        }}
        className={`grid gap-8 rounded-3xl p-6 transition-colors sm:p-10 lg:grid-cols-[1.2fr_1fr] lg:items-center ${
          dragging ? "bg-ai-100 shadow-[inset_0_0_0_3px_var(--color-ai-700)]" : "bg-kami-raised"
        }`}
      >
        <div>
          <h1 className="max-w-xl text-3xl font-extrabold leading-tight tracking-tight sm:text-5xl">
            Foto makananmu, lalu lihat mana yang perlu dihindari.
          </h1>
          <p className="mt-4 max-w-lg text-base leading-relaxed text-ai-700 sm:text-lg">
            HalalLens mengenali 36 hidangan Jepang di foto, lalu menandai tiap hidangan
            dengan status dan kalimat Jepang untuk bertanya ke pelayan.
          </p>

          <div className="mt-7 flex flex-wrap gap-3">
            <button
              type="button"
              onClick={openCamera}
              className="rounded-xl bg-ai-900 px-5 py-3.5 text-base font-bold text-white transition-colors hover:bg-ai-700"
            >
              Buka kamera
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="rounded-xl px-5 py-3.5 text-base font-bold text-ai-900 shadow-[inset_0_0_0_2px_var(--color-ai-900)] transition-colors hover:bg-ai-100"
            >
              Pilih dari galeri
            </button>
          </div>
          <p className="mt-3 text-sm text-ai-500">
            Atau seret foto ke sini. JPG, PNG, atau WebP, maksimal 10 MB.
          </p>
          <label className="mt-5 flex max-w-lg cursor-pointer items-start gap-3 rounded-2xl bg-kami p-4 transition-colors hover:bg-ai-100/70">
            <input
              type="checkbox"
              checked={lowQualityMode}
              onChange={(e) => setLowQualityMode(e.target.checked)}
              className="mt-0.5 h-5 w-5 shrink-0 accent-ai-900"
            />
            <span>
              <span className="block text-sm font-bold text-ai-950">
                Mode kamera redup / agak buram
              </span>
              <span className="mt-0.5 block text-xs leading-relaxed text-ai-700">
                Menyesuaikan kecerahan dan kontras lokal sebelum deteksi. Gunakan jika foto gelap atau kamera kurang fokus.
              </span>
            </span>
          </label>
          {error && <ErrorNote message={error} />}
        </div>

        <ul className="grid gap-3" aria-label="Arti warna status">
          {LEGEND.map(({ status, examples }) => (
            <li key={status} className="flex items-start gap-4 rounded-2xl bg-kami p-4">
              <span
                aria-hidden="true"
                className={`mt-0.5 h-10 w-2 shrink-0 rounded-full ${STATUS_META[status].panel}`}
              />
              <div>
                <p className="font-bold">{STATUS_META[status].short}</p>
                <p className="text-sm text-ai-700">Contoh: {examples}</p>
              </div>
            </li>
          ))}
        </ul>
        {pickers}
      </section>
    );
  }

  // ---------------------------------------------------------------- ada foto
  const meta = result ? STATUS_META[result.worst_status] : null;
  const noDish = result && result.dishes.length === 0;

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] lg:grid-rows-[auto_1fr] lg:items-start">
      {/* Keputusan lebih dulu: di HP tampil di atas foto, di desktop di kolom kanan. */}
      <div aria-live="polite" className="lg:col-start-2 lg:row-start-1">
        {loading && (
          <div className="rounded-2xl bg-kami-raised p-6">
            <p className="text-lg font-bold">Mengenali hidangan…</p>
            <p className="mt-1 text-sm text-ai-700">Biasanya kurang dari dua detik.</p>
          </div>
        )}
        {error && <ErrorNote message={error} />}
        {result && meta && (
          <>
            <section
              className={`rounded-2xl p-5 sm:p-6 ${noDish ? "bg-ai-900 text-white" : meta.panel}`}
            >
              <h2 className="text-2xl font-extrabold leading-tight sm:text-3xl">
                {noDish ? "Belum ada hidangan yang dikenali." : meta.verdict}
              </h2>
              <p className="mt-2 text-sm leading-relaxed opacity-90 sm:text-base">
                {noDish
                  ? "Hidangannya mungkin di luar 36 jenis yang dikenali, atau fotonya kurang jelas. Coba foto lebih dekat dengan cahaya yang cukup."
                  : meta.advice}
              </p>
              {noDish && result.preprocess_mode === "standard" && !result.is_blurry && lastFile && (
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void reanalyzeWithMode("low_quality")}
                  className="mt-4 rounded-xl bg-white px-4 py-2.5 text-sm font-bold text-ai-900 transition-colors hover:bg-ai-100 disabled:opacity-50"
                >
                  Coba mode foto redup &amp; pindai ulang
                </button>
              )}
            </section>
            {result.is_blurry && (
              <div
                role="status"
                className="mt-3 rounded-2xl bg-kuning-soft p-4 text-sm text-kuning-ink"
              >
                {result.preprocess_mode === "standard" ? (
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <p className="leading-relaxed">
                      Foto tampak buram atau kurang fokus sehingga hasil bisa meleset.
                    </p>
                    {lastFile && (
                      <button
                        type="button"
                        disabled={loading}
                        onClick={() => void reanalyzeWithMode("low_quality")}
                        className="shrink-0 rounded-xl bg-ai-900 px-3.5 py-2 text-xs font-bold text-white transition-colors hover:bg-ai-700 disabled:opacity-50"
                      >
                        Perjelas &amp; pindai ulang
                      </button>
                    )}
                  </div>
                ) : (
                  <p className="leading-relaxed">
                    Foto tampak buram. Mode foto redup/buram sudah diterapkan, tetapi jika hasil masih ragu atau kosong, sebaiknya foto ulang dengan fokus lebih stabil.
                  </p>
                )}
              </div>
            )}
          </>
        )}
      </div>

      <div className="lg:sticky lg:top-6 lg:col-start-1 lg:row-span-2 lg:row-start-1">
        {result ? (
          <ImageCanvas
            imageUrl={previewUrl}
            width={result.image.width}
            height={result.image.height}
            dishes={dishes}
            activeIndex={activeIndex}
            onSelect={selectFromImage}
          />
        ) : (
          <figure className="relative overflow-hidden rounded-2xl bg-ai-950">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={previewUrl}
              alt="Foto yang sedang dianalisis"
              className={`block h-auto w-full ${loading ? "opacity-60" : ""}`}
            />
            {loading && (
              <div className="pointer-events-none absolute inset-0 overflow-hidden">
                <div className="scan-line h-full w-full border-b-4 border-kami/80 bg-gradient-to-b from-transparent to-kami/20" />
              </div>
            )}
          </figure>
        )}
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={reset}
            className="rounded-lg px-3 py-2 text-sm font-semibold text-ai-700 hover:bg-ai-100"
          >
            Ganti foto
          </button>
          <button
            type="button"
            onClick={() => {
              reset();
              openCamera();
            }}
            className="rounded-lg px-3 py-2 text-sm font-semibold text-ai-700 hover:bg-ai-100"
          >
            Buka kamera lagi
          </button>
          {result && lastFile && !loading && (
            <button
              type="button"
              onClick={() =>
                void reanalyzeWithMode(
                  result.preprocess_mode === "standard" ? "low_quality" : "standard",
                )
              }
              className="rounded-lg px-3 py-2 text-sm font-semibold text-ai-700 hover:bg-ai-100"
            >
              {result.preprocess_mode === "standard"
                ? "Perjelas foto & pindai ulang"
                : "Kembali ke mode standar"}
            </button>
          )}
        </div>
      </div>

      {result && (
        <div className="lg:col-start-2 lg:row-start-2">
          {!noDish && (
            <>
              <h2 className="mb-3 text-sm font-bold text-ai-700">
                {dishes.length} hidangan di foto ini
              </h2>
              <ol className="grid gap-3">
                {dishes.map((dish, idx) => (
                  <DishCard
                    key={`${dish.class_key}-${idx}`}
                    dish={dish}
                    index={idx}
                    active={activeIndex === idx}
                    staffReply={staffReplies[idx] ?? null}
                    onActivate={setActiveIndex}
                    onAskStaff={() => setAskIndex(idx)}
                  />
                ))}
              </ol>
            </>
          )}
          <Link
            href="/peta"
            className="mt-4 inline-block rounded-lg px-3 py-2.5 text-sm font-bold text-ai-700 underline underline-offset-4 hover:bg-ai-100"
          >
            Cari restoran Jepang halal terdekat
          </Link>
          <p className="mt-3 text-xs leading-relaxed text-ai-500">
            {DISCLAIMER} Model {result.model_version}
            {result.preprocess_mode === "low_quality" ? " (mode foto redup/buram)" : ""},{" "}
            {result.latency_ms} ms.
          </p>
        </div>
      )}

      {pickers}
      <AskStaffSheet
        dish={askIndex !== null ? (dishes[askIndex] ?? null) : null}
        selectedReply={askIndex !== null ? (staffReplies[askIndex] ?? null) : null}
        onSelectReply={(reply) => {
          if (askIndex === null) return;
          setStaffReplies((prev) => {
            const next = { ...prev };
            if (reply === null) {
              delete next[askIndex];
            } else {
              next[askIndex] = reply;
            }
            return next;
          });
        }}
        onClose={() => setAskIndex(null)}
      />
    </div>
  );
}

function ErrorNote({ message }: { message: string }) {
  return (
    <p role="alert" className="mt-4 rounded-xl bg-merah-soft p-4 text-sm font-medium text-merah-ink">
      {message}
    </p>
  );
}
