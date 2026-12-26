"use client";

import { useEffect, useRef, useState } from "react";
import { cameraErrorMessage, fitWithin } from "@/lib/camera/errors";
import type { DetectResponse, PreprocessMode } from "@/lib/halal/types";
import { STATUS_META } from "./statusMeta";

const LIVE_MAX_SIDE = 640;
const LIVE_INTERVAL_MS = 500;
const NEUTRAL = "#ffffff";

interface LiveCameraProps {
  mode: PreprocessMode;
  onCapture: (file: File) => void;
  onClose: () => void;
}

function grabFrame(video: HTMLVideoElement, maxSide: number, quality: number): Promise<Blob | null> {
  const size = fitWithin(video.videoWidth, video.videoHeight, maxSide);
  const canvas = document.createElement("canvas");
  canvas.width = size.width;
  canvas.height = size.height;
  canvas.getContext("2d")?.drawImage(video, 0, 0, size.width, size.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
}

/**
 * Pratinjau kamera dengan deteksi berkala. Status hijau sengaja tidak ditampilkan
 * di sini: satu frame yang meleset tidak boleh terbaca sebagai "aman". Putusan
 * akhir hanya muncul setelah foto diambil.
 */
export function LiveCamera({ mode, onCapture, onClose }: LiveCameraProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [facing, setFacing] = useState<"environment" | "user">("environment");
  const [canSwitch, setCanSwitch] = useState(false);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [liveError, setLiveError] = useState(false);
  const [live, setLive] = useState<DetectResponse | null>(null);
  const [capturing, setCapturing] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let stream: MediaStream | null = null;
    async function start() {
      try {
        const opened = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: { ideal: facing }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        });
        if (cancelled) {
          opened.getTracks().forEach((track) => track.stop());
          return;
        }
        stream = opened;
        const video = videoRef.current;
        if (!video) return;
        video.srcObject = opened;
        await video.play();
        const devices = await navigator.mediaDevices.enumerateDevices();
        if (cancelled) return;
        setCanSwitch(devices.filter((device) => device.kind === "videoinput").length > 1);
        setReady(true);
      } catch (cause) {
        if (!cancelled) setError(cameraErrorMessage(cause));
      }
    }
    void start();
    return () => {
      cancelled = true;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, [facing]);

  // Satu permintaan pada satu waktu: frame berikutnya menunggu jawaban sebelumnya.
  useEffect(() => {
    if (!ready || capturing) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function tick() {
      const startedAt = performance.now();
      const video = videoRef.current;
      if (video && video.videoWidth > 0 && !document.hidden) {
        try {
          const frame = await grabFrame(video, LIVE_MAX_SIDE, 0.8);
          if (frame && !controller.signal.aborted) {
            const form = new FormData();
            form.append("image", new File([frame], "live.jpg", { type: "image/jpeg" }));
            form.append("mode", mode);
            const res = await fetch("/api/detect", { method: "POST", body: form, signal: controller.signal });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = (await res.json()) as DetectResponse;
            if (controller.signal.aborted) return;
            setLive(data);
            setLiveError(false);
          }
        } catch {
          if (controller.signal.aborted) return;
          setLive(null);
          setLiveError(true);
        }
      }
      if (controller.signal.aborted) return;
      timer = setTimeout(() => void tick(), Math.max(100, LIVE_INTERVAL_MS - (performance.now() - startedAt)));
    }

    void tick();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [ready, capturing, mode]);

  async function capture() {
    const video = videoRef.current;
    if (!video || !ready || capturing) return;
    setCapturing(true);
    const frame = await grabFrame(video, 1920, 0.92);
    if (frame) {
      onCapture(new File([frame], `kamera-${Date.now()}.jpg`, { type: "image/jpeg" }));
    } else {
      setCapturing(false);
    }
  }

  const dishes = live?.dishes ?? [];
  const summary = liveError
    ? "Deteksi langsung terputus. Kamu tetap bisa mengambil foto."
    : !ready
      ? "Membuka kamera…"
      : dishes.length > 0
        ? "Tahan kamera, lalu ambil foto untuk hasil lengkap."
        : "Arahkan kamera ke hidangan.";

  return (
    <section aria-label="Kamera langsung" className="mx-auto max-w-4xl">
      {error ? (
        <p role="alert" className="rounded-xl bg-merah-soft p-4 font-medium text-merah-ink">
          {error}
        </p>
      ) : (
        <div className="overflow-hidden rounded-2xl bg-ai-950">
          <div className="relative mx-auto w-fit">
            <video
              ref={videoRef}
              playsInline
              muted
              className="block max-h-[65dvh] min-h-48 max-w-full"
            />
            {live && ready && (
              <svg
                viewBox={`0 0 ${live.image.width} ${live.image.height}`}
                preserveAspectRatio="none"
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 h-full w-full"
              >
                {dishes.map((dish, idx) => {
                  const [x1, y1, x2, y2] = dish.box;
                  const unit = Math.max(live.image.width, live.image.height) / 100;
                  const color = dish.status === "HIJAU" ? NEUTRAL : STATUS_META[dish.status].stroke;
                  const fontSize = unit * 3.4;
                  const label =
                    dish.status === "HIJAU"
                      ? dish.display_name
                      : `${dish.display_name}: ${STATUS_META[dish.status].short.toLowerCase()}`;
                  const labelWidth = label.length * fontSize * 0.58 + unit * 2;
                  const labelX = Math.max(0, Math.min(x1, live.image.width - labelWidth));
                  const labelY = Math.max(0, y1 - fontSize * 1.6);
                  return (
                    <g key={`${dish.class_key}-${idx}`}>
                      <rect
                        x={x1}
                        y={y1}
                        width={x2 - x1}
                        height={y2 - y1}
                        fill="none"
                        stroke={color}
                        strokeWidth={unit * 0.6}
                        strokeDasharray={dish.uncertain ? `${unit * 2} ${unit}` : undefined}
                      />
                      <rect x={labelX} y={labelY} width={labelWidth} height={fontSize * 1.6} fill={color} />
                      <text
                        x={labelX + unit}
                        y={labelY + fontSize * 1.15}
                        fontSize={fontSize}
                        fontWeight="700"
                        fill={dish.status === "MERAH" ? "#ffffff" : "#101a33"}
                      >
                        {label}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
          </div>
        </div>
      )}

      {!error && <p className="mt-3 text-center font-semibold">{summary}</p>}
      <div className="mt-4 flex flex-wrap justify-center gap-3">
        {!error && (
          <button
            type="button"
            onClick={() => void capture()}
            disabled={!ready || capturing}
            className="rounded-xl bg-ai-900 px-6 py-3.5 font-bold text-white transition-colors hover:bg-ai-700 disabled:opacity-60"
          >
            Ambil foto
          </button>
        )}
        {canSwitch && !error && (
          <button
            type="button"
            disabled={capturing}
            onClick={() => {
              setReady(false);
              setLive(null);
              setFacing((value) => (value === "environment" ? "user" : "environment"));
            }}
            className="rounded-xl bg-kami-raised px-5 py-3.5 font-bold hover:bg-ai-100"
          >
            Ganti kamera
          </button>
        )}
        <button
          type="button"
          onClick={onClose}
          className="rounded-xl px-5 py-3.5 font-bold text-ai-700 hover:bg-ai-100"
        >
          Tutup kamera
        </button>
      </div>
    </section>
  );
}
