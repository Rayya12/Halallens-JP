import { NextResponse } from "next/server";
import { loadClasses, loadHalalKb, loadThresholds } from "@/lib/halal/data";
import { computeWorstStatus, evaluateDishStatus } from "@/lib/halal/status";
import type { DetectResponse, PreprocessMode } from "@/lib/halal/types";
import { postprocess } from "@/lib/inference/postprocess";
import { preprocessImage } from "@/lib/inference/preprocess";
import { runInference } from "@/lib/inference/session";

export const runtime = "nodejs";

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const MODEL_VERSION = "y11s_640_v1";
const MODEL_IMGSZ = 640;
const NUM_BOXES = 8400;

export async function POST(request: Request): Promise<Response> {
  const startedAt = performance.now();

  let formData: FormData;
  try {
    formData = await request.formData();
  } catch {
    return NextResponse.json(
      { error: "Permintaan harus berupa multipart/form-data." },
      { status: 400 },
    );
  }

  const file = formData.get("image");
  if (!(file instanceof File)) {
    return NextResponse.json(
      { error: "Field 'image' wajib diisi berupa file gambar." },
      { status: 400 },
    );
  }

  if (file.size > MAX_FILE_BYTES) {
    return NextResponse.json(
      { error: "Ukuran gambar melebihi batas maksimal 10 MB." },
      { status: 413 },
    );
  }

  const buffer = Buffer.from(await file.arrayBuffer());
  if (buffer.byteLength > MAX_FILE_BYTES) {
    return NextResponse.json(
      { error: "Ukuran gambar melebihi batas maksimal 10 MB." },
      { status: 413 },
    );
  }

  const rawMode = formData.get("mode");
  let preprocessMode: PreprocessMode = "standard";
  if (rawMode !== null) {
    if (rawMode !== "standard" && rawMode !== "low_quality") {
      return NextResponse.json(
        { error: "Mode pra-pemrosesan tidak valid." },
        { status: 400 },
      );
    }
    preprocessMode = rawMode;
  }

  let preprocessed: Awaited<ReturnType<typeof preprocessImage>>;
  try {
    preprocessed = await preprocessImage(buffer, MODEL_IMGSZ, preprocessMode);
  } catch {
    return NextResponse.json(
      { error: "File bukan gambar yang valid atau tidak dapat dibaca." },
      { status: 400 },
    );
  }

  const classes = loadClasses();
  const kb = loadHalalKb();
  const thresholds = loadThresholds();

  const rawOutput = await runInference(preprocessed.tensor, MODEL_IMGSZ);
  // Gunakan jumlah kelas sesuai dimensi output model ONNX aktif agar tetap kompatibel
  // selama best.onnx 36 kelas belum selesai dilatih dan diekspor ulang.
  const modelClasses = Math.min(
    classes.length,
    Math.max(0, Math.floor(rawOutput.length / NUM_BOXES) - 4),
  );
  const rawDetections = postprocess(
    rawOutput,
    modelClasses,
    NUM_BOXES,
    preprocessed.letterbox,
    thresholds.conf_threshold,
    thresholds.iou_threshold,
  );

  const dishes = rawDetections.map((det) =>
    evaluateDishStatus(det, classes, kb, thresholds),
  );
  const worst_status = computeWorstStatus(dishes.map((dish) => dish.status));
  const latency_ms = Math.round(performance.now() - startedAt);

  const payload: DetectResponse = {
    image: {
      width: preprocessed.letterbox.origWidth,
      height: preprocessed.letterbox.origHeight,
    },
    dishes,
    worst_status,
    model_version: MODEL_VERSION,
    latency_ms,
    preprocess_mode: preprocessMode,
    is_blurry: preprocessed.isBlurry,
  };

  return NextResponse.json(payload, { status: 200 });
}
