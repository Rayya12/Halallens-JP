import fs from "node:fs";
import path from "node:path";
import { loadClasses, loadHalalKb, loadThresholds } from "@/lib/halal/data";

export const MIN_VALID_MODEL_BYTES = 1_000_000;

export interface HealthStatus {
  ok: boolean;
  data_ready: boolean;
  model_ready: boolean;
  classes_count: number;
  model_bytes: number;
  error?: string;
}

export interface HealthCheckOptions {
  modelPath?: string;
  minModelBytes?: number;
}

export function resolveActiveModelPath(): string {
  const fromWeb = path.resolve(process.cwd(), "models", "best.onnx");
  if (fs.existsSync(fromWeb)) {
    return fromWeb;
  }
  return path.resolve(process.cwd(), "web", "models", "best.onnx");
}

/**
 * Memeriksa kesiapan basis data halal dan keberadaan model ONNX yang valid
 * untuk endpoint healthcheck deploy (Railway/Docker).
 */
export function getHealthStatus(options: HealthCheckOptions = {}): HealthStatus {
  const minModelBytes = options.minModelBytes ?? MIN_VALID_MODEL_BYTES;
  let dataReady = false;
  let classesCount = 0;
  let dataError: string | undefined;

  try {
    const classes = loadClasses();
    loadHalalKb();
    loadThresholds();
    classesCount = classes.length;
    dataReady = classesCount > 0;
  } catch (err) {
    dataError = err instanceof Error ? err.message : "Gagal memuat data halal.";
  }

  const modelPath = options.modelPath ?? resolveActiveModelPath();
  let modelBytes = 0;
  let modelReady = false;
  let modelError: string | undefined;

  if (fs.existsSync(/*turbopackIgnore: true*/ modelPath)) {
    modelBytes = fs.statSync(/*turbopackIgnore: true*/ modelPath).size;
    if (modelBytes >= minModelBytes) {
      modelReady = true;
    } else {
      modelError = "Model best.onnx belum lengkap atau hanya file pointer.";
    }
  } else {
    modelError = "Model models/best.onnx tidak ditemukan.";
  }

  const ok = dataReady && modelReady;
  const error = dataError ?? modelError;

  return error
    ? {
        ok,
        data_ready: dataReady,
        model_ready: modelReady,
        classes_count: classesCount,
        model_bytes: modelBytes,
        error,
      }
    : {
        ok,
        data_ready: dataReady,
        model_ready: modelReady,
        classes_count: classesCount,
        model_bytes: modelBytes,
      };
}
