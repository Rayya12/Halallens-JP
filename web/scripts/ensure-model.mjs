import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

export const DEFAULT_MIN_MODEL_BYTES = 1_000_000;

/**
 * @typedef {Object} EnsureModelOptions
 * @property {string} [modelPath]
 * @property {string} [modelUrl]
 * @property {number} [minBytes]
 * @property {boolean} [optional]
 * @property {typeof fetch} [fetchImpl]
 */

/**
 * @typedef {Object} EnsureModelResult
 * @property {boolean} ready
 * @property {boolean} downloaded
 * @property {string} path
 * @property {number} bytes
 */

/**
 * Menentukan lokasi target file `models/best.onnx` berdasarkan working directory aktif.
 * @returns {string}
 */
export function resolveDefaultModelPath() {
  const inWeb = path.resolve(process.cwd(), "models", "best.onnx");
  if (fs.existsSync(path.dirname(inWeb))) {
    return inWeb;
  }
  const fromRoot = path.resolve(process.cwd(), "web", "models", "best.onnx");
  if (fs.existsSync(path.dirname(fromRoot))) {
    return fromRoot;
  }
  return inWeb;
}

/**
 * Memastikan file model ONNX tersedia dan bukan file pointer kosong/Git LFS.
 * Jika belum ada dan `MODEL_URL` disetel, file diunduh secara atomik.
 * @param {EnsureModelOptions} [options]
 * @returns {Promise<EnsureModelResult>}
 */
export async function ensureModel(options = {}) {
  const modelPath = options.modelPath ?? resolveDefaultModelPath();
  const minBytes = options.minBytes ?? DEFAULT_MIN_MODEL_BYTES;
  const optional = options.optional ?? false;
  const modelUrl = (options.modelUrl ?? process.env.MODEL_URL ?? "").trim();
  const fetchImpl = options.fetchImpl ?? fetch;

  if (fs.existsSync(modelPath)) {
    const existingSize = fs.statSync(modelPath).size;
    if (existingSize >= minBytes) {
      return {
        ready: true,
        downloaded: false,
        path: modelPath,
        bytes: existingSize,
      };
    }
    console.warn(
      `[HalalLens] File ${modelPath} berukuran ${existingSize} byte (terlalu kecil / pointer LFS); mencoba unduh ulang.`,
    );
  }

  if (!modelUrl) {
    const message =
      "Model models/best.onnx tidak ditemukan dan env MODEL_URL belum disetel. " +
      "Setel MODEL_URL di Railway Variables ke direct download URL file best.onnx (mis. GitHub Release asset).";
    if (optional) {
      console.log(`[HalalLens] ${message}`);
      return {
        ready: false,
        downloaded: false,
        path: modelPath,
        bytes: 0,
      };
    }
    throw new Error(message);
  }

  let parsedUrl;
  try {
    parsedUrl = new URL(modelUrl);
  } catch {
    throw new Error(`MODEL_URL tidak valid: ${modelUrl}`);
  }
  if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") {
    throw new Error(`Protokol MODEL_URL harus http/https, diterima: ${parsedUrl.protocol}`);
  }

  console.log(`[HalalLens] Mengunduh model ONNX dari MODEL_URL ke ${modelPath}...`);
  const response = await fetchImpl(parsedUrl.toString(), { redirect: "follow" });
  if (!response.ok) {
    throw new Error(
      `Gagal mengunduh model dari MODEL_URL (HTTP ${response.status} ${response.statusText}).`,
    );
  }

  const contentType = (response.headers.get("content-type") ?? "").toLowerCase();
  if (contentType.includes("text/html")) {
    throw new Error(
      "Respons MODEL_URL berupa halaman HTML, bukan file biner ONNX. Pastikan URL mengarah ke direct download.",
    );
  }

  if (!response.body) {
    throw new Error("Respons MODEL_URL tidak memiliki body stream.");
  }

  fs.mkdirSync(path.dirname(modelPath), { recursive: true });
  const tmpPath = `${modelPath}.tmp`;
  const writer = fs.createWriteStream(tmpPath);
  const reader = response.body.getReader();
  let totalBytes = 0;
  let checkedHeader = false;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (!value || value.byteLength === 0) {
        continue;
      }
      if (!checkedHeader) {
        checkedHeader = true;
        const head = Buffer.from(value.subarray(0, 64)).toString("utf-8").trimStart().toLowerCase();
        if (head.startsWith("<!doctype") || head.startsWith("<html")) {
          throw new Error(
            "Isi file dari MODEL_URL tampak seperti HTML, bukan file biner ONNX.",
          );
        }
        if (head.startsWith("version https://git-lfs")) {
          throw new Error(
            "Isi file dari MODEL_URL adalah pointer Git LFS, bukan biner ONNX asli.",
          );
        }
      }
      totalBytes += value.byteLength;
      if (!writer.write(value)) {
        await new Promise((resolve) => writer.once("drain", resolve));
      }
    }

    await new Promise((resolve, reject) => {
      writer.on("error", reject);
      writer.end(resolve);
    });

    if (totalBytes < minBytes) {
      throw new Error(
        `Ukuran model hasil unduhan hanya ${totalBytes} byte (< ${minBytes} byte).`,
      );
    }

    fs.renameSync(tmpPath, modelPath);
    console.log(`[HalalLens] Model ONNX siap (${totalBytes} byte).`);
    return {
      ready: true,
      downloaded: true,
      path: modelPath,
      bytes: totalBytes,
    };
  } catch (err) {
    writer.destroy();
    if (fs.existsSync(tmpPath)) {
      fs.rmSync(tmpPath, { force: true });
    }
    throw err;
  }
}

const invokedDirectly =
  typeof process.argv[1] === "string" &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (invokedDirectly) {
  const optional = process.argv.includes("--optional");
  ensureModel({ optional }).catch((err) => {
    console.error(`[HalalLens] ${err instanceof Error ? err.message : String(err)}`);
    process.exit(1);
  });
}
