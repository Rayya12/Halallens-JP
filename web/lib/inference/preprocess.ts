import sharp from "sharp";
import type { LetterboxInfo, PreprocessMode } from "@/lib/halal/types";

export const BLUR_LAPLACIAN_THRESHOLD = 14;

const CLAHE_TILE_SIZE = 64;
const CLAHE_MAX_SLOPE = 2;
const MIN_CLAHE_SIZE = 8;
const PAD_VALUE = 114 / 255.0;

export interface PreprocessedImage {
  tensor: Float32Array;
  letterbox: LetterboxInfo;
  blurScore: number;
  isBlurry: boolean;
}

export function computeLetterbox(
  origWidth: number,
  origHeight: number,
  targetSize = 640,
): LetterboxInfo {
  const scale = Math.min(targetSize / origWidth, targetSize / origHeight);
  const newWidth = Math.round(origWidth * scale);
  const newHeight = Math.round(origHeight * scale);
  const padLeft = Math.floor((targetSize - newWidth) / 2);
  const padTop = Math.floor((targetSize - newHeight) / 2);

  return {
    origWidth,
    origHeight,
    targetSize,
    scale,
    padLeft,
    padTop,
  };
}

function computeLaplacianVarianceFromLuma(
  luma: Float32Array,
  width: number,
  height: number,
): number {
  if (width < 3 || height < 3) {
    return 0;
  }
  let sum = 0;
  let sumSq = 0;
  let count = 0;

  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const idx = y * width + x;
      const lap =
        luma[idx - width] +
        luma[idx + width] +
        luma[idx - 1] +
        luma[idx + 1] -
        4 * luma[idx];
      sum += lap;
      sumSq += lap * lap;
      count += 1;
    }
  }

  if (count === 0) {
    return 0;
  }
  const mean = sum / count;
  return Math.max(0, sumSq / count - mean * mean);
}

function computeRgbLaplacianVariance(
  rgb: Uint8Array,
  width: number,
  height: number,
): number {
  const luma = new Float32Array(width * height);
  for (let i = 0; i < width * height; i += 1) {
    const base = i * 3;
    luma[i] = 0.299 * rgb[base] + 0.587 * rgb[base + 1] + 0.114 * rgb[base + 2];
  }
  return computeLaplacianVarianceFromLuma(luma, width, height);
}

function computeTensorLaplacianVariance(
  tensor: Float32Array,
  letterbox: LetterboxInfo,
): number {
  const newWidth = Math.round(letterbox.origWidth * letterbox.scale);
  const newHeight = Math.round(letterbox.origHeight * letterbox.scale);
  const planeSize = letterbox.targetSize * letterbox.targetSize;
  const luma = new Float32Array(newWidth * newHeight);

  for (let y = 0; y < newHeight; y += 1) {
    const srcRow = (y + letterbox.padTop) * letterbox.targetSize + letterbox.padLeft;
    const dstRow = y * newWidth;
    for (let x = 0; x < newWidth; x += 1) {
      const idx = srcRow + x;
      luma[dstRow + x] =
        (0.299 * tensor[idx] +
          0.587 * tensor[planeSize + idx] +
          0.114 * tensor[2 * planeSize + idx]) *
        255;
    }
  }

  return computeLaplacianVarianceFromLuma(luma, newWidth, newHeight);
}

function bilinearResizeToChwTensor(
  data: Uint8Array,
  origWidth: number,
  origHeight: number,
  letterbox: LetterboxInfo,
): Float32Array {
  const newWidth = Math.round(origWidth * letterbox.scale);
  const newHeight = Math.round(origHeight * letterbox.scale);
  const planeSize = letterbox.targetSize * letterbox.targetSize;
  const tensor = new Float32Array(3 * planeSize);
  tensor.fill(PAD_VALUE);

  const scaleX = origWidth / newWidth;
  const scaleY = origHeight / newHeight;

  for (let dy = 0; dy < newHeight; dy += 1) {
    const sy = Math.max(0, Math.min(origHeight - 1, (dy + 0.5) * scaleY - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(origHeight - 1, y0 + 1);
    const wy = sy - y0;
    const outY = dy + letterbox.padTop;

    for (let dx = 0; dx < newWidth; dx += 1) {
      const sx = Math.max(0, Math.min(origWidth - 1, (dx + 0.5) * scaleX - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(origWidth - 1, x0 + 1);
      const wx = sx - x0;

      const idx00 = (y0 * origWidth + x0) * 3;
      const idx10 = (y0 * origWidth + x1) * 3;
      const idx01 = (y1 * origWidth + x0) * 3;
      const idx11 = (y1 * origWidth + x1) * 3;
      const outIdx = outY * letterbox.targetSize + (dx + letterbox.padLeft);

      for (let c = 0; c < 3; c += 1) {
        const v0 = data[idx00 + c] * (1 - wx) + data[idx10 + c] * wx;
        const v1 = data[idx01 + c] * (1 - wx) + data[idx11 + c] * wx;
        const val = Math.round(v0 * (1 - wy) + v1 * wy);
        tensor[c * planeSize + outIdx] = val / 255.0;
      }
    }
  }

  return tensor;
}

function packResizedRgbToChwTensor(
  rgb: Uint8Array,
  newWidth: number,
  newHeight: number,
  letterbox: LetterboxInfo,
): Float32Array {
  const planeSize = letterbox.targetSize * letterbox.targetSize;
  const tensor = new Float32Array(3 * planeSize);
  tensor.fill(PAD_VALUE);

  for (let y = 0; y < newHeight; y += 1) {
    const outRow = (y + letterbox.padTop) * letterbox.targetSize + letterbox.padLeft;
    const srcRow = y * newWidth * 3;
    for (let x = 0; x < newWidth; x += 1) {
      const srcIdx = srcRow + x * 3;
      const outIdx = outRow + x;
      tensor[outIdx] = rgb[srcIdx] / 255.0;
      tensor[planeSize + outIdx] = rgb[srcIdx + 1] / 255.0;
      tensor[2 * planeSize + outIdx] = rgb[srcIdx + 2] / 255.0;
    }
  }

  return tensor;
}

/**
 * Validasi gambar lewat metadata sharp, rotasi EXIF, letterbox 640x640 (padding 114),
 * dan konversi ke Float32Array CHW ternormalisasi [0, 1].
 * Pada mode `low_quality`, terapkan normalize + CLAHE ringan untuk foto redup/buram.
 */
export async function preprocessImage(
  buffer: Buffer,
  targetSize = 640,
  mode: PreprocessMode = "standard",
): Promise<PreprocessedImage> {
  const rotated = sharp(buffer).rotate();
  const metadata = await rotated.metadata();
  if (!metadata.width || !metadata.height) {
    throw new Error("File bukan gambar yang valid.");
  }

  const { data, info } = await rotated
    .removeAlpha()
    .toColorspace("srgb")
    .raw()
    .toBuffer({ resolveWithObject: true });

  const origWidth = info.width;
  const origHeight = info.height;
  const letterbox = computeLetterbox(origWidth, origHeight, targetSize);

  if (mode === "standard") {
    const tensor = bilinearResizeToChwTensor(data, origWidth, origHeight, letterbox);
    const blurScore = computeTensorLaplacianVariance(tensor, letterbox);
    return {
      tensor,
      letterbox,
      blurScore,
      isBlurry: blurScore < BLUR_LAPLACIAN_THRESHOLD,
    };
  }

  const newWidth = Math.round(origWidth * letterbox.scale);
  const newHeight = Math.round(origHeight * letterbox.scale);
  const resizedRaw = await sharp(data, {
    raw: { width: origWidth, height: origHeight, channels: 3 },
  })
    .resize(newWidth, newHeight, { kernel: "linear", fit: "fill" })
    .raw()
    .toBuffer();

  // Ukur ketajaman sebelum peningkat kontras agar deteksi blur konsisten antar-mode.
  const blurScore = computeRgbLaplacianVariance(resizedRaw, newWidth, newHeight);

  let enhancedPipeline = sharp(resizedRaw, {
    raw: { width: newWidth, height: newHeight, channels: 3 },
  }).normalize();

  if (newWidth >= MIN_CLAHE_SIZE && newHeight >= MIN_CLAHE_SIZE) {
    enhancedPipeline = enhancedPipeline.clahe({
      width: Math.min(CLAHE_TILE_SIZE, newWidth),
      height: Math.min(CLAHE_TILE_SIZE, newHeight),
      maxSlope: CLAHE_MAX_SLOPE,
    });
  }

  const enhancedRaw = await enhancedPipeline.raw().toBuffer();
  const tensor = packResizedRgbToChwTensor(enhancedRaw, newWidth, newHeight, letterbox);

  return {
    tensor,
    letterbox,
    blurScore,
    isBlurry: blurScore < BLUR_LAPLACIAN_THRESHOLD,
  };
}
