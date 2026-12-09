import sharp from "sharp";
import type { LetterboxInfo } from "@/lib/halal/types";

export interface PreprocessedImage {
  tensor: Float32Array;
  letterbox: LetterboxInfo;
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

/**
 * Validasi gambar lewat metadata sharp, rotasi EXIF, letterbox 640x640 (padding 114),
 * dan konversi ke Float32Array CHW ternormalisasi [0, 1].
 */
export async function preprocessImage(
  buffer: Buffer,
  targetSize = 640,
): Promise<PreprocessedImage> {
  const rotated = sharp(buffer).rotate();
  const metadata = await rotated.metadata();
  const origWidth = metadata.width;
  const origHeight = metadata.height;

  if (!origWidth || !origHeight) {
    throw new Error("File bukan gambar yang valid.");
  }

  const letterbox = computeLetterbox(origWidth, origHeight, targetSize);
  const newWidth = Math.round(origWidth * letterbox.scale);
  const newHeight = Math.round(origHeight * letterbox.scale);
  const { data } = await rotated
    .removeAlpha()
    .toColorspace("srgb")
    .raw()
    .toBuffer({ resolveWithObject: true });

  const planeSize = targetSize * targetSize;
  const tensor = new Float32Array(3 * planeSize);
  const padVal = 114 / 255.0;
  tensor.fill(padVal);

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
      const outIdx = outY * targetSize + (dx + letterbox.padLeft);

      for (let c = 0; c < 3; c += 1) {
        const v0 = data[idx00 + c] * (1 - wx) + data[idx10 + c] * wx;
        const v1 = data[idx01 + c] * (1 - wx) + data[idx11 + c] * wx;
        const val = Math.round(v0 * (1 - wy) + v1 * wy);
        tensor[c * planeSize + outIdx] = val / 255.0;
      }
    }
  }

  return { tensor, letterbox };
}
