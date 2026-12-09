import type { LetterboxInfo, RawDetection } from "@/lib/halal/types";

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function computeIoU(
  a: [number, number, number, number],
  b: [number, number, number, number],
): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);

  const interW = Math.max(0, x2 - x1);
  const interH = Math.max(0, y2 - y1);
  const interArea = interW * interH;
  if (interArea <= 0) {
    return 0;
  }

  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const unionArea = areaA + areaB - interArea;
  return unionArea > 0 ? interArea / unionArea : 0;
}

/**
 * Mengubah output YOLO [1, 4 + numClasses, numBoxes] menjadi daftar deteksi
 * di koordinat gambar asli dengan NMS class-agnostic.
 */
export function postprocess(
  output: Float32Array,
  numClasses: number,
  numBoxes: number,
  letterbox: LetterboxInfo,
  confThreshold = 0.25,
  iouThreshold = 0.45,
): RawDetection[] {
  const candidates: RawDetection[] = [];

  for (let i = 0; i < numBoxes; i += 1) {
    let bestClass = 0;
    let bestScore = -1;
    const scores = new Array<number>(numClasses);

    for (let c = 0; c < numClasses; c += 1) {
      const score = output[(4 + c) * numBoxes + i];
      scores[c] = score;
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }

    if (bestScore < confThreshold) {
      continue;
    }

    const cx = output[0 * numBoxes + i];
    const cy = output[1 * numBoxes + i];
    const w = output[2 * numBoxes + i];
    const h = output[3 * numBoxes + i];

    const halfW = w / 2;
    const halfH = h / 2;

    const x1 = clamp(
      (cx - halfW - letterbox.padLeft) / letterbox.scale,
      0,
      letterbox.origWidth,
    );
    const y1 = clamp(
      (cy - halfH - letterbox.padTop) / letterbox.scale,
      0,
      letterbox.origHeight,
    );
    const x2 = clamp(
      (cx + halfW - letterbox.padLeft) / letterbox.scale,
      0,
      letterbox.origWidth,
    );
    const y2 = clamp(
      (cy + halfH - letterbox.padTop) / letterbox.scale,
      0,
      letterbox.origHeight,
    );

    candidates.push({
      classId: bestClass,
      confidence: bestScore,
      box: [x1, y1, x2, y2],
      scores,
    });
  }

  candidates.sort((a, b) => b.confidence - a.confidence);

  const kept: RawDetection[] = [];
  for (const candidate of candidates) {
    let suppressed = false;
    for (const existing of kept) {
      if (computeIoU(candidate.box, existing.box) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(candidate);
    }
  }

  return kept;
}
