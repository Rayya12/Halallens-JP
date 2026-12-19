import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";
import {
  BLUR_LAPLACIAN_THRESHOLD,
  computeLetterbox,
  preprocessImage,
} from "@/lib/inference/preprocess";
import { postprocess } from "@/lib/inference/postprocess";
import { runInference } from "@/lib/inference/session";

interface GoldenDetection {
  class_id: number;
  class_key: string;
  confidence: number;
  box: [number, number, number, number];
}

interface GoldenImage {
  file: string;
  width: number;
  height: number;
  detections: GoldenDetection[];
}

interface GoldenFile {
  model: string;
  imgsz: number;
  conf: number;
  iou: number;
  agnostic_nms: boolean;
  images: GoldenImage[];
}

describe("computeLetterbox", () => {
  it("computes symmetric padding for square 384x384 to 640", () => {
    const info = computeLetterbox(384, 384, 640);
    expect(info.scale).toBeCloseTo(640 / 384, 6);
    expect(info.padLeft).toBe(0);
    expect(info.padTop).toBe(0);
  });

  it("computes vertical padding for landscape 1280x960 to 640", () => {
    const info = computeLetterbox(1280, 960, 640);
    expect(info.scale).toBeCloseTo(0.5, 6);
    expect(info.padLeft).toBe(0);
    expect(info.padTop).toBe(80);
  });

  it("computes horizontal padding for portrait 960x1280 to 640", () => {
    const info = computeLetterbox(960, 1280, 640);
    expect(info.scale).toBeCloseTo(0.5, 6);
    expect(info.padLeft).toBe(80);
    expect(info.padTop).toBe(0);
  });
});

describe("postprocess", () => {
  it("applies confidence filter, class-agnostic NMS, and un-letterboxing", () => {
    const numClasses = 36;
    const numBoxes = 8400;
    const data = new Float32Array((4 + numClasses) * numBoxes);

    const setCandidate = (
      idx: number,
      cx: number,
      cy: number,
      w: number,
      h: number,
      classId: number,
      score: number,
    ) => {
      data[0 * numBoxes + idx] = cx;
      data[1 * numBoxes + idx] = cy;
      data[2 * numBoxes + idx] = w;
      data[3 * numBoxes + idx] = h;
      data[(4 + classId) * numBoxes + idx] = score;
    };

    // Candidate 0: high score class 0
    setCandidate(0, 320, 320, 200, 100, 0, 0.9);
    // Candidate 1: overlapping box, different class 12, lower score -> suppressed by class-agnostic NMS
    setCandidate(1, 325, 320, 200, 100, 12, 0.75);
    // Candidate 2: low score < 0.25 -> filtered out
    setCandidate(2, 100, 100, 50, 50, 5, 0.2);

    const letterbox = computeLetterbox(1280, 960, 640); // scale=0.5, padTop=80
    const results = postprocess(data, numClasses, numBoxes, letterbox, 0.25, 0.45);

    expect(results).toHaveLength(1);
    expect(results[0].classId).toBe(0);
    expect(results[0].confidence).toBeCloseTo(0.9, 4);
    // x1 = (220 - 0)/0.5 = 440, y1 = (270 - 80)/0.5 = 380, x2 = (420 - 0)/0.5 = 840, y2 = (370 - 80)/0.5 = 580
    expect(results[0].box[0]).toBeCloseTo(440, 1);
    expect(results[0].box[1]).toBeCloseTo(380, 1);
    expect(results[0].box[2]).toBeCloseTo(840, 1);
    expect(results[0].box[3]).toBeCloseTo(580, 1);
  });
});

describe("golden test against best.onnx", () => {
  it("matches web/tests/golden/golden.json within 2 px box and 0.01 score", async () => {
    const goldenDir = path.resolve(process.cwd(), "tests", "golden");
    const golden: GoldenFile = JSON.parse(
      fs.readFileSync(path.join(goldenDir, "golden.json"), "utf-8"),
    );

    for (const item of golden.images) {
      const imagePath = path.join(goldenDir, "images", item.file);
      const buffer = fs.readFileSync(imagePath);
      const { tensor, letterbox } = await preprocessImage(buffer, golden.imgsz);

      expect(letterbox.origWidth).toBe(item.width);
      expect(letterbox.origHeight).toBe(item.height);

      const output = await runInference(tensor, golden.imgsz);
      const modelClasses = Math.max(0, Math.floor(output.length / 8400) - 4);
      const detections = postprocess(
        output,
        modelClasses,
        8400,
        letterbox,
        golden.conf,
        golden.iou,
      );

      expect(detections).toHaveLength(item.detections.length);

      for (let i = 0; i < item.detections.length; i += 1) {
        const expected = item.detections[i];
        const actual = detections[i];
        expect(actual.classId).toBe(expected.class_id);
        expect(Math.abs(actual.confidence - expected.confidence)).toBeLessThanOrEqual(0.01);
        for (let c = 0; c < 4; c += 1) {
          expect(Math.abs(actual.box[c] - expected.box[c])).toBeLessThanOrEqual(2.0);
        }
      }
    }
  }, 30000);
});

describe("preprocessImage low_quality mode & blur detection", () => {
  it("flags blurred images while keeping sharp images non-blurry", async () => {
    const samplePath = path.resolve(
      process.cwd(),
      "tests",
      "golden",
      "images",
      "00485a1e4b3c.jpg",
    );
    const crispBuffer = fs.readFileSync(samplePath);
    const blurredBuffer = await sharp(crispBuffer).blur(1.8).jpeg({ quality: 85 }).toBuffer();

    const crisp = await preprocessImage(crispBuffer, 640, "standard");
    const blurred = await preprocessImage(blurredBuffer, 640, "standard");

    expect(crisp.isBlurry).toBe(false);
    expect(crisp.blurScore).toBeGreaterThanOrEqual(BLUR_LAPLACIAN_THRESHOLD);
    expect(blurred.isBlurry).toBe(true);
    expect(blurred.blurScore).toBeLessThan(BLUR_LAPLACIAN_THRESHOLD);
  });

  it("applies contrast enhancement in low_quality mode and preserves pre-enhancement blur status", async () => {
    const samplePath = path.resolve(
      process.cwd(),
      "tests",
      "golden",
      "images",
      "00485a1e4b3c.jpg",
    );
    const dimBlurredBuffer = await sharp(fs.readFileSync(samplePath))
      .modulate({ brightness: 0.72 })
      .linear(0.75, 18)
      .blur(1.6)
      .jpeg({ quality: 45 })
      .toBuffer();

    const standard = await preprocessImage(dimBlurredBuffer, 640, "standard");
    const enhanced = await preprocessImage(dimBlurredBuffer, 640, "low_quality");

    expect(enhanced.tensor).toHaveLength(3 * 640 * 640);
    expect(enhanced.isBlurry).toBe(true);
    expect(enhanced.blurScore).toBeLessThan(BLUR_LAPLACIAN_THRESHOLD);

    // Pastikan rentang nilai kanal di area gambar meluas setelah normalize + CLAHE.
    const sampleSpan = (tensor: Float32Array): number => {
      let min = 1;
      let max = 0;
      for (let y = 0; y < 640; y += 8) {
        for (let x = 0; x < 640; x += 8) {
          const v = tensor[y * 640 + x];
          if (v < min) min = v;
          if (v > max) max = v;
        }
      }
      return max - min;
    };

    expect(sampleSpan(enhanced.tensor)).toBeGreaterThan(sampleSpan(standard.tensor));
  });

  it("handles very small images safely in low_quality mode without CLAHE window errors", async () => {
    for (const size of [4, 16]) {
      const tiny = await sharp({
        create: {
          width: size,
          height: size,
          channels: 3,
          background: { r: 90, g: 110, b: 130 },
        },
      })
        .png()
        .toBuffer();

      const result = await preprocessImage(tiny, 640, "low_quality");
      expect(result.letterbox.origWidth).toBe(size);
      expect(result.letterbox.origHeight).toBe(size);
      expect(result.tensor).toHaveLength(3 * 640 * 640);
      expect(Number.isFinite(result.blurScore)).toBe(true);
    }
  });
});
