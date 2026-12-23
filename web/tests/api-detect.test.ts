import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";
import { z } from "zod";
import { POST } from "@/app/api/detect/route";

const detectResponseSchema = z.object({
  image: z.object({
    width: z.number().int().positive(),
    height: z.number().int().positive(),
  }),
  dishes: z.array(
    z.object({
      box: z.tuple([z.number(), z.number(), z.number(), z.number()]),
      class_key: z.string(),
      display_name: z.string(),
      name_ja: z.string(),
      ask_staff: z.string(),
      confidence: z.number().min(0).max(1),
      status: z.enum(["MERAH", "KUNING", "HIJAU"]),
      reason: z.string(),
      uncertain: z.boolean(),
      escalated: z.boolean(),
    }),
  ),
  worst_status: z.enum(["MERAH", "KUNING", "HIJAU"]),
  model_version: z.string(),
  latency_ms: z.number().nonnegative(),
  preprocess_mode: z.enum(["standard", "low_quality"]),
  is_blurry: z.boolean(),
});

function buildMultipartRequest(file: File, mode?: string): Request {
  const form = new FormData();
  form.append("image", file);
  if (mode !== undefined) {
    form.append("mode", mode);
  }
  return new Request("http://localhost/api/detect", {
    method: "POST",
    body: form,
  });
}

describe("POST /api/detect", () => {
  it("returns 400 when uploaded file is plain text", async () => {
    const file = new File(["bukan gambar"], "catatan.txt", {
      type: "text/plain",
    });
    const response = await POST(buildMultipartRequest(file));
    expect(response.status).toBe(400);
  });

  it("returns 413 when uploaded file exceeds 10 MB", async () => {
    const oversized = new Uint8Array(10 * 1024 * 1024 + 1);
    const file = new File([oversized], "besar.jpg", { type: "image/jpeg" });
    const response = await POST(buildMultipartRequest(file));
    expect(response.status).toBe(413);
  });

  it("returns 200 with valid schema for a real test image", async () => {
    const samplePath = path.resolve(
      process.cwd(),
      "tests",
      "golden",
      "images",
      "00485a1e4b3c.jpg",
    );
    const bytes = fs.readFileSync(samplePath);
    const file = new File([bytes], "00485a1e4b3c.jpg", { type: "image/jpeg" });

    const response = await POST(buildMultipartRequest(file));
    expect(response.status).toBe(200);

    const json = await response.json();
    const parsed = detectResponseSchema.parse(json);
    expect(parsed.dishes.length).toBeGreaterThanOrEqual(1);
    expect(parsed.worst_status).toBe("MERAH");
    expect(parsed.model_version).toBe("y11s_640_v1");
    expect(parsed.preprocess_mode).toBe("standard");
    expect(parsed.is_blurry).toBe(false);
  }, 30000);

  it("supports mode=low_quality on dim blurred image and rejects invalid mode", async () => {
    const samplePath = path.resolve(
      process.cwd(),
      "tests",
      "golden",
      "images",
      "00485a1e4b3c.jpg",
    );
    const dimBlurredBytes = await sharp(fs.readFileSync(samplePath))
      .modulate({ brightness: 0.72 })
      .linear(0.75, 18)
      .blur(1.6)
      .jpeg({ quality: 45 })
      .toBuffer();

    const badModeRes = await POST(
      buildMultipartRequest(
        new File([new Uint8Array(dimBlurredBytes)], "buram.jpg", { type: "image/jpeg" }),
        "unknown_mode",
      ),
    );
    expect(badModeRes.status).toBe(400);

    const lowRes = await POST(
      buildMultipartRequest(
        new File([new Uint8Array(dimBlurredBytes)], "buram.jpg", { type: "image/jpeg" }),
        "low_quality",
      ),
    );
    expect(lowRes.status).toBe(200);
    const parsed = detectResponseSchema.parse(await lowRes.json());
    expect(parsed.preprocess_mode).toBe("low_quality");
    expect(parsed.is_blurry).toBe(true);
    expect(parsed.dishes[0]?.class_key).toBe("mapo_tofu");
  }, 30000);
});
