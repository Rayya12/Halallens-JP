import { describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { GET as getHealth } from "@/app/api/health/route";
import { getHealthStatus } from "@/lib/health";
import { ensureModel } from "../scripts/ensure-model.mjs";

describe("health status", () => {
  it("reports ok when data/ and best.onnx exist", async () => {
    const status = getHealthStatus();
    expect(status.data_ready).toBe(true);
    expect(status.classes_count).toBeGreaterThanOrEqual(24);
    expect(status.model_ready).toBe(true);
    expect(status.ok).toBe(true);

    const response = await getHealth();
    expect(response.status).toBe(200);
    const body = (await response.json()) as { ok: boolean; model_ready: boolean };
    expect(body.ok).toBe(true);
    expect(body.model_ready).toBe(true);
  });

  it("reports not ready when model is missing or only a pointer file", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "hl-health-"));
    const missingPath = path.join(tmpDir, "missing.onnx");
    const missingStatus = getHealthStatus({ modelPath: missingPath });
    expect(missingStatus.ok).toBe(false);
    expect(missingStatus.model_ready).toBe(false);
    expect(missingStatus.model_bytes).toBe(0);

    const pointerPath = path.join(tmpDir, "pointer.onnx");
    fs.writeFileSync(
      pointerPath,
      "version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 37982728\n",
    );
    const pointerStatus = getHealthStatus({ modelPath: pointerPath });
    expect(pointerStatus.ok).toBe(false);
    expect(pointerStatus.model_ready).toBe(false);
    expect(pointerStatus.model_bytes).toBeLessThan(1_000_000);
  });
});

describe("ensureModel", () => {
  it("skips download when valid model file already exists", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "hl-model-ok-"));
    const modelPath = path.join(tmpDir, "best.onnx");
    fs.writeFileSync(modelPath, Buffer.alloc(1024, 1));

    const result = await ensureModel({
      modelPath,
      minBytes: 512,
      modelUrl: "",
      optional: false,
    });
    expect(result.ready).toBe(true);
    expect(result.downloaded).toBe(false);
  });

  it("allows missing model only when optional=true and throws when required without MODEL_URL", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "hl-model-miss-"));
    const modelPath = path.join(tmpDir, "best.onnx");

    const optionalRes = await ensureModel({
      modelPath,
      modelUrl: "",
      optional: true,
    });
    expect(optionalRes.ready).toBe(false);

    await expect(
      ensureModel({
        modelPath,
        modelUrl: "",
        optional: false,
      }),
    ).rejects.toThrow(/MODEL_URL/);
  });

  it("downloads model atomically and rejects HTML error responses", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "hl-model-dl-"));
    const modelPath = path.join(tmpDir, "best.onnx");
    // Simulasikan file pointer Git LFS yang harus diganti
    fs.writeFileSync(modelPath, "version https://git-lfs.github.com/spec/v1\n");

    const htmlFetch: typeof fetch = async () =>
      new Response("<html><body>Not direct binary</body></html>", {
        status: 200,
        headers: { "content-type": "text/html; charset=utf-8" },
      });

    await expect(
      ensureModel({
        modelPath,
        minBytes: 512,
        modelUrl: "https://example.com/best.onnx",
        optional: false,
        fetchImpl: htmlFetch,
      }),
    ).rejects.toThrow(/HTML/);
    expect(fs.existsSync(`${modelPath}.tmp`)).toBe(false);

    const payload = Buffer.alloc(2048, 7);
    const binaryFetch: typeof fetch = async () =>
      new Response(payload, {
        status: 200,
        headers: { "content-type": "application/octet-stream" },
      });

    const result = await ensureModel({
      modelPath,
      minBytes: 512,
      modelUrl: "https://example.com/best.onnx",
      optional: false,
      fetchImpl: binaryFetch,
    });
    expect(result.ready).toBe(true);
    expect(result.downloaded).toBe(true);
    expect(result.bytes).toBe(2048);
    expect(fs.statSync(modelPath).size).toBe(2048);
  });
});
