import { describe, expect, it } from "vitest";
import { cameraErrorMessage, fitWithin } from "@/lib/camera/errors";

describe("kamera", () => {
  it("menjelaskan izin yang ditolak dan kamera yang tidak ada", () => {
    expect(cameraErrorMessage(new DOMException("", "NotAllowedError"))).toContain("Izin kamera");
    expect(cameraErrorMessage(new DOMException("", "NotFoundError"))).toContain("tidak ditemukan");
    expect(cameraErrorMessage("apa saja")).toContain("tidak bisa dibuka");
  });

  it("mengecilkan frame tanpa mengubah rasio dan tidak memperbesar", () => {
    expect(fitWithin(1920, 1080, 640)).toEqual({ width: 640, height: 360 });
    expect(fitWithin(320, 240, 640)).toEqual({ width: 320, height: 240 });
  });
});
