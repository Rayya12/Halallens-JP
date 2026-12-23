import { describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  buildPerClassCsv,
  buildSummaryCsv,
  buildSummaryMarkdown,
  filterAndSortClasses,
  formatDelta,
} from "@/lib/evaluation/helpers";
import { loadEvaluationReports } from "@/lib/evaluation/loadReports";
import { GET as getEvaluationAsset } from "@/app/api/evaluasi/asset/route";
import type { ComparisonReport, ComparisonScenario } from "@/lib/evaluation/types";

function makeSampleReport(): ComparisonReport {
  const cm = {
    MERAH: { MERAH: 16, KUNING: 2, HIJAU: 1, TIDAK_TERDETEKSI: 1 },
    KUNING: { MERAH: 1, KUNING: 18, HIJAU: 1, TIDAK_TERDETEKSI: 0 },
    HIJAU: { MERAH: 0, KUNING: 1, HIJAU: 19, TIDAK_TERDETEKSI: 0 },
  };
  const scenario: ComparisonScenario = {
    id: "test_low_quality",
    label: "Test Kondisi Buruk (Redup & Buram)",
    images: 100,
    gt_boxes: 60,
    variants: [
      {
        id: "biasa",
        label: "Biasa (Baseline + Standar)",
        short: "Biasa",
        model_role: "baseline",
        model_name: "best.onnx",
        preprocess_mode: "standard",
        detection: {
          map50: 0.42,
          map50_95: 0.31,
          precision: 0.45,
          recall: 0.4,
          f1: 0.4235,
          preprocess_ms: 1.1,
          inference_ms: 9.2,
          ms_per_image: 10.3,
          blurry_images: 80,
        },
        status_without_escalation: {
          total_gt: 60,
          total_merah: 20,
          recall_merah: 0.5,
          merah_lolos: 0.35,
          status_accuracy: 0.6,
          escalated_count: 0,
          uncertain_count: 5,
          confusion_matrix: cm,
        },
        status_with_escalation: {
          total_gt: 60,
          total_merah: 20,
          recall_merah: 0.55,
          merah_lolos: 0.25,
          status_accuracy: 0.65,
          escalated_count: 3,
          uncertain_count: 5,
          confusion_matrix: cm,
        },
        delta_vs_biasa: {
          map50: 0,
          map50_95: 0,
          f1: 0,
          ms_per_image: 0,
          recall_merah_esc: 0,
          merah_lolos_esc: 0,
          status_accuracy_esc: 0,
        },
        per_class: {
          katsudon: { ap50: 0.35, ap50_95: 0.25, recall50: 0.4 },
          rice: { ap50: 0.65, ap50_95: 0.48, recall50: 0.7 },
        },
      },
      {
        id: "preprocessing",
        label: "Preprocessing (Baseline + Low-Quality)",
        short: "Preprocessing",
        model_role: "baseline",
        model_name: "best.onnx",
        preprocess_mode: "low_quality",
        detection: {
          map50: 0.52,
          map50_95: 0.38,
          precision: 0.54,
          recall: 0.5,
          f1: 0.5192,
          preprocess_ms: 4.4,
          inference_ms: 9.2,
          ms_per_image: 13.6,
          blurry_images: 80,
        },
        status_without_escalation: {
          total_gt: 60,
          total_merah: 20,
          recall_merah: 0.6,
          merah_lolos: 0.22,
          status_accuracy: 0.7,
          escalated_count: 0,
          uncertain_count: 4,
          confusion_matrix: cm,
        },
        status_with_escalation: {
          total_gt: 60,
          total_merah: 20,
          recall_merah: 0.65,
          merah_lolos: 0.15,
          status_accuracy: 0.74,
          escalated_count: 4,
          uncertain_count: 4,
          confusion_matrix: cm,
        },
        delta_vs_biasa: {
          map50: 0.1,
          map50_95: 0.07,
          f1: 0.0957,
          ms_per_image: 3.3,
          recall_merah_esc: 0.1,
          merah_lolos_esc: -0.1,
          status_accuracy_esc: 0.09,
        },
        per_class: {
          katsudon: { ap50: 0.48, ap50_95: 0.33, recall50: 0.52 },
          rice: { ap50: 0.68, ap50_95: 0.5, recall50: 0.72 },
        },
      },
      {
        id: "augmentasi",
        label: "Augmentasi (Model Aug + Standar)",
        short: "Augmentasi",
        model_role: "augmented",
        model_name: "best_aug.onnx",
        preprocess_mode: "standard",
        detection: {
          map50: 0.6,
          map50_95: 0.44,
          precision: 0.62,
          recall: 0.58,
          f1: 0.5993,
          preprocess_ms: 1.1,
          inference_ms: 9.1,
          ms_per_image: 10.2,
          blurry_images: 80,
        },
        status_without_escalation: {
          total_gt: 60,
          total_merah: 20,
          recall_merah: 0.72,
          merah_lolos: 0.15,
          status_accuracy: 0.78,
          escalated_count: 0,
          uncertain_count: 2,
          confusion_matrix: cm,
        },
        status_with_escalation: {
          total_gt: 60,
          total_merah: 20,
          recall_merah: 0.75,
          merah_lolos: 0.1,
          status_accuracy: 0.82,
          escalated_count: 3,
          uncertain_count: 2,
          confusion_matrix: cm,
        },
        delta_vs_biasa: {
          map50: 0.18,
          map50_95: 0.13,
          f1: 0.1758,
          ms_per_image: -0.1,
          recall_merah_esc: 0.2,
          merah_lolos_esc: -0.15,
          status_accuracy_esc: 0.17,
        },
        per_class: {
          katsudon: { ap50: 0.62, ap50_95: 0.45, recall50: 0.65 },
          rice: { ap50: 0.7, ap50_95: 0.52, recall50: 0.74 },
        },
      },
    ],
    qualitative_highlights: [],
  };

  return {
    generated_at: "2026-12-23T10:45:00Z",
    baseline_model: "web/models/best.onnx",
    aug_model: "runs/y11s_640_aug/weights/best.onnx",
    thresholds: { T_RED: 0.2, T_UNSURE: 0.5, conf_threshold: 0.25, iou_threshold: 0.45 },
    classes: [
      { id: 0, key: "katsudon", display_name: "Katsudon", status: "MERAH" },
      { id: 18, key: "rice", display_name: "Nasi putih", status: "HIJAU" },
    ],
    scenarios: [scenario],
  };
}

describe("evaluation helpers", () => {
  it("formats deltas accurately", () => {
    expect(formatDelta(0.1234, false)).toBe("+0.123");
    expect(formatDelta(-0.15, true)).toBe("-15.0%");
    expect(formatDelta(null, false)).toBe("-");
  });

  it("builds markdown and csv exports for report writing", () => {
    const report = makeSampleReport();
    const md = buildSummaryMarkdown(report.scenarios[0], true);
    expect(md).toContain("Biasa (Baseline + Standar)");
    expect(md).toContain("Preprocessing (Baseline + Low-Quality)");
    expect(md).toContain("Augmentasi (Model Aug + Standar)");
    expect(md).toContain("75.0%");

    const summaryCsv = buildSummaryCsv(report.scenarios, true);
    expect(summaryCsv.split("\n")).toHaveLength(4); // header + 3 variants
    expect(summaryCsv).toContain("test_low_quality,augmentasi");

    const perClassCsv = buildPerClassCsv(report.scenarios[0], report.classes);
    expect(perClassCsv).toContain("katsudon");
    expect(perClassCsv).toContain("0.62");
  });

  it("filters by status and sorts classes by augmentation gain", () => {
    const report = makeSampleReport();
    const merahOnly = filterAndSortClasses(
      report.classes,
      report.scenarios[0].variants,
      "MERAH",
      "delta_aug_desc",
    );
    expect(merahOnly).toHaveLength(1);
    expect(merahOnly[0].key).toBe("katsudon");
    expect(merahOnly[0].deltaAug).toBeCloseTo(0.27, 4);
  });
});

describe("loadEvaluationReports", () => {
  it("returns null gracefully when reports do not exist", () => {
    const emptyDir = fs.mkdtempSync(path.join(os.tmpdir(), "hl-empty-"));
    const bundle = loadEvaluationReports(emptyDir);
    expect(bundle.comparison).toBeNull();
    expect(bundle.legacyMetrics).toBeNull();
    expect(bundle.charts).toEqual([]);
  });

  it("loads comparison.json and chart filenames when present", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "hl-rep-"));
    const report = makeSampleReport();
    fs.writeFileSync(path.join(tmpDir, "comparison.json"), JSON.stringify(report), "utf-8");
    fs.mkdirSync(path.join(tmpDir, "charts"), { recursive: true });
    fs.writeFileSync(path.join(tmpDir, "charts", "detection_comparison.png"), "png");

    const bundle = loadEvaluationReports(tmpDir);
    expect(bundle.comparison?.scenarios).toHaveLength(1);
    expect(bundle.charts).toEqual(["detection_comparison.png"]);
  });
});

describe("GET /api/evaluasi/asset", () => {
  it("rejects invalid folder or path traversal", async () => {
    const resTraversal = await getEvaluationAsset(
      new Request("http://localhost/api/evaluasi/asset?folder=charts&file=../secret.png"),
    );
    expect(resTraversal.status).toBe(400);

    const resBadFolder = await getEvaluationAsset(
      new Request("http://localhost/api/evaluasi/asset?folder=scripts&file=eval.png"),
    );
    expect(resBadFolder.status).toBe(400);
  });
});
