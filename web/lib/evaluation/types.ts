import type { HalalStatus, Thresholds } from "@/lib/halal/types";

export type PredictedStatusKey = HalalStatus | "TIDAK_TERDETEKSI";

export type ConfusionMatrix = Record<HalalStatus, Record<PredictedStatusKey, number>>;

export interface DetectionMetrics {
  map50: number;
  map50_95: number;
  precision: number;
  recall: number;
  f1: number;
  preprocess_ms: number;
  inference_ms: number;
  ms_per_image: number;
  blurry_images: number;
}

export interface StatusMetrics {
  total_gt: number;
  total_merah: number;
  recall_merah: number;
  merah_lolos: number;
  status_accuracy: number;
  escalated_count: number;
  uncertain_count: number;
  confusion_matrix: ConfusionMatrix;
}

export interface PerClassDetectionMetrics {
  ap50: number;
  ap50_95: number;
  recall50: number;
}

export interface VariantDelta {
  map50?: number | null;
  map50_95?: number | null;
  precision?: number | null;
  recall?: number | null;
  f1?: number | null;
  ms_per_image?: number | null;
  recall_merah_no_esc?: number | null;
  merah_lolos_no_esc?: number | null;
  status_accuracy_no_esc?: number | null;
  recall_merah_esc?: number | null;
  merah_lolos_esc?: number | null;
  status_accuracy_esc?: number | null;
}

export interface ComparisonVariant {
  id: string;
  label: string;
  short: string;
  model_role: "baseline" | "augmented";
  model_name: string;
  preprocess_mode: "standard" | "low_quality";
  detection: DetectionMetrics;
  status_without_escalation: StatusMetrics;
  status_with_escalation: StatusMetrics;
  delta_vs_biasa: VariantDelta;
  per_class: Record<string, PerClassDetectionMetrics>;
}

export interface QualitativeHighlight {
  image: string;
  category: "improvement" | "tradeoff";
  gt: string[];
  variants: Record<string, string[]>;
  panel_image: string | null;
}

export interface ComparisonScenario {
  id: string;
  label: string;
  images: number;
  gt_boxes: number;
  variants: ComparisonVariant[];
  qualitative_highlights: QualitativeHighlight[];
}

export interface ReportClassEntry {
  id: number;
  key: string;
  display_name: string;
  status: HalalStatus;
}

export interface ComparisonReport {
  generated_at: string;
  baseline_model: string;
  aug_model: string | null;
  thresholds: Thresholds;
  classes: ReportClassEntry[];
  scenarios: ComparisonScenario[];
}

export interface LegacyModelRow {
  model: string;
  map50: number | null;
  map50_95: number | null;
  recall_merah: number | null;
  merah_lolos: number | null;
  status_accuracy: number | null;
  ms_per_image: number | null;
  confusion_matrix?: ConfusionMatrix | null;
}

export interface LegacyMetricsReport {
  models: LegacyModelRow[];
}

export interface EvaluationBundle {
  comparison: ComparisonReport | null;
  legacyMetrics: LegacyMetricsReport | null;
  charts: string[];
}

export type ClassSortKey =
  | "delta_aug_desc"
  | "delta_prep_desc"
  | "biasa_ap50_asc"
  | "aug_ap50_desc";

export interface PerClassComparisonRow {
  id: number;
  key: string;
  display_name: string;
  status: HalalStatus;
  biasaAp50: number | null;
  prepAp50: number | null;
  augAp50: number | null;
  combAp50: number | null;
  deltaPrep: number | null;
  deltaAug: number | null;
}
