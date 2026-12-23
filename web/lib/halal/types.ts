export type HalalStatus = "MERAH" | "KUNING" | "HIJAU";

export type PreprocessMode = "standard" | "low_quality";

export interface ClassEntry {
  id: number;
  key: string;
  display_name: string;
  uec_ids: number[];
}

export interface HalalKbEntry {
  status: HalalStatus;
  reason: string;
  name_ja: string;
  ask_staff: string;
}

export type HalalKb = Record<string, HalalKbEntry>;

export interface Thresholds {
  T_RED: number;
  T_UNSURE: number;
  conf_threshold: number;
  iou_threshold: number;
}

export interface LetterboxInfo {
  origWidth: number;
  origHeight: number;
  targetSize: number;
  scale: number;
  padLeft: number;
  padTop: number;
}

export interface RawDetection {
  classId: number;
  confidence: number;
  box: [number, number, number, number];
  scores: number[];
}

export interface DishResult {
  box: [number, number, number, number];
  class_key: string;
  display_name: string;
  name_ja: string;
  ask_staff: string;
  confidence: number;
  status: HalalStatus;
  reason: string;
  uncertain: boolean;
  escalated: boolean;
}

export interface DetectResponse {
  image: {
    width: number;
    height: number;
  };
  dishes: DishResult[];
  worst_status: HalalStatus;
  model_version: string;
  latency_ms: number;
  preprocess_mode: PreprocessMode;
  is_blurry: boolean;
}
