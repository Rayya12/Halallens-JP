import type { HalalStatus } from "@/lib/halal/types";
import type {
  ClassSortKey,
  ComparisonScenario,
  ComparisonVariant,
  PerClassComparisonRow,
  ReportClassEntry,
  StatusMetrics,
} from "./types";

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "-";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatNumber(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "-";
  }
  return value.toFixed(digits);
}

export function formatDelta(value: number | null | undefined, asPercent = false): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "-";
  }
  if (asPercent) {
    const pct = value * 100;
    const sign = pct > 0 ? "+" : "";
    return `${sign}${pct.toFixed(1)}%`;
  }
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(3)}`;
}

export function pickStatusBlock(
  variant: ComparisonVariant,
  useEscalation: boolean,
): StatusMetrics {
  return useEscalation ? variant.status_with_escalation : variant.status_without_escalation;
}

export function buildSummaryMarkdown(
  scenario: ComparisonScenario,
  useEscalation: boolean,
): string {
  const escLabel = useEscalation ? "Dengan Eskalasi MERAH" : "Tanpa Eskalasi";
  const lines: string[] = [
    `### ${scenario.label} (${scenario.images} gambar, ${scenario.gt_boxes} kotak GT)`,
    "",
    "| Metode | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | Recall MERAH | MERAH Lolos | Akurasi Status | Latensi (ms) |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
  ];

  for (const v of scenario.variants) {
    const d = v.detection;
    const st = pickStatusBlock(v, useEscalation);
    lines.push(
      `| ${v.label} | ${formatNumber(d.map50)} | ${formatNumber(d.map50_95)} | ${formatPercent(d.precision)} | ${formatPercent(d.recall)} | ${formatPercent(d.f1)} | ${formatPercent(st.recall_merah)} | ${formatPercent(st.merah_lolos)} | ${formatPercent(st.status_accuracy)} | ${formatNumber(d.ms_per_image, 2)} |`,
    );
  }
  lines.push("", `_Mode status: ${escLabel}._`);
  return lines.join("\n");
}

function escapeCsvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return "";
  const text = String(value);
  if (/[",\n]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

export function buildSummaryCsv(
  scenarios: ComparisonScenario[],
  useEscalation: boolean,
): string {
  const headers = [
    "scenario_id",
    "variant_id",
    "variant_label",
    "map50",
    "map50_95",
    "precision",
    "recall",
    "f1",
    "preprocess_ms",
    "inference_ms",
    "ms_per_image",
    "recall_merah",
    "merah_lolos",
    "status_accuracy",
  ];
  const rows = [headers.join(",")];

  for (const scenario of scenarios) {
    for (const v of scenario.variants) {
      const d = v.detection;
      const st = pickStatusBlock(v, useEscalation);
      rows.push(
        [
          scenario.id,
          v.id,
          v.label,
          d.map50,
          d.map50_95,
          d.precision,
          d.recall,
          d.f1,
          d.preprocess_ms,
          d.inference_ms,
          d.ms_per_image,
          st.recall_merah,
          st.merah_lolos,
          st.status_accuracy,
        ]
          .map(escapeCsvCell)
          .join(","),
      );
    }
  }
  return rows.join("\n");
}

export function buildPerClassCsv(
  scenario: ComparisonScenario,
  classes: ReportClassEntry[],
): string {
  const rows: string[] = [
    "class_id,class_key,display_name,status,biasa_ap50,preprocessing_ap50,augmentasi_ap50,delta_prep,delta_aug",
  ];
  const parsed = filterAndSortClasses(classes, scenario.variants, "SEMUA", "biasa_ap50_asc");
  for (const item of parsed) {
    rows.push(
      [
        item.id,
        item.key,
        item.display_name,
        item.status,
        item.biasaAp50,
        item.prepAp50,
        item.augAp50,
        item.deltaPrep,
        item.deltaAug,
      ]
        .map(escapeCsvCell)
        .join(","),
    );
  }
  return rows.join("\n");
}

export function filterAndSortClasses(
  classes: ReportClassEntry[],
  variants: ComparisonVariant[],
  statusFilter: HalalStatus | "SEMUA",
  sortBy: ClassSortKey,
): PerClassComparisonRow[] {
  const byId = new Map(variants.map((v) => [v.id, v]));
  const biasa = byId.get("biasa")?.per_class ?? {};
  const prep = byId.get("preprocessing")?.per_class ?? {};
  const aug = byId.get("augmentasi")?.per_class ?? {};
  const comb = byId.get("augmentasi_preprocessing")?.per_class ?? {};

  const rows: PerClassComparisonRow[] = classes
    .filter((entry) => statusFilter === "SEMUA" || entry.status === statusFilter)
    .map((entry) => {
      const bVal = biasa[entry.key]?.ap50 ?? null;
      const pVal = prep[entry.key]?.ap50 ?? null;
      const aVal = aug[entry.key]?.ap50 ?? null;
      const cVal = comb[entry.key]?.ap50 ?? null;
      return {
        id: entry.id,
        key: entry.key,
        display_name: entry.display_name,
        status: entry.status,
        biasaAp50: bVal,
        prepAp50: pVal,
        augAp50: aVal,
        combAp50: cVal,
        deltaPrep: bVal !== null && pVal !== null ? pVal - bVal : null,
        deltaAug: bVal !== null && aVal !== null ? aVal - bVal : null,
      };
    });

  rows.sort((a, b) => {
    if (sortBy === "delta_aug_desc") {
      return (b.deltaAug ?? -999) - (a.deltaAug ?? -999);
    }
    if (sortBy === "delta_prep_desc") {
      return (b.deltaPrep ?? -999) - (a.deltaPrep ?? -999);
    }
    if (sortBy === "biasa_ap50_asc") {
      return (a.biasaAp50 ?? 999) - (b.biasaAp50 ?? 999);
    }
    return (b.augAp50 ?? -999) - (a.augAp50 ?? -999);
  });

  return rows;
}
