"use client";

import { useMemo, useState } from "react";
import {
  buildPerClassCsv,
  buildSummaryCsv,
  buildSummaryMarkdown,
  filterAndSortClasses,
  formatDelta,
  formatNumber,
  formatPercent,
  pickStatusBlock,
} from "@/lib/evaluation/helpers";
import type {
  ClassSortKey,
  ComparisonScenario,
  ComparisonVariant,
  ConfusionMatrix,
  EvaluationBundle,
  LegacyMetricsReport,
  PredictedStatusKey,
} from "@/lib/evaluation/types";
import type { HalalStatus } from "@/lib/halal/types";

const VARIANT_BAR_COLOR: Record<string, string> = {
  biasa: "bg-ai-500",
  preprocessing: "bg-kuning",
  augmentasi: "bg-hijau",
  augmentasi_preprocessing: "bg-ai-900",
};

const GT_STATUSES: HalalStatus[] = ["MERAH", "KUNING", "HIJAU"];
const PRED_COLUMNS: { key: PredictedStatusKey; label: string }[] = [
  { key: "MERAH", label: "MERAH" },
  { key: "KUNING", label: "KUNING" },
  { key: "HIJAU", label: "HIJAU" },
  { key: "TIDAK_TERDETEKSI", label: "Tidak Terdeteksi" },
];

function triggerCsvDownload(filename: string, content: string): void {
  const blob = new Blob([content], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

function DeltaBadge({
  value,
  asPercent = false,
  lowerIsBetter = false,
}: {
  value: number | null | undefined;
  asPercent?: boolean;
  lowerIsBetter?: boolean;
}) {
  if (value === null || value === undefined || Math.abs(value) < 1e-6) {
    return <span className="text-xs text-ai-500">—</span>;
  }
  const improved = lowerIsBetter ? value < 0 : value > 0;
  const cls = improved
    ? "bg-hijau-soft text-hijau-ink"
    : "bg-merah-soft text-merah-ink";
  return (
    <span className={`inline-block rounded-md px-1.5 py-0.5 text-xs font-bold ${cls}`}>
      {formatDelta(value, asPercent)}
    </span>
  );
}

function StatusChip({ status }: { status: HalalStatus }) {
  const cls =
    status === "MERAH"
      ? "bg-merah-soft text-merah-ink"
      : status === "KUNING"
        ? "bg-kuning-soft text-kuning-ink"
        : "bg-hijau-soft text-hijau-ink";
  return <span className={`rounded-md px-2 py-0.5 text-xs font-bold ${cls}`}>{status}</span>;
}

function VisualBarSection({
  scenario,
  useEscalation,
}: {
  scenario: ComparisonScenario;
  useEscalation: boolean;
}) {
  const metrics: {
    label: string;
    valueOf: (v: ComparisonVariant) => number;
    fmt: (n: number) => string;
  }[] = [
    { label: "mAP@0.5", valueOf: (v) => v.detection.map50, fmt: (n) => formatNumber(n) },
    {
      label: "Recall MERAH",
      valueOf: (v) => pickStatusBlock(v, useEscalation).recall_merah,
      fmt: (n) => formatPercent(n),
    },
    {
      label: "Akurasi Status",
      valueOf: (v) => pickStatusBlock(v, useEscalation).status_accuracy,
      fmt: (n) => formatPercent(n),
    },
    {
      label: "MERAH Lolos (↓ lebih baik)",
      valueOf: (v) => pickStatusBlock(v, useEscalation).merah_lolos,
      fmt: (n) => formatPercent(n),
    },
  ];

  return (
    <div className="grid gap-4 sm:grid-cols-2">
      {metrics.map((metric) => (
        <div key={metric.label} className="rounded-2xl bg-kami p-4">
          <h3 className="text-sm font-bold text-ai-950">{metric.label}</h3>
          <div className="mt-3 grid gap-2.5">
            {scenario.variants.map((v) => {
              const val = Math.max(0, Math.min(1, metric.valueOf(v)));
              const barCls = VARIANT_BAR_COLOR[v.id] ?? "bg-ai-700";
              return (
                <div key={v.id}>
                  <div className="flex items-center justify-between text-xs font-semibold text-ai-700">
                    <span>{v.short}</span>
                    <span className="tabular-nums text-ai-950">{metric.fmt(val)}</span>
                  </div>
                  <div className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-ai-100">
                    <div
                      className={`h-full rounded-full ${barCls}`}
                      style={{ width: `${Math.round(val * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      ))}
    </div>
  );
}

function ConfusionMatrixCard({
  title,
  matrix,
}: {
  title: string;
  matrix: ConfusionMatrix;
}) {
  return (
    <div className="rounded-2xl bg-kami p-4">
      <h4 className="text-sm font-bold text-ai-950">{title}</h4>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-ai-100 text-ai-500">
              <th className="py-1.5 pr-2 font-semibold">GT \ Pred</th>
              {PRED_COLUMNS.map((col) => (
                <th key={col.key} className="px-1.5 py-1.5 text-right font-semibold">
                  {col.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {GT_STATUSES.map((gtStatus) => (
              <tr key={gtStatus} className="border-b border-ai-100/60 last:border-b-0">
                <td className="py-1.5 pr-2 font-bold text-ai-900">{gtStatus}</td>
                {PRED_COLUMNS.map((col) => {
                  const val = matrix[gtStatus]?.[col.key] ?? 0;
                  const isLeak =
                    gtStatus === "MERAH" &&
                    (col.key === "HIJAU" || col.key === "TIDAK_TERDETEKSI") &&
                    val > 0;
                  const isDiag = gtStatus === col.key;
                  return (
                    <td
                      key={col.key}
                      className={`px-1.5 py-1.5 text-right tabular-nums ${
                        isLeak
                          ? "font-extrabold text-merah"
                          : isDiag
                            ? "font-bold text-hijau-ink"
                            : "text-ai-700"
                      }`}
                    >
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function LegacyGdinoSection({ legacyMetrics }: { legacyMetrics: LegacyMetricsReport }) {
  return (
    <section className="rounded-3xl bg-kami-raised p-6">
      <h2 className="text-lg font-extrabold text-ai-950">
        Pembanding Fase 4: YOLOv11 vs Grounding DINO (`metrics.json`)
      </h2>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-ai-100 text-xs uppercase text-ai-500">
              <th className="py-2 pr-4">Model</th>
              <th className="px-3 py-2 text-right">mAP@0.5</th>
              <th className="px-3 py-2 text-right">mAP@0.5:0.95</th>
              <th className="px-3 py-2 text-right">Recall MERAH</th>
              <th className="px-3 py-2 text-right">MERAH Lolos</th>
              <th className="px-3 py-2 text-right">Akurasi Status</th>
              <th className="pl-3 py-2 text-right">ms/gambar</th>
            </tr>
          </thead>
          <tbody>
            {legacyMetrics.models.map((row) => (
              <tr key={row.model} className="border-b border-ai-100/70 last:border-b-0">
                <td className="py-2.5 pr-4 font-bold text-ai-950">{row.model}</td>
                <td className="px-3 py-2.5 text-right tabular-nums">{formatNumber(row.map50)}</td>
                <td className="px-3 py-2.5 text-right tabular-nums">{formatNumber(row.map50_95)}</td>
                <td className="px-3 py-2.5 text-right tabular-nums">{formatPercent(row.recall_merah)}</td>
                <td className="px-3 py-2.5 text-right tabular-nums">{formatPercent(row.merah_lolos)}</td>
                <td className="px-3 py-2.5 text-right tabular-nums">{formatPercent(row.status_accuracy)}</td>
                <td className="pl-3 py-2.5 text-right tabular-nums">{formatNumber(row.ms_per_image, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function EvaluationDashboard({ bundle }: { bundle: EvaluationBundle }) {
  const { comparison, legacyMetrics, charts } = bundle;
  const scenarios = useMemo(() => comparison?.scenarios ?? [], [comparison]);

  const [selectedScenarioId, setSelectedScenarioId] = useState<string>(scenarios[0]?.id ?? "");
  const [useEscalation, setUseEscalation] = useState<boolean>(true);
  const [statusFilter, setStatusFilter] = useState<HalalStatus | "SEMUA">("SEMUA");
  const [sortBy, setSortBy] = useState<ClassSortKey>("delta_aug_desc");
  const [copiedMsg, setCopiedMsg] = useState<string | null>(null);

  const activeScenario = useMemo(
    () => scenarios.find((s) => s.id === selectedScenarioId) ?? scenarios[0] ?? null,
    [scenarios, selectedScenarioId],
  );

  const perClassRows = useMemo(() => {
    if (!comparison || !activeScenario) return [];
    return filterAndSortClasses(
      comparison.classes,
      activeScenario.variants,
      statusFilter,
      sortBy,
    );
  }, [comparison, activeScenario, statusFilter, sortBy]);

  async function handleCopyMarkdown() {
    if (!activeScenario) return;
    const text = buildSummaryMarkdown(activeScenario, useEscalation);
    await navigator.clipboard.writeText(text);
    setCopiedMsg("Tabel Markdown tersalin!");
    window.setTimeout(() => setCopiedMsg(null), 2500);
  }

  if (!comparison || !activeScenario) {
    return (
      <div className="grid gap-6">
        <section className="rounded-3xl bg-kami-raised p-6 sm:p-8">
          <h1 className="text-2xl font-extrabold text-ai-950 sm:text-3xl">
            Evaluasi Perbandingan Model
          </h1>
          <p className="mt-2 max-w-2xl text-sm leading-relaxed text-ai-700">
            Belum ada berkas <code className="rounded bg-ai-100 px-1.5 py-0.5">ml/reports/comparison.json</code>.
            Jalankan training model augmentasi dan skrip evaluasi perbandingan di Google Colab,
            lalu salin berkas hasilnya ke folder <code className="rounded bg-ai-100 px-1.5 py-0.5">ml/reports/</code> untuk
            melihat tabel, grafik, dan unduhan laporan di halaman ini.
          </p>
          <ol className="mt-5 grid gap-2 text-sm text-ai-900 sm:grid-cols-3">
            <li className="rounded-2xl bg-kami p-4">
              <p className="font-bold">1. Latih Model Augmentasi</p>
              <p className="mt-1 text-xs text-ai-700">
                Jalankan <code className="font-semibold">ml/notebooks/colab_train_aug.ipynb</code> di GPU Colab.
              </p>
            </li>
            <li className="rounded-2xl bg-kami p-4">
              <p className="font-bold">2. Jalankan Eval 3 Arah</p>
              <p className="mt-1 text-xs text-ai-700">
                Jalankan <code className="font-semibold">ml/notebooks/colab_eval_compare.ipynb</code> (Augmentasi vs Preprocessing vs Biasa).
              </p>
            </li>
            <li className="rounded-2xl bg-kami p-4">
              <p className="font-bold">3. Salin Hasil ke Repo</p>
              <p className="mt-1 text-xs text-ai-700">
                Simpan <code className="font-semibold">comparison.json</code> dan folder <code className="font-semibold">charts/</code> ke <code className="font-semibold">ml/reports/</code>, lalu muat ulang halaman ini.
              </p>
            </li>
          </ol>
        </section>
        {legacyMetrics && legacyMetrics.models.length > 0 && (
          <LegacyGdinoSection legacyMetrics={legacyMetrics} />
        )}
      </div>
    );
  }

  return (
    <div className="grid gap-6">
      <section className="rounded-3xl bg-kami-raised p-6 sm:p-8">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="text-2xl font-extrabold text-ai-950 sm:text-3xl">
              Perbandingan: Augmentasi vs Preprocessing vs Biasa
            </h1>
            <p className="mt-1 text-sm text-ai-700">
              Baseline: <code>{comparison.baseline_model}</code> · Augmentasi:{" "}
              <code>{comparison.aug_model ?? "Belum tersedia"}</code> · conf ≥{" "}
              {comparison.thresholds.conf_threshold}, T_RED={comparison.thresholds.T_RED}, T_UNSURE=
              {comparison.thresholds.T_UNSURE}
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => void handleCopyMarkdown()}
              className="rounded-xl bg-ai-900 px-3.5 py-2 text-xs font-bold text-white hover:bg-ai-700"
            >
              {copiedMsg ?? "Salin Tabel Markdown"}
            </button>
            <button
              type="button"
              onClick={() =>
                triggerCsvDownload(
                  "halallens_ringkasan_evaluasi.csv",
                  buildSummaryCsv(comparison.scenarios, useEscalation),
                )
              }
              className="rounded-xl bg-kami px-3.5 py-2 text-xs font-bold text-ai-900 shadow-[inset_0_0_0_1.5px_var(--color-ai-300)] hover:bg-ai-100"
            >
              Unduh Ringkasan (.csv)
            </button>
            <button
              type="button"
              onClick={() =>
                triggerCsvDownload(
                  `halallens_per_kelas_${activeScenario.id}.csv`,
                  buildPerClassCsv(activeScenario, comparison.classes),
                )
              }
              className="rounded-xl bg-kami px-3.5 py-2 text-xs font-bold text-ai-900 shadow-[inset_0_0_0_1.5px_var(--color-ai-300)] hover:bg-ai-100"
            >
              Unduh Per Kelas (.csv)
            </button>
          </div>
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-ai-100 pt-4">
          <div className="flex flex-wrap gap-2" role="tablist" aria-label="Pilih skenario uji">
            {scenarios.map((sc) => {
              const active = sc.id === activeScenario.id;
              return (
                <button
                  key={sc.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setSelectedScenarioId(sc.id)}
                  className={`rounded-xl px-4 py-2 text-xs font-bold transition-colors ${
                    active
                      ? "bg-ai-900 text-white"
                      : "bg-kami text-ai-700 hover:bg-ai-100"
                  }`}
                >
                  {sc.label} ({sc.images} gbr)
                </button>
              );
            })}
          </div>

          <label className="flex cursor-pointer items-center gap-2 rounded-xl bg-kami px-3.5 py-2 text-xs font-bold text-ai-900">
            <input
              type="checkbox"
              checked={useEscalation}
              onChange={(e) => setUseEscalation(e.target.checked)}
              className="h-4 w-4 accent-ai-900"
            />
            Terapkan aturan eskalasi MERAH
          </label>
        </div>
      </section>

      {/* Kartu ringkasan per metode */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {activeScenario.variants.map((v) => {
          const st = pickStatusBlock(v, useEscalation);
          const dl = v.delta_vs_biasa;
          const recallDelta = useEscalation ? dl.recall_merah_esc : dl.recall_merah_no_esc;
          const lolosDelta = useEscalation ? dl.merah_lolos_esc : dl.merah_lolos_no_esc;
          return (
            <article key={v.id} className="rounded-2xl bg-kami-raised p-5">
              <div className="flex items-center gap-2">
                <span className={`h-3 w-3 rounded-full ${VARIANT_BAR_COLOR[v.id] ?? "bg-ai-700"}`} />
                <h2 className="text-sm font-extrabold text-ai-950">{v.label}</h2>
              </div>
              <dl className="mt-4 grid grid-cols-2 gap-3 text-xs">
                <div>
                  <dt className="text-ai-500">mAP@0.5</dt>
                  <dd className="mt-0.5 flex items-baseline gap-1.5 text-lg font-extrabold tabular-nums">
                    {formatNumber(v.detection.map50)}
                    {v.id !== "biasa" && <DeltaBadge value={dl.map50} />}
                  </dd>
                </div>
                <div>
                  <dt className="text-ai-500">mAP@0.5:0.95</dt>
                  <dd className="mt-0.5 flex items-baseline gap-1.5 text-lg font-extrabold tabular-nums">
                    {formatNumber(v.detection.map50_95)}
                    {v.id !== "biasa" && <DeltaBadge value={dl.map50_95} />}
                  </dd>
                </div>
                <div>
                  <dt className="text-ai-500">Recall MERAH</dt>
                  <dd className="mt-0.5 flex items-baseline gap-1.5 text-base font-bold tabular-nums">
                    {formatPercent(st.recall_merah)}
                    {v.id !== "biasa" && <DeltaBadge value={recallDelta} asPercent />}
                  </dd>
                </div>
                <div>
                  <dt className="text-ai-500">MERAH Lolos</dt>
                  <dd className="mt-0.5 flex items-baseline gap-1.5 text-base font-bold tabular-nums">
                    {formatPercent(st.merah_lolos)}
                    {v.id !== "biasa" && <DeltaBadge value={lolosDelta} asPercent lowerIsBetter />}
                  </dd>
                </div>
                <div>
                  <dt className="text-ai-500">Akurasi Status</dt>
                  <dd className="mt-0.5 font-bold tabular-nums">{formatPercent(st.status_accuracy)}</dd>
                </div>
                <div>
                  <dt className="text-ai-500">Latensi Total</dt>
                  <dd className="mt-0.5 font-bold tabular-nums">
                    {formatNumber(v.detection.ms_per_image, 2)} ms
                  </dd>
                </div>
              </dl>
            </article>
          );
        })}
      </section>

      {/* Tabel Lapis 1 & Lapis 2 lengkap + bar visual */}
      <section className="grid gap-6 rounded-3xl bg-kami-raised p-6">
        <div>
          <h2 className="text-lg font-extrabold text-ai-950">
            Lapis 1 &amp; 2 — Tabel Perbandingan Lengkap ({activeScenario.label})
          </h2>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs sm:text-sm">
              <thead>
                <tr className="border-b border-ai-100 text-xs uppercase text-ai-500">
                  <th className="py-2 pr-3">Metode</th>
                  <th className="px-2 py-2 text-right">mAP@0.5</th>
                  <th className="px-2 py-2 text-right">mAP@0.5:0.95</th>
                  <th className="px-2 py-2 text-right">Precision</th>
                  <th className="px-2 py-2 text-right">Recall</th>
                  <th className="px-2 py-2 text-right">F1</th>
                  <th className="px-2 py-2 text-right">Recall MERAH</th>
                  <th className="px-2 py-2 text-right">MERAH Lolos</th>
                  <th className="px-2 py-2 text-right">Akurasi Status</th>
                  <th className="px-2 py-2 text-right">Prep (ms)</th>
                  <th className="pl-2 py-2 text-right">Total (ms)</th>
                </tr>
              </thead>
              <tbody>
                {activeScenario.variants.map((v) => {
                  const d = v.detection;
                  const st = pickStatusBlock(v, useEscalation);
                  return (
                    <tr key={v.id} className="border-b border-ai-100/70 last:border-b-0">
                      <td className="py-2.5 pr-3 font-bold text-ai-950">{v.label}</td>
                      <td className="px-2 py-2.5 text-right tabular-nums">{formatNumber(d.map50)}</td>
                      <td className="px-2 py-2.5 text-right tabular-nums">{formatNumber(d.map50_95)}</td>
                      <td className="px-2 py-2.5 text-right tabular-nums">{formatPercent(d.precision)}</td>
                      <td className="px-2 py-2.5 text-right tabular-nums">{formatPercent(d.recall)}</td>
                      <td className="px-2 py-2.5 text-right tabular-nums">{formatPercent(d.f1)}</td>
                      <td className="px-2 py-2.5 text-right font-bold tabular-nums">{formatPercent(st.recall_merah)}</td>
                      <td className="px-2 py-2.5 text-right font-bold tabular-nums">{formatPercent(st.merah_lolos)}</td>
                      <td className="px-2 py-2.5 text-right tabular-nums">{formatPercent(st.status_accuracy)}</td>
                      <td className="px-2 py-2.5 text-right tabular-nums">{formatNumber(d.preprocess_ms, 2)}</td>
                      <td className="pl-2 py-2.5 text-right tabular-nums">{formatNumber(d.ms_per_image, 2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        <VisualBarSection scenario={activeScenario} useEscalation={useEscalation} />

        <div>
          <h3 className="text-base font-extrabold text-ai-950">
            Matriks Konfusi Status Halal ({useEscalation ? "Dengan Eskalasi" : "Tanpa Eskalasi"})
          </h3>
          <div className="mt-3 grid gap-4 md:grid-cols-2">
            {activeScenario.variants.map((v) => (
              <ConfusionMatrixCard
                key={v.id}
                title={v.label}
                matrix={pickStatusBlock(v, useEscalation).confusion_matrix}
              />
            ))}
          </div>
        </div>
      </section>

      {/* Tabel per kelas */}
      <section className="rounded-3xl bg-kami-raised p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-lg font-extrabold text-ai-950">
            Perbandingan AP@0.5 Per Kelas ({perClassRows.length} kelas)
          </h2>
          <div className="flex flex-wrap gap-2">
            {(["SEMUA", "MERAH", "KUNING", "HIJAU"] as const).map((status) => (
              <button
                key={status}
                type="button"
                onClick={() => setStatusFilter(status)}
                className={`rounded-lg px-3 py-1.5 text-xs font-bold ${
                  statusFilter === status
                    ? "bg-ai-900 text-white"
                    : "bg-kami text-ai-700 hover:bg-ai-100"
                }`}
              >
                {status}
              </button>
            ))}
            <select
              aria-label="Urutkan kelas"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as ClassSortKey)}
              className="rounded-lg bg-kami px-3 py-1.5 text-xs font-bold text-ai-900"
            >
              <option value="delta_aug_desc">Selisih Augmentasi Terbesar</option>
              <option value="delta_prep_desc">Selisih Preprocessing Terbesar</option>
              <option value="biasa_ap50_asc">AP50 Biasa Terendah</option>
              <option value="aug_ap50_desc">AP50 Augmentasi Tertinggi</option>
            </select>
          </div>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-ai-100 text-xs uppercase text-ai-500">
                <th className="py-2 pr-3">Hidangan</th>
                <th className="px-2 py-2">Status</th>
                <th className="px-2 py-2 text-right">Biasa</th>
                <th className="px-2 py-2 text-right">Preprocessing</th>
                <th className="px-2 py-2 text-right">Δ Prep</th>
                <th className="px-2 py-2 text-right">Augmentasi</th>
                <th className="pl-2 py-2 text-right">Δ Aug</th>
              </tr>
            </thead>
            <tbody>
              {perClassRows.map((row) => (
                <tr key={row.key} className="border-b border-ai-100/60 last:border-b-0">
                  <td className="py-2 pr-3 font-semibold text-ai-950">
                    {row.display_name}{" "}
                    <span className="text-xs font-normal text-ai-500">({row.key})</span>
                  </td>
                  <td className="px-2 py-2">
                    <StatusChip status={row.status} />
                  </td>
                  <td className="px-2 py-2 text-right tabular-nums">{formatNumber(row.biasaAp50)}</td>
                  <td className="px-2 py-2 text-right tabular-nums">{formatNumber(row.prepAp50)}</td>
                  <td className="px-2 py-2 text-right tabular-nums">
                    <DeltaBadge value={row.deltaPrep} />
                  </td>
                  <td className="px-2 py-2 text-right tabular-nums">{formatNumber(row.augAp50)}</td>
                  <td className="pl-2 py-2 text-right tabular-nums">
                    <DeltaBadge value={row.deltaAug} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Grafik & contoh kualitatif */}
      {(charts.length > 0 || activeScenario.qualitative_highlights.length > 0) && (
        <section className="grid gap-6 rounded-3xl bg-kami-raised p-6">
          {charts.length > 0 && (
            <div>
              <h2 className="text-lg font-extrabold text-ai-950">Grafik untuk Laporan</h2>
              <div className="mt-4 grid gap-4 md:grid-cols-2">
                {charts.map((file) => (
                  <figure key={file} className="overflow-hidden rounded-2xl bg-kami p-3">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={`/api/evaluasi/asset?folder=charts&file=${encodeURIComponent(file)}`}
                      alt={file}
                      className="h-auto w-full rounded-xl"
                    />
                    <figcaption className="mt-2 text-xs font-semibold text-ai-700">
                      {file}
                    </figcaption>
                  </figure>
                ))}
              </div>
            </div>
          )}

          {activeScenario.qualitative_highlights.length > 0 && (
            <div>
              <h2 className="text-lg font-extrabold text-ai-950">
                Contoh Kualitatif ({activeScenario.label})
              </h2>
              <div className="mt-4 grid gap-4">
                {activeScenario.qualitative_highlights.map((item) => (
                  <article key={item.image} className="rounded-2xl bg-kami p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className="text-sm font-bold text-ai-950">
                        {item.image} — GT: {item.gt.join(", ")}
                      </p>
                      <span
                        className={`rounded-md px-2 py-0.5 text-xs font-bold ${
                          item.category === "improvement"
                            ? "bg-hijau-soft text-hijau-ink"
                            : "bg-kuning-soft text-kuning-ink"
                        }`}
                      >
                        {item.category === "improvement" ? "Perbaikan" : "Trade-off"}
                      </span>
                    </div>
                    {item.panel_image && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        src={`/api/evaluasi/asset?folder=qualitative&file=${encodeURIComponent(item.panel_image)}`}
                        alt={`Perbandingan kualitatif ${item.image}`}
                        className="mt-3 h-auto w-full rounded-xl"
                      />
                    )}
                    <ul className="mt-3 grid gap-1 text-xs text-ai-700 sm:grid-cols-3">
                      {Object.entries(item.variants).map(([vid, desc]) => (
                        <li key={vid} className="rounded-lg bg-kami-raised p-2">
                          <span className="font-bold text-ai-950">{vid}:</span>{" "}
                          {desc.join("; ")}
                        </li>
                      ))}
                    </ul>
                  </article>
                ))}
              </div>
            </div>
          )}
        </section>
      )}

      {legacyMetrics && legacyMetrics.models.length > 0 && (
        <LegacyGdinoSection legacyMetrics={legacyMetrics} />
      )}
    </div>
  );
}
