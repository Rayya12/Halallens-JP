import fs from "node:fs";
import path from "node:path";
import Link from "next/link";

interface ModelMetricsRow {
  model: string;
  map50?: number;
  map50_95?: number;
  recall_merah?: number;
  merah_lolos?: number;
  status_accuracy?: number;
  ms_per_image?: number;
}

interface MetricsReport {
  models?: ModelMetricsRow[];
}

function loadMetrics(): MetricsReport | null {
  const metricsPath = path.resolve(
    process.cwd(),
    "..",
    "ml",
    "reports",
    "metrics.json",
  );
  if (fs.existsSync(/*turbopackIgnore: true*/ metricsPath)) {
    return JSON.parse(
      fs.readFileSync(/*turbopackIgnore: true*/ metricsPath, "utf-8"),
    ) as MetricsReport;
  }
  return null;
}

function formatMetric(value?: number): string {
  return value === undefined ? "–" : value.toFixed(3);
}

export default function EvaluasiPage() {
  const report = loadMetrics();
  const rows = report?.models ?? [];

  return (
    <main className="mx-auto min-h-screen w-full max-w-5xl px-4 py-8 sm:px-6">
      <header className="mb-6 flex flex-wrap items-center justify-between gap-3 border-b border-zinc-200 pb-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-zinc-900">
            Evaluasi Model
          </h1>
          <p className="text-sm text-zinc-600">
            Perbandingan YOLOv11s fine-tuned vs Grounding DINO zero-shot pada
            test set UECFOOD-256
          </p>
        </div>
        <Link
          href="/"
          className="rounded-lg border border-zinc-300 bg-white px-3.5 py-2 text-sm font-medium text-zinc-800 hover:bg-zinc-50 transition-colors"
        >
          Kembali ke Deteksi
        </Link>
      </header>

      {rows.length === 0 ? (
        <div className="rounded-xl border border-zinc-200 bg-white p-6 text-sm text-zinc-700">
          <p className="font-semibold text-zinc-900">
            Laporan `ml/reports/metrics.json` belum tersedia (Fase 4).
          </p>
          <p className="mt-2">
            Ringkasan hasil training YOLOv11s (`y11s_640_v1`) pada test set
            (2.965 gambar, 673 kotak): mAP@0.5 = <strong>0,626</strong>,
            mAP@0.5:0.95 = <strong>0,471</strong>. Jalankan skrip evaluasi Fase
            4 untuk mengisi perbandingan lengkap dengan Grounding DINO dan
            metrik status MERAH.
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-zinc-200 bg-white">
          <table className="w-full border-collapse text-left text-sm">
            <thead className="border-b border-zinc-200 bg-zinc-50 text-xs uppercase text-zinc-600">
              <tr>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3">mAP@0.5</th>
                <th className="px-4 py-3">mAP@0.5:0.95</th>
                <th className="px-4 py-3">Recall MERAH</th>
                <th className="px-4 py-3">MERAH Lolos</th>
                <th className="px-4 py-3">Akurasi Status</th>
                <th className="px-4 py-3">ms/gambar</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-200">
              {rows.map((row) => (
                <tr key={row.model}>
                  <td className="px-4 py-3 font-medium text-zinc-900">
                    {row.model}
                  </td>
                  <td className="px-4 py-3">{formatMetric(row.map50)}</td>
                  <td className="px-4 py-3">{formatMetric(row.map50_95)}</td>
                  <td className="px-4 py-3">{formatMetric(row.recall_merah)}</td>
                  <td className="px-4 py-3">{formatMetric(row.merah_lolos)}</td>
                  <td className="px-4 py-3">
                    {formatMetric(row.status_accuracy)}
                  </td>
                  <td className="px-4 py-3">
                    {row.ms_per_image !== undefined
                      ? `${row.ms_per_image.toFixed(1)} ms`
                      : "–"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </main>
  );
}
