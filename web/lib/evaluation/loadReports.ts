import fs from "node:fs";
import path from "node:path";
import type {
  ComparisonReport,
  EvaluationBundle,
  LegacyMetricsReport,
} from "./types";

export function resolveReportsDir(customDir?: string): string {
  if (customDir) {
    return customDir;
  }
  const fromWeb = path.resolve(process.cwd(), "..", "ml", "reports");
  if (fs.existsSync(fromWeb)) {
    return fromWeb;
  }
  return path.resolve(process.cwd(), "ml", "reports");
}

function readOptionalJson<T>(filePath: string): T | null {
  if (!fs.existsSync(filePath)) {
    return null;
  }
  try {
    return JSON.parse(fs.readFileSync(filePath, "utf-8")) as T;
  } catch {
    return null;
  }
}

export function loadEvaluationReports(customDir?: string): EvaluationBundle {
  const reportsDir = resolveReportsDir(customDir);
  const comparison = readOptionalJson<ComparisonReport>(
    path.join(reportsDir, "comparison.json"),
  );
  const legacyMetrics = readOptionalJson<LegacyMetricsReport>(
    path.join(reportsDir, "metrics.json"),
  );

  const chartsDir = path.join(reportsDir, "charts");
  let charts: string[] = [];
  if (fs.existsSync(chartsDir)) {
    charts = fs
      .readdirSync(chartsDir)
      .filter((name) => /^[a-zA-Z0-9_.-]+\.(png|jpg|jpeg|webp)$/i.test(name))
      .sort();
  }

  return {
    comparison,
    legacyMetrics,
    charts,
  };
}
