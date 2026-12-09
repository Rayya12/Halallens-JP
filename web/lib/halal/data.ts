import fs from "node:fs";
import path from "node:path";
import type { ClassEntry, HalalKb, Thresholds } from "./types";

function resolveDataDir(): string {
  const fromWeb = path.resolve(process.cwd(), "..", "data");
  if (fs.existsSync(fromWeb)) {
    return fromWeb;
  }
  const fromRoot = path.resolve(process.cwd(), "data");
  if (fs.existsSync(fromRoot)) {
    return fromRoot;
  }
  throw new Error("Folder data/ tidak ditemukan.");
}

let cachedClasses: ClassEntry[] | null = null;
let cachedKb: HalalKb | null = null;
let cachedThresholds: Thresholds | null = null;

export function loadClasses(): ClassEntry[] {
  if (!cachedClasses) {
    const filePath = path.join(resolveDataDir(), "classes.json");
    cachedClasses = JSON.parse(fs.readFileSync(filePath, "utf-8")) as ClassEntry[];
  }
  return cachedClasses;
}

export function loadHalalKb(): HalalKb {
  if (!cachedKb) {
    const filePath = path.join(resolveDataDir(), "halal_kb.json");
    cachedKb = JSON.parse(fs.readFileSync(filePath, "utf-8")) as HalalKb;
  }
  return cachedKb;
}

export function loadThresholds(): Thresholds {
  if (!cachedThresholds) {
    const filePath = path.join(resolveDataDir(), "thresholds.json");
    cachedThresholds = JSON.parse(fs.readFileSync(filePath, "utf-8")) as Thresholds;
  }
  return cachedThresholds;
}
