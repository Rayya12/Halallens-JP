import type {
  ClassEntry,
  DishResult,
  HalalKb,
  HalalStatus,
  RawDetection,
  Thresholds,
} from "./types";

const STATUS_PRIORITY: Record<HalalStatus, number> = {
  HIJAU: 0,
  KUNING: 1,
  MERAH: 2,
};

/**
 * Menentukan status halal akhir satu hidangan berdasarkan KB dan dua aturan keselamatan:
 * 1) Eskalasi MERAH: jika kelas teratas bukan MERAH tetapi ada kelas MERAH dengan skor >= T_RED,
 *    status dinaikkan minimal menjadi KUNING.
 * 2) Tidak yakin: jika confidence < T_UNSURE, kotak ditandai uncertain dan tidak pernah HIJAU.
 */
export function evaluateDishStatus(
  detection: RawDetection,
  classes: ClassEntry[],
  kb: HalalKb,
  thresholds: Thresholds,
): DishResult {
  const cls = classes[detection.classId];
  if (!cls) {
    throw new Error(`Class ID ${detection.classId} tidak ditemukan di classes.json`);
  }
  const kbEntry = kb[cls.key];
  if (!kbEntry) {
    throw new Error(`Class key '${cls.key}' tidak ditemukan di halal_kb.json`);
  }

  let status: HalalStatus = kbEntry.status;
  let reason = kbEntry.reason;
  let escalated = false;
  const uncertain = detection.confidence < thresholds.T_UNSURE;

  if (status !== "MERAH") {
    let bestRedClass: ClassEntry | null = null;
    let bestRedScore = -1;

    for (const candidate of classes) {
      const candidateKb = kb[candidate.key];
      if (!candidateKb || candidateKb.status !== "MERAH") {
        continue;
      }
      const score = detection.scores[candidate.id] ?? 0;
      if (score >= thresholds.T_RED && score > bestRedScore) {
        bestRedScore = score;
        bestRedClass = candidate;
      }
    }

    if (bestRedClass !== null) {
      status = "KUNING";
      escalated = true;
      reason = `Perlu dicek: mirip ${bestRedClass.display_name} (${kb[bestRedClass.key].reason.replace(/\.$/, "")}).`;
    }
  }

  // Aturan keselamatan: confidence rendah tidak pernah ditampilkan HIJAU, dan MERAH tidak pernah turun.
  if (uncertain && status === "HIJAU") {
    status = "KUNING";
  }

  return {
    box: [
      Math.round(detection.box[0] * 1000) / 1000,
      Math.round(detection.box[1] * 1000) / 1000,
      Math.round(detection.box[2] * 1000) / 1000,
      Math.round(detection.box[3] * 1000) / 1000,
    ],
    class_key: cls.key,
    display_name: cls.display_name,
    name_ja: kbEntry.name_ja,
    ask_staff: kbEntry.ask_staff,
    confidence: Math.round(detection.confidence * 1000000) / 1000000,
    status,
    reason,
    uncertain,
    escalated,
  };
}

export function computeWorstStatus(statuses: HalalStatus[]): HalalStatus {
  let worst: HalalStatus = "HIJAU";
  for (const status of statuses) {
    if (STATUS_PRIORITY[status] > STATUS_PRIORITY[worst]) {
      worst = status;
    }
  }
  return worst;
}
