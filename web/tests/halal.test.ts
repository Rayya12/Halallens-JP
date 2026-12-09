import { describe, expect, it } from "vitest";
import { computeWorstStatus, evaluateDishStatus } from "@/lib/halal/status";
import { loadClasses, loadHalalKb, loadThresholds } from "@/lib/halal/data";
import type { RawDetection } from "@/lib/halal/types";

describe("halal status and safety escalation", () => {
  const classes = loadClasses();
  const kb = loadHalalKb();
  const thresholds = loadThresholds();

  const makeScores = (entries: Array<[number, number]>): number[] => {
    const scores = new Array<number>(classes.length).fill(0);
    for (const [id, score] of entries) {
      scores[id] = score;
    }
    return scores;
  };

  it("keeps confident MERAH dish as MERAH without escalation", () => {
    const det: RawDetection = {
      classId: 0, // katsudon (MERAH)
      confidence: 0.87,
      box: [10, 20, 100, 120],
      scores: makeScores([[0, 0.87]]),
    };
    const dish = evaluateDishStatus(det, classes, kb, thresholds);
    expect(dish.class_key).toBe("katsudon");
    expect(dish.status).toBe("MERAH");
    expect(dish.escalated).toBe(false);
    expect(dish.uncertain).toBe(false);
  });

  it("escalates HIJAU top class to KUNING when a MERAH class score >= T_RED", () => {
    // rice = id 18 (HIJAU), katsudon = id 0 (MERAH)
    const det: RawDetection = {
      classId: 18,
      confidence: 0.72,
      box: [0, 0, 200, 200],
      scores: makeScores([
        [18, 0.72],
        [0, thresholds.T_RED],
      ]),
    };
    const dish = evaluateDishStatus(det, classes, kb, thresholds);
    expect(dish.class_key).toBe("rice");
    expect(dish.status).toBe("KUNING");
    expect(dish.escalated).toBe(true);
    expect(dish.reason.toLowerCase()).toContain("mirip");
    expect(dish.reason).toContain("Katsudon");
  });

  it("never shows HIJAU when confidence < T_UNSURE", () => {
    // rice = id 18 (HIJAU) with confidence below T_UNSURE (0.5)
    const det: RawDetection = {
      classId: 18,
      confidence: 0.35,
      box: [0, 0, 100, 100],
      scores: makeScores([[18, 0.35]]),
    };
    const dish = evaluateDishStatus(det, classes, kb, thresholds);
    expect(dish.uncertain).toBe(true);
    expect(dish.status).not.toBe("HIJAU");
    expect(dish.status).toBe("KUNING");
  });

  it("never downgrades MERAH even when confidence < T_UNSURE", () => {
    const det: RawDetection = {
      classId: 6, // tonjiru (MERAH)
      confidence: 0.32,
      box: [0, 0, 100, 100],
      scores: makeScores([[6, 0.32]]),
    };
    const dish = evaluateDishStatus(det, classes, kb, thresholds);
    expect(dish.uncertain).toBe(true);
    expect(dish.status).toBe("MERAH");
  });

  it("computes worst_status with priority MERAH > KUNING > HIJAU", () => {
    expect(computeWorstStatus(["HIJAU", "KUNING"])).toBe("KUNING");
    expect(computeWorstStatus(["HIJAU", "MERAH", "KUNING"])).toBe("MERAH");
    expect(computeWorstStatus(["HIJAU"])).toBe("HIJAU");
    expect(computeWorstStatus([])).toBe("HIJAU");
  });
});
