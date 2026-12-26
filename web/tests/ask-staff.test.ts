import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  buildStaffSpeechText,
  evaluateStaffReply,
  getStaffAudioUrl,
  pickJapaneseVoice,
  STAFF_INTRO_JA,
  STAFF_REPLY_OPTIONS,
} from "@/lib/halal/askStaff";
import { loadHalalKb } from "@/lib/halal/data";
import type { DishResult } from "@/lib/halal/types";

function makeDish(overrides: Partial<DishResult> = {}): DishResult {
  return {
    box: [10, 10, 100, 100],
    class_key: "rice",
    display_name: "Nasi putih",
    name_ja: "ご飯",
    ask_staff: "白いご飯だけですか？",
    confidence: 0.9,
    status: "HIJAU",
    reason: "Hanya nasi putih tanpa daging atau alkohol.",
    uncertain: false,
    escalated: false,
    ...overrides,
  };
}

describe("askStaff helpers", () => {
  it("builds Japanese speech text with Muslim intro, dish name, and question", () => {
    const text = buildStaffSpeechText(
      makeDish({ name_ja: "味噌汁", ask_staff: "だしにみりんや酒は入っていますか？" }),
    );
    expect(text).toContain(STAFF_INTRO_JA);
    expect(text).toContain("味噌汁");
    expect(text).toContain("だしにみりんや酒は入っていますか？");
  });

  it("prefers ja-JP voice over generic ja and returns null when unavailable", () => {
    const enVoice = { lang: "en-US", name: "English" };
    const jaGeneric = { lang: "ja", name: "Japanese" };
    const jaJp = { lang: "ja-JP", name: "Haruka" };
    const jaUnderscore = { lang: "ja_JP", name: "Kyoko" };

    expect(pickJapaneseVoice([enVoice, jaGeneric, jaJp])).toEqual(jaJp);
    expect(pickJapaneseVoice([enVoice, jaUnderscore])).toEqual(jaUnderscore);
    expect(pickJapaneseVoice([enVoice, jaGeneric])).toEqual(jaGeneric);
    expect(pickJapaneseVoice([enVoice])).toBeNull();
  });

  it("provides 4 unambiguous waiter reply options", () => {
    expect(STAFF_REPLY_OPTIONS.map((o) => o.id)).toEqual([
      "free",
      "adjustable",
      "contains",
      "unsure",
    ]);
  });

  it("evaluates waiter replies conservatively for MERAH, meat, escalated, and uncertain dishes", () => {
    const safeRice = evaluateStaffReply(makeDish(), "free");
    expect(safeRice.tone).toBe("safe");

    const miso = makeDish({
      class_key: "miso_soup",
      display_name: "Sup miso",
      status: "KUNING",
    });
    expect(evaluateStaffReply(miso, "free").tone).toBe("safe");
    expect(evaluateStaffReply(miso, "contains").tone).toBe("danger");
    expect(evaluateStaffReply(miso, "adjustable").tone).toBe("caution");
    expect(evaluateStaffReply(miso, "unsure").tone).toBe("caution");

    const katsudon = makeDish({
      class_key: "katsudon",
      display_name: "Katsudon",
      status: "MERAH",
    });
    expect(evaluateStaffReply(katsudon, "free").tone).toBe("caution");

    const oyakodon = makeDish({
      class_key: "oyakodon",
      display_name: "Oyakodon",
      status: "KUNING",
    });
    const oyakodonFree = evaluateStaffReply(oyakodon, "free");
    expect(oyakodonFree.tone).toBe("caution");
    expect(oyakodonFree.detail).toContain("halal");

    const escalated = makeDish({ escalated: true, status: "KUNING" });
    expect(evaluateStaffReply(escalated, "free").tone).toBe("caution");

    const uncertain = makeDish({ uncertain: true, status: "KUNING" });
    expect(evaluateStaffReply(uncertain, "free").tone).toBe("caution");
  });

  it("provides a pre-generated Japanese MP3 audio file for every dish in halal_kb.json", () => {
    const kb = loadHalalKb();
    const audioDir = path.resolve(process.cwd(), "public", "audio", "ask-staff");

    for (const key of Object.keys(kb)) {
      expect(getStaffAudioUrl(key)).toBe(`/audio/ask-staff/${key}.mp3`);
      const filePath = path.join(audioDir, `${key}.mp3`);
      expect(fs.existsSync(filePath), `Audio file hilang untuk ${key}`).toBe(true);
      expect(fs.statSync(filePath).size).toBeGreaterThanOrEqual(4096);
    }
  });
});
