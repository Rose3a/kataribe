import { describe, expect, test } from "vitest";
import {
  IRODORI_DEFAULT_CFG_RANGE,
  IRODORI_DEFAULT_CFG_SPEAKER,
  IRODORI_DEFAULT_CFG_STYLE,
  IRODORI_DEFAULT_CFG_TAG,
  IRODORI_DEFAULT_CFG_VOICE,
  IRODORI_V5_DEFAULT_CFG_RANGE,
  IRODORI_V5_DEFAULT_CFG_SPEAKER,
  irodoriBlockwiseLookaheadSupportedFromModelInfo,
  irodoriDefaultCfgRange,
  irodoriDefaultCfgSpeaker,
  loadLastUsedVoice,
  resolveLastUsedVoice,
  saveLastUsedVoice,
} from "@/domain/irodori";
import { audioItemSchema } from "@/domain/project/schema";
import {
  applyV5BracketTag,
  applyV5ScopedWrap,
  isV5EventBracketTag,
  splitTextForPaste,
  V5_BRACKET_TAG_GROUPS,
  V5_SCOPED_PRESETS,
  V5_SCOPED_TAGS,
} from "@/domain/v5InlineTags";
import { EngineId, SpeakerId, StyleId } from "@/type/preload";

describe("Irodori v5 domain helpers", () => {
  test("v5 CFG defaults match upstream recommendations while keeping v4 defaults", () => {
    expect(IRODORI_DEFAULT_CFG_SPEAKER).toBe(3);
    expect(IRODORI_DEFAULT_CFG_RANGE).toBe(0.75);
    expect(IRODORI_V5_DEFAULT_CFG_SPEAKER).toBe(5);
    expect(IRODORI_V5_DEFAULT_CFG_RANGE).toBe(1);
    expect(IRODORI_DEFAULT_CFG_VOICE).toBe(3);
    expect(IRODORI_DEFAULT_CFG_STYLE).toBe(5);
    expect(IRODORI_DEFAULT_CFG_TAG).toBe(5);
    expect(irodoriDefaultCfgSpeaker(false)).toBe(3);
    expect(irodoriDefaultCfgSpeaker(true)).toBe(5);
    expect(irodoriDefaultCfgRange(false)).toBe(0.75);
    expect(irodoriDefaultCfgRange(true)).toBe(1);
  });

  test("irodoriBlockwiseLookaheadSupportedFromModelInfo disables lookahead on v5", () => {
    expect(irodoriBlockwiseLookaheadSupportedFromModelInfo(undefined)).toBe(
      false,
    );
    expect(
      irodoriBlockwiseLookaheadSupportedFromModelInfo({
        v5: true,
        blockwise: true,
        blockwiseLookahead: false,
      }),
    ).toBe(false);
    expect(
      irodoriBlockwiseLookaheadSupportedFromModelInfo({
        v5: true,
        blockwise: true,
      }),
    ).toBe(false);
    expect(
      irodoriBlockwiseLookaheadSupportedFromModelInfo({
        v5: false,
        blockwise: true,
      }),
    ).toBe(true);
    expect(
      irodoriBlockwiseLookaheadSupportedFromModelInfo({
        blockwise: true,
        blockwiseLookahead: true,
      }),
    ).toBe(true);
  });

  test("audioItemSchema preserves v5 voice/style captions, v5 CFGs, and 60s duration", () => {
    const parsed = audioItemSchema.parse({
      text: "<whisper>ひそひそ</whisper> [sigh] お疲れさま。",
      voice: {
        engineId: EngineId("074fc39e-678b-4c13-8916-ffca8d505d1d"),
        speakerId: SpeakerId("04dbd989-32d0-40b4-9e71-17c920f2a8a9"),
        styleId: StyleId(0),
      },
      irodori: {
        seconds: 60,
        voiceCaption: "透明感のある若い女性の声",
        styleCaption: "優しく穏やかに話す",
        cfgText: 3,
        cfgSpeaker: 5,
        cfgVoice: 3,
        cfgStyle: 5,
        cfgTag: 5,
      },
    });
    expect(parsed.irodori?.seconds).toBe(60);
    expect(parsed.irodori?.voiceCaption).toBe("透明感のある若い女性の声");
    expect(parsed.irodori?.styleCaption).toBe("優しく穏やかに話す");
    expect(parsed.irodori?.cfgVoice).toBe(3);
    expect(parsed.irodori?.cfgStyle).toBe(5);
    expect(parsed.irodori?.cfgTag).toBe(5);
  });

  test("v5 inline tag definitions contain the 7 scoped tags and unique bracket tags", () => {
    expect(V5_SCOPED_TAGS.map((t) => t.name)).toStrictEqual([
      "whisper",
      "emphasis",
      "soft",
      "fast",
      "slow",
      "stress",
      "forceful",
    ]);
    const tags = V5_BRACKET_TAG_GROUPS.flatMap((g) =>
      g.items.map((item) => item.tag),
    );
    expect(tags.length).toBeGreaterThan(20);
    expect(new Set(tags).size).toBe(tags.length);
    for (const tag of tags) {
      expect(tag).toMatch(/^\[[^\]]+\]$/);
    }
    expect(V5_SCOPED_PRESETS.length).toBeGreaterThanOrEqual(5);
    for (const preset of V5_SCOPED_PRESETS) {
      expect(preset.open.startsWith("<")).toBe(true);
      expect(preset.close.startsWith("</")).toBe(true);
    }
  });

  test("v5 bracket tag helper merges consecutive delivery tags with commas and keeps event tags separate", () => {
    // 1. Insert first delivery tag without trailing space
    const step1 = applyV5BracketTag("ねえ、聞いて", 0, "[shy]", "delivery");
    expect(step1).toStrictEqual({ text: "[shy]ねえ、聞いて", cursor: 5 });

    // 2. Clicking a second delivery tag merges into [shy, breathy]
    const step2 = applyV5BracketTag(
      step1.text,
      step1.cursor,
      "[breathy]",
      "delivery",
    );
    expect(step2).toStrictEqual({
      text: "[shy, breathy]ねえ、聞いて",
      cursor: 14,
    });

    // 3. Clicking an already-present descriptor is a no-op
    const step3 = applyV5BracketTag(
      step2.text,
      step2.cursor,
      "[breathy]",
      "delivery",
    );
    expect(step3).toStrictEqual(step2);

    // 4. Event tag right before a delivery tag does NOT merge (tag_examples.md pattern)
    const ev1 = applyV5BracketTag("えっ、うそ……!", 0, "[sharp gasp]", "event");
    expect(ev1).toStrictEqual({ text: "[sharp gasp]えっ、うそ……!", cursor: 12 });
    expect(isV5EventBracketTag("[sharp gasp]")).toBe(true);
    const ev2 = applyV5BracketTag(
      ev1.text,
      ev1.cursor,
      "[startled, breathy]",
      "delivery",
    );
    expect(ev2).toStrictEqual({
      text: "[sharp gasp][startled, breathy]えっ、うそ……!",
      cursor: 31,
    });

    // 5. Event tag right after a delivery tag stays separate
    const ev3 = applyV5BracketTag(
      "[calm, measured narration]その夜",
      26,
      "[pause]",
      "event",
    );
    expect(ev3).toStrictEqual({
      text: "[calm, measured narration][pause]その夜",
      cursor: 33,
    });
  });

  test("v5 scoped wrap helper handles both empty cursor and selected range presets", () => {
    const wrapped = applyV5ScopedWrap(
      "ねえ、起きてる?",
      0,
      8,
      "<whisper>[hushed, breathy]",
      "</whisper>",
    );
    expect(wrapped).toStrictEqual({
      text: "<whisper>[hushed, breathy]ねえ、起きてる?</whisper>",
      cursor: 44,
    });

    const empty = applyV5ScopedWrap(
      "",
      0,
      0,
      "<whisper>[tender, breathy]<slow>",
      "</slow></whisper>",
    );
    expect(empty).toStrictEqual({
      text: "<whisper>[tender, breathy]<slow></slow></whisper>",
      cursor: 32,
    });

    for (const pos of [0, 3, 12]) {
      const whole = applyV5ScopedWrap(
        "こんにちは、世界です。",
        pos,
        pos,
        "<fast>",
        "</fast>",
      );
      expect(whole).toStrictEqual({
        text: "<fast>こんにちは、世界です。</fast>",
        cursor: "<fast>こんにちは、世界です。</fast>".length,
      });
    }
  });

  test("splitTextForPaste keeps closing tags attached to periods and balances scopes across split cells", () => {
    // 1. Single sentence ending with 。</soft> stays as 1 cell (no orphan </soft>)
    expect(
      splitTextForPaste(
        "<soft>[teasing, breathy]ソーセージ、ね……[soft breathy moan]中から、汁が出ちゃう……。</soft>",
        "PERIOD_AND_NEW_LINE",
      ),
    ).toStrictEqual([
      "<soft>[teasing, breathy]ソーセージ、ね……[soft breathy moan]中から、汁が出ちゃう……。</soft>",
    ]);

    // 2. Multi-sentence text inside <soft>...</soft> splits cleanly and balances tags on every cell
    expect(
      splitTextForPaste(
        "<soft>[teasing, breathy]ほら、これ……[soft breathy giggle]一番まずいきゅうり、だよ。[soft inhale]太くて、長くて、曲がってるやつ。</soft>\n[breathy, trembling]先っぽを……",
        "PERIOD_AND_NEW_LINE",
      ),
    ).toStrictEqual([
      "<soft>[teasing, breathy]ほら、これ……[soft breathy giggle]一番まずいきゅうり、だよ。</soft>",
      "<soft>[soft inhale]太くて、長くて、曲がってるやつ。</soft>",
      "[breathy, trembling]先っぽを……",
    ]);

    // 3. Multiline LLM formatting with <soft> / </soft> on their own lines produces no tag-only cells
    expect(
      splitTextForPaste(
        "<soft>\nおはよう。\nよく眠れた？\n</soft>",
        "NEW_LINE",
      ),
    ).toStrictEqual(["<soft>おはよう。</soft>", "<soft>よく眠れた？</soft>"]);

    // 4. Nested scoped tags close in reverse order and reopen in forward order
    expect(
      splitTextForPaste(
        "<whisper><slow>ひそひそ。ゆっくり。</slow></whisper>",
        "PERIOD_AND_NEW_LINE",
      ),
    ).toStrictEqual([
      "<whisper><slow>ひそひそ。</slow></whisper>",
      "<whisper><slow>ゆっくり。</slow></whisper>",
    ]);

    // 5. Closing quotes + closing tags stay attached to the period
    expect(
      splitTextForPaste(
        "<whisper>「内緒だよ。」</whisper>普通に戻る。",
        "PERIOD_AND_NEW_LINE",
      ),
    ).toStrictEqual(["<whisper>「内緒だよ。」</whisper>", "普通に戻る。"]);

    // 6. Plain text without tags splits normally; OFF preserves raw text
    expect(
      splitTextForPaste("こんにちは。元気ですか？", "PERIOD_AND_NEW_LINE"),
    ).toStrictEqual(["こんにちは。", "元気ですか？"]);
    expect(
      splitTextForPaste("<soft>A。B。</soft>", "OFF"),
    ).toStrictEqual(["<soft>A。B。</soft>"]);

    // 7. Manual paste of a standalone closing tag is preserved (not swallowed)
    expect(
      splitTextForPaste("</soft>", "PERIOD_AND_NEW_LINE"),
    ).toStrictEqual(["</soft>"]);
  });

  test("last used voice persistence resolves by exact id, speakerId, or speakerName fallback", () => {
    localStorage.clear();
    expect(loadLastUsedVoice()).toBeNull();

    const voices = [
      { engineId: "e1", speakerId: "sp-tsukuyomi", styleId: 1, name: "つくよみちゃん" },
      { engineId: "e1", speakerId: "sp-remielle", styleId: 2, name: "remielle_warm64" },
      { engineId: "e1", speakerId: "sp-lind", styleId: 3, name: "リンドヴェル" },
    ];
    saveLastUsedVoice({
      speakerId: "sp-remielle",
      styleId: 2,
      speakerName: "remielle_warm64",
    });
    expect(loadLastUsedVoice()).toStrictEqual({
      speakerId: "sp-remielle",
      styleId: 2,
      speakerName: "remielle_warm64",
    });
    expect(
      resolveLastUsedVoice(voices, (v) => v.name)?.speakerId,
    ).toBe("sp-remielle");

    // Fallback to speakerName when speakerId/styleId changed
    saveLastUsedVoice({
      speakerId: "sp-old-uuid",
      styleId: 99,
      speakerName: "リンドヴェル",
    });
    expect(
      resolveLastUsedVoice(voices, (v) => v.name)?.speakerId,
    ).toBe("sp-lind");
  });
});
