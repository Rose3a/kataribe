import { describe, expect, it } from "vitest";
import { markSpoken, spokenText } from "@/helpers/spokenText";
import { charTimesFromAnchors, estimateCharTimes } from "@/helpers/textFollow";

describe("声に出さない書き込み", () => {
  it("演出タグと絵文字を除く", () => {
    expect(spokenText("[calm, measured narration] あー、まぁ")).toBe(
      " あー、まぁ",
    );
    expect(spokenText("<laugh>やった</laugh>😮\u200d💨👋🏻ね⏸️ＡＢ［笑］")).toBe(
      "やったねＡＢ",
    );
  });

  it("ふつうの括弧・数字・記号・閉じ忘れは残す", () => {
    for (const text of ["（注）3#4*", "[閉じ忘れ", "1 < 2", "「はい」"])
      expect(spokenText(text)).toBe(text);
  });

  it("文字を落とさずに印だけ付ける", () => {
    const text = "[calm]あ😊い";
    const marked = markSpoken(text);
    expect(marked.map(({ char }) => char).join("")).toBe(text);
    expect(
      marked.filter(({ spoken }) => spoken).map(({ char }) => char),
    ).toEqual(["あ", "い"]);
  });
});

describe("文字ごとの表示", () => {
  const text = "[calm] あい、[sigh]う";

  it("発話時刻をタグに割り当てず、声に出す文字だけに付ける", () => {
    const anchors = [
      { char: "あ", start: 0.3, end: 0.5 },
      { char: "い", start: 0.5, end: 0.7 },
      { char: "う", start: 1.2, end: 1.4 },
    ];
    const chars = charTimesFromAnchors(text, anchors);
    const timeOf = (char: string) =>
      chars.find((item) => item.char === char)?.t;
    expect([timeOf("あ"), timeOf("い"), timeOf("う")]).toEqual([0.3, 0.5, 1.2]);
    expect(chars.filter(({ spoken }) => !spoken)).toHaveLength(12);
    // 二分探索で探すので、時刻は前から順に並ぶ
    expect(chars.every((item, i) => i === 0 || chars[i - 1].t <= item.t)).toBe(
      true,
    );
  });

  it("推定でも、タグの分の時間を取らない", () => {
    const first = (line: string) =>
      estimateCharTimes(line, 3).find(({ char }) => char === "あ")?.t;
    expect(first(text)).toBe(first("あい、う"));
    expect(estimateCharTimes("[calm]😊", 3)).toEqual([]);
  });
});
