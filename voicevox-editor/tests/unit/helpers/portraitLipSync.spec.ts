import { describe, expect, it } from "vitest";
import {
  createVolumeEnvelope,
  moraTimeline,
  moraTimelineFromAnchors,
  vowelAt,
  vowelOf,
} from "@/helpers/portraitLipSync";

describe("vowelOf", () => {
  it("ひらがな・カタカナの母音を返す", () => {
    expect(vowelOf("あ")).toBe("a");
    expect(vowelOf("キ")).toBe("i");
    expect(vowelOf("す")).toBe("u");
    expect(vowelOf("ネ")).toBe("e");
    expect(vowelOf("を")).toBe("o");
  });

  it("ん と っ は口を閉じる扱いにする", () => {
    expect(vowelOf("ん")).toBe("n");
    expect(vowelOf("っ")).toBe("n");
    expect(vowelOf("ン")).toBe("n");
  });

  it("母音を持たない文字は undefined", () => {
    expect(vowelOf("、")).toBeUndefined();
    expect(vowelOf("A")).toBeUndefined();
  });
});

describe("moraTimeline", () => {
  it("音声長をモーラ数で比例配分する", () => {
    const steps = moraTimeline("あいうえお", 1.0);
    expect(steps).toHaveLength(5);
    expect(steps[0].start).toBe(0);
    expect(steps[4].end).toBeCloseTo(1.0, 3);
    expect(steps[0].vowel).toBe("a");
    expect(steps[4].vowel).toBe("o");
    for (let i = 1; i < steps.length; i++) {
      expect(steps[i].start).toBeCloseTo(steps[i - 1].end, 4);
    }
  });

  it("拗音・長音符・促音を前後のモーラへ畳む", () => {
    const steps = moraTimeline("きゃーっ", 1.0);
    expect(steps.map((s) => s.vowel)).toEqual(["a", "n"]);
    expect(steps[0].end - steps[0].start).toBeGreaterThan(
      steps[1].end - steps[1].start,
    );
  });

  it("句読点は口を閉じた区間になる", () => {
    const steps = moraTimeline("あ、い", 1.0);
    expect(steps.map((s) => s.vowel)).toEqual(["a", "n", "i"]);
  });

  it("空文字や0秒では空のタイムラインを返す", () => {
    expect(moraTimeline("", 1.0)).toHaveLength(0);
    expect(moraTimeline("あい", 0)).toHaveLength(0);
  });
});

describe("vowelAt", () => {
  it("時刻から現在の母音を引ける", () => {
    const steps = moraTimeline("あいう", 3);
    expect(vowelAt(steps, 0.1)).toBe("a");
    expect(vowelAt(steps, 1.5)).toBe("i");
    expect(vowelAt(steps, 2.9)).toBe("u");
  });

  it("範囲外は undefined", () => {
    const steps = moraTimeline("あい", 1);
    expect(vowelAt(steps, -0.1)).toBeUndefined();
    expect(vowelAt(steps, 2)).toBeUndefined();
    expect(vowelAt([], 0.5)).toBeUndefined();
  });
});

describe("moraTimelineFromAnchors", () => {
  it("ASRの文字時刻をモーラへ変換し、拗音・長音を畳む", () => {
    const anchors = [
      { char: "き", start: 0.0, end: 0.16 },
      { char: "ゃ", start: 0.16, end: 0.24 },
      { char: "ー", start: 0.24, end: 0.4 },
      { char: "り", start: 0.4, end: 0.56 },
      { char: "ん", start: 0.56, end: 0.72 },
    ];
    const steps = moraTimelineFromAnchors(anchors);
    expect(steps).toHaveLength(3);
    expect(steps[0]).toEqual({ mora: "き", vowel: "a", start: 0, end: 0.4 });
    expect(steps[1].vowel).toBe("i");
    expect(steps[2]).toEqual({
      mora: "ん",
      vowel: "n",
      start: 0.56,
      end: 0.72,
    });
  });

  it("句読点が混じっても母音は文字から決まる", () => {
    const steps = moraTimelineFromAnchors([
      { char: "あ", start: 0.1, end: 0.3 },
      { char: "、", start: 0.3, end: 0.5 },
      { char: "え", start: 0.5, end: 0.7 },
    ]);
    expect(steps.map((step) => step.vowel)).toEqual(["a", "n", "e"]);
  });
});

describe("読みの分からない文字", () => {
  it("漢字は閉じた口と決めつけず、長さは 2 モーラ弱で数える", () => {
    const [kanji, kana, stop] = moraTimeline("今は。", 3.6);
    expect(kanji.vowel).toBeUndefined();
    expect(kanji.end - kanji.start).toBeCloseTo(1.8, 3);
    expect(kana.vowel).toBe("a");
    expect(stop.vowel).toBe("n");
    const [first, last] = moraTimelineFromAnchors([
      { char: "今", start: 0, end: 0.3 },
      { char: "、", start: 0.3, end: 0.5 },
    ]);
    expect([first.vowel, last.vowel]).toEqual([undefined, "n"]);
  });
});

describe("createVolumeEnvelope", () => {
  it("preserves silence, opposite-phase stereo and the final partial frame", () => {
    const channels = [
      new Float32Array([0, 0, 0.5, -0.5, 0.25]),
      new Float32Array([0, 0, -0.5, 0.5, -0.25]),
    ];
    const audio = {
      sampleRate: 100,
      length: 5,
      numberOfChannels: 2,
      getChannelData: (channel: number) => channels[channel],
    } as AudioBuffer;
    expect([...createVolumeEnvelope(audio)]).toEqual([0, 0.5, 0.25]);
  });
});
