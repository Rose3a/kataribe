import { describe, expect, it } from "vitest";
import {
  BlinkMotion,
  mouthOpenness,
  MouthMotion,
  referenceLevel,
} from "@/domain/tachie/motion";

/** 1 音 160ms の声。息継ぎ（無音）を後ろに付ける。 */
const speech = (loudness: number) => [
  ...Array.from({ length: 80 }, (_, i) =>
    Math.max(0.01, loudness * Math.sin((Math.PI * ((i % 8) + 0.5)) / 8)),
  ),
  ...Array<number>(20).fill(0),
];

/** 60fps で最後まで見て、出した段階を並べる。 */
function play(
  levels: number[],
  stages: number,
  speed: "slow" | "normal" = "normal",
) {
  const motion = new MouthMotion(speed);
  const result: number[] = [];
  for (let ms = 0; ms < levels.length * 20; ms += 1000 / 60) {
    const pose = motion.update({ levels, seconds: ms / 1000 }, stages, ms);
    if (pose.type === "open") result.push(pose.stage);
  }
  return result;
}
const openings = (track: number[]) =>
  track.filter((stage, i) => stage > 0 && (track[i - 1] ?? 0) === 0).length;

describe("口の動き", () => {
  it("段階のある口は途中も全開も使い、無音では閉じる", () => {
    const track = play(speech(0.2), 7);
    expect(new Set(track).size).toBeGreaterThanOrEqual(4);
    expect(Math.max(...track)).toBe(7);
    expect(track.slice(-15).every((stage) => stage === 0)).toBe(true);
  });

  it("声の小さい行でも同じように動く", () => {
    expect(play(speech(0.05), 7).slice(0, 80)).not.toContain(undefined);
    expect(Math.max(...play(speech(0.05), 7))).toBe(7);
  });

  it("開いた口が 1 枚だけでも 1 音ごとに開け閉めする", () => {
    expect(openings(play(speech(0.2), 1))).toBeGreaterThanOrEqual(8);
  });

  it("ゆっくりは切り替えが少ない", () => {
    const changes = (track: number[]) =>
      track.filter((stage, i) => i > 0 && stage !== track[i - 1]).length;
    expect(changes(play(speech(0.2), 7, "slow"))).toBeLessThan(
      changes(play(speech(0.2), 7)),
    );
  });

  it("全部が無音でも壊れない", () => {
    expect(referenceLevel([0, 0])).toBe(1);
    expect(mouthOpenness([0, 0], 5, 1, 0.4)).toBe(0);
    expect(play([0, 0, 0], 7).every((stage) => stage === 0)).toBe(true);
  });

  it("母音の口は時刻で選び、読めない所は音量の段階、「ん」は閉じる", () => {
    const levels = Array<number>(60).fill(0.2);
    const timeline = [
      { mora: "い", vowel: "i" as const, start: 0, end: 0.4 },
      { mora: "今", vowel: undefined, start: 0.4, end: 0.8 },
      { mora: "ん", vowel: "n" as const, start: 0.8, end: 1.2 },
    ];
    const motion = new MouthMotion("normal");
    const at = (seconds: number) =>
      motion.update({ levels, seconds }, 3, seconds * 1000, timeline, true);
    expect(at(0.2)).toEqual({ type: "vowel", vowel: "i" });
    expect(at(0.6)).toEqual({ type: "open", stage: 3 });
    at(1);
    expect(at(1.1)).toEqual({ type: "open", stage: 0 });
  });

  it("母音モードがオフならタイムラインがあっても開閉だけで動かす", () => {
    const levels = Array<number>(60).fill(0.2);
    const timeline = [
      { mora: "い", vowel: "i" as const, start: 0, end: 0.4 },
      { mora: "う", vowel: "u" as const, start: 0.4, end: 0.8 },
      { mora: "あ", vowel: "a" as const, start: 0.8, end: 1.2 },
    ];
    const motion = new MouthMotion("normal");
    const poses = [0.2, 0.6, 1.0].map((seconds) =>
      motion.update({ levels, seconds }, 3, seconds * 1000, timeline, false),
    );
    expect(poses.every((pose) => pose.type === "open")).toBe(true);
    expect(poses).not.toContainEqual(
      expect.objectContaining({ type: "vowel" }),
    );
  });

  it("開き具合の段階だけの口も、母音の時刻に合わせて開け方を変える", () => {
    const levels = Array<number>(80).fill(0.2);
    const timeline = (["a", "i", "n", "a"] as const).map((vowel, i) => ({
      mora: "",
      vowel,
      start: i * 0.4,
      end: (i + 1) * 0.4,
    }));
    const motion = new MouthMotion("normal");
    const stages = [0.2, 0.3, 0.6, 0.7, 1, 1.1, 1.4, 1.5].map((seconds) => {
      const pose = motion.update(
        { levels, seconds },
        7,
        seconds * 1000,
        timeline,
      );
      return pose.type === "open" ? pose.stage : -1;
    });
    expect([stages[1], stages[3], stages[5], stages[7]]).toEqual([7, 4, 0, 7]);
  });
});

describe("瞬き", () => {
  it("途中の絵を通って閉じ、同じ道で開く", () => {
    const blink = new BlinkMotion("normal", 0, () => 0);
    const stages: number[] = [];
    let now = 0;
    for (let i = 0; i < 6; i++) {
      const { stage, nextAt } = blink.update(now, 3);
      stages.push(stage);
      now = nextAt;
    }
    expect(stages).toEqual([0, 1, 2, 3, 2, 1]);
    expect(now).toBe(2200 + 35 * 4 + 110);
    expect(blink.update(now, 3).stage).toBe(0);
  });

  it("設定どおりの回数だけ瞬きする", () => {
    for (const [frequency, mean] of [
      ["normal", 3800],
      ["often", 2000],
    ] as const) {
      const blink = new BlinkMotion(frequency, 0, () => 0.5);
      let count = 0;
      let closed = false;
      for (let now = 0; now < 600000; now += 16) {
        const { stage } = blink.update(now, 1);
        if (stage > 0 && !closed) count++;
        closed = stage > 0;
      }
      expect(Math.abs(count - 600000 / (mean + 110))).toBeLessThan(5);
    }
  });

  it("なし・閉じた目が無いときは動かない", () => {
    expect(new BlinkMotion("off", 0).update(1e9, 1)).toEqual({
      stage: 0,
      nextAt: Infinity,
    });
    expect(new BlinkMotion("often", 0).update(1e9, 0).nextAt).toBe(Infinity);
  });
});
