import { describe, expect, test } from "vitest";
import {
  IRODORI_WARMUP_IDLE_MS,
  irodoriWarmupSpeakers,
  isNewIrodoriWarmupLoad,
  shouldAutoWarmup,
  type IrodoriWarmupStatus,
} from "@/domain/irodori";

const status = (
  overrides: Partial<IrodoriWarmupStatus> = {},
): IrodoriWarmupStatus => ({
  supported: true,
  reason: null,
  autoEnabled: true,
  running: false,
  done: 0,
  total: 0,
  current: null,
  auto: false,
  result: null,
  message: null,
  ...overrides,
});

describe("irodoriWarmupSpeakers", () => {
  const item = (engineId: string, styleId: number) => ({
    voice: { engineId, styleId },
  });

  test("そのエンジンの話者を上から順に重複なしで", () => {
    const items = {
      a: item("irodori", 3),
      b: item("other", 9),
      c: item("irodori", 1),
      d: item("irodori", 3),
    };
    expect(
      irodoriWarmupSpeakers(["a", "b", "c", "d", "missing"], items, "irodori"),
    ).toEqual([3, 1]);
  });

  test("多すぎる話者は上限まで", () => {
    const keys = Array.from({ length: 12 }, (_, i) => `k${i}`);
    const items = Object.fromEntries(keys.map((k, i) => [k, item("e", i)]));
    expect(irodoriWarmupSpeakers(keys, items, "e")).toHaveLength(8);
    expect(irodoriWarmupSpeakers(keys, items, "e", 3)).toEqual([0, 1, 2]);
  });
});

describe("shouldAutoWarmup", () => {
  const idle = IRODORI_WARMUP_IDLE_MS;
  const base = {
    status: status(),
    idleMs: idle,
    busy: false,
    triedSinceActivity: false,
  };

  test("放置が 1 分続いたら始める", () => {
    expect(shouldAutoWarmup(base)).toBe(true);
    expect(shouldAutoWarmup({ ...base, idleMs: idle - 1 })).toBe(false);
  });

  test("設定オフ・使えない・動いている・生成中・もう頼んだ・状態なしでは始めない", () => {
    expect(
      shouldAutoWarmup({ ...base, status: status({ autoEnabled: false }) }),
    ).toBe(false);
    expect(
      shouldAutoWarmup({ ...base, status: status({ supported: false }) }),
    ).toBe(false);
    expect(
      shouldAutoWarmup({ ...base, status: status({ running: true }) }),
    ).toBe(false);
    expect(shouldAutoWarmup({ ...base, busy: true })).toBe(false);
    expect(shouldAutoWarmup({ ...base, triedSinceActivity: true })).toBe(false);
    expect(shouldAutoWarmup({ ...base, status: undefined })).toBe(false);
  });
});

describe("isNewIrodoriWarmupLoad", () => {
  test("始められるようになったときと、モデルの番号が変わったとき", () => {
    // エディタを開いた直後・読み込みが済んだとき
    expect(isNewIrodoriWarmupLoad(undefined, status({ loadId: 1 }))).toBe(true);
    expect(
      isNewIrodoriWarmupLoad(
        status({ supported: false, reason: "モデルの読み込み前" }),
        status({ loadId: 1 }),
      ),
    ).toBe(true);
    // 設定での入れ替え（「読み込み前」が見えないまま番号だけ変わる）
    expect(
      isNewIrodoriWarmupLoad(status({ loadId: 1 }), status({ loadId: 2 })),
    ).toBe(true);
    expect(
      isNewIrodoriWarmupLoad(status({ loadId: 2 }), status({ loadId: 2 })),
    ).toBe(false);
    // 番号を返さない古いエンジン・始められない状態
    expect(isNewIrodoriWarmupLoad(status(), status())).toBe(false);
    expect(
      isNewIrodoriWarmupLoad(
        status({ loadId: 1 }),
        status({ supported: false, loadId: 2 }),
      ),
    ).toBe(false);
  });
});
