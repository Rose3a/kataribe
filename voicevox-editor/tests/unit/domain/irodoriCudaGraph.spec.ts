import { describe, expect, test } from "vitest";
import {
  irodoriCudaGraphPartView,
  irodoriCudaGraphSummary,
  type IrodoriTimingCudaGraphPart,
} from "@/domain/irodori";

const part = (
  name: string,
  replays: number,
  captures: number,
  eager: number,
): IrodoriTimingCudaGraphPart => ({
  name,
  label: name,
  replays,
  captures,
  eager,
});

describe("irodoriCudaGraphSummary", () => {
  test("古いエンジン（cudaGraph なし）はバッジを出さない", () => {
    expect(irodoriCudaGraphSummary(undefined)).toBeUndefined();
    expect(irodoriCudaGraphSummary(null)).toBeUndefined();
  });

  test("使わないときは理由を添える", () => {
    const s = irodoriCudaGraphSummary({
      enabled: false,
      reason: "省VRAM のため無効",
      parts: [],
    });
    expect(s?.state).toBe("off");
    expect(s?.tooltip).toBe("省VRAM のため無効");
    expect(s?.headline).toBe("使っていない（省VRAM のため無効）");
  });

  test("全部リプレイ・初回記録あり・一部・通常実行・対象なしを見分ける", () => {
    const state = (parts: IrodoriTimingCudaGraphPart[]) =>
      irodoriCudaGraphSummary({ enabled: true, parts })?.state;
    expect(state([part("a", 1, 0, 0), part("b", 2, 0, 0)])).toBe("replay");
    expect(state([part("a", 1, 0, 0), part("b", 0, 1, 0)])).toBe("capture");
    expect(state([part("a", 1, 0, 0), part("b", 0, 0, 1)])).toBe("partial");
    expect(state([part("a", 0, 0, 2)])).toBe("eager");
    expect(state([])).toBe("none");
  });

  test("リプレイした処理の数をバッジと見出しに出す", () => {
    const all = irodoriCudaGraphSummary({
      enabled: true,
      parts: [part("a", 1, 0, 0), part("b", 1, 0, 0), part("c", 3, 0, 0)],
    });
    expect(all?.label).toBe("CUDA Graph リプレイ 3/3 か所");
    expect(all?.headline).toBe("3 か所すべてリプレイ");

    const first = irodoriCudaGraphSummary({
      enabled: true,
      parts: [
        part("a", 1, 0, 0),
        part("b", 1, 0, 0),
        part("c", 0, 1, 0),
        part("d", 0, 1, 0),
      ],
    });
    expect(first?.label).toBe("CUDA Graph 初回記録あり（リプレイ 2/4 か所）");
    expect(first?.headline).toBe("4 か所中 2 か所は初回記録（次からリプレイ）");
  });
});

describe("irodoriCudaGraphPartView", () => {
  test("処理の名前から段階を決める", () => {
    const phase = (name: string) =>
      irodoriCudaGraphPartView(part(name, 1, 0, 0)).phase;
    expect(phase("text_encoder")).toBe("duration");
    expect(phase("duration_tail")).toBe("duration");
    expect(phase("context_kv")).toBe("generate");
    expect(phase("prefix_encoder")).toBe("generate");
    expect(phase("dit")).toBe("generate");
    expect(phase("unknown")).toBeUndefined();
  });

  test("状態と表示の文言（1 回なら回数を書かない）", () => {
    const view = (p: IrodoriTimingCudaGraphPart) => {
      const v = irodoriCudaGraphPartView(p);
      return [v.state, v.statusText];
    };
    expect(view(part("a", 1, 0, 0))).toEqual(["replay", "リプレイ"]);
    expect(view(part("a", 15, 0, 0))).toEqual(["replay", "リプレイ×15"]);
    expect(view(part("a", 0, 1, 0))).toEqual(["capture", "初回記録"]);
    expect(view(part("a", 11, 2, 2))).toEqual([
      "capture",
      "初回記録×2＋リプレイ×11",
    ]);
    expect(view(part("a", 2, 0, 1))).toEqual(["mixed", "リプレイ×2・通常"]);
    expect(view(part("a", 0, 0, 3))).toEqual(["eager", "通常実行×3"]);
  });
});
