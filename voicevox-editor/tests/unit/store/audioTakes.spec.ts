import { beforeEach, describe, expect, test } from "vitest";
import {
  clampAutoRetakeCount,
  IRODORI_DEFAULT_AUTO_RETAKE_COUNT,
  IRODORI_MAX_AUTO_RETAKE_COUNT,
} from "@/domain/irodori";
import {
  audioTakeGroups,
  clearAudioTakes,
  getSelectedTake,
  isTakeGroupStaleForContext,
  pickNextRetakeSeed,
  readWavDurationSec,
  recordPrimaryTake,
  recordRetake,
  removeAudioTakes,
  selectTake,
  type AudioTake,
} from "@/store/audioTakes";
import { AudioKey } from "@/type/preload";

function makeWavBlob(durationSec: number, sampleRate = 24000): Blob {
  const numSamples = Math.round(durationSec * sampleRate);
  const dataBytes = numSamples * 2; // 16-bit mono
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeAscii = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i++) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };
  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byteRate
  view.setUint16(32, 2, true); // blockAlign
  view.setUint16(34, 16, true); // bitsPerSample
  writeAscii(36, "data");
  view.setUint32(40, dataBytes, true);
  return new Blob([buffer], { type: "audio/wav" });
}

function makeTake(
  id: string,
  seed: number,
  contextId?: string,
): AudioTake {
  return {
    id,
    seed,
    blob: new Blob(["wav"], { type: "audio/wav" }),
    cacheId: id,
    contextId,
  };
}

describe("audioTakes", () => {
  beforeEach(() => {
    clearAudioTakes();
  });

  test("clampAutoRetakeCount は 1〜5 に収め、未指定時は既定値（1＝オフ）を返す", () => {
    expect(clampAutoRetakeCount(undefined)).toBe(
      IRODORI_DEFAULT_AUTO_RETAKE_COUNT,
    );
    expect(clampAutoRetakeCount(Number.NaN)).toBe(
      IRODORI_DEFAULT_AUTO_RETAKE_COUNT,
    );
    expect(clampAutoRetakeCount(0)).toBe(1);
    expect(clampAutoRetakeCount(1)).toBe(1);
    expect(clampAutoRetakeCount(3.9)).toBe(3);
    expect(clampAutoRetakeCount(99)).toBe(IRODORI_MAX_AUTO_RETAKE_COUNT);
  });

  test("pickNextRetakeSeed は基準シードから重複しない次シードを選ぶ", () => {
    expect(pickNextRetakeSeed(100, new Set([100]))).toBe(101);
    expect(pickNextRetakeSeed(100, new Set([100, 101, 102]))).toBe(103);
    expect(pickNextRetakeSeed(2147483647, new Set([2147483647]))).toBe(0);
  });

  test("recordRetake は採用テイクを変えず最大 5 件まで追加し、条件不一致は捨てる", () => {
    const key = AudioKey("line-1");
    recordPrimaryTake(key, "cond-a", makeTake("c1", 100));

    expect(audioTakeGroups[key].selectedTakeId).toBe("c1");
    expect(recordRetake(key, "cond-other", makeTake("cx", 101))).toBe(false);
    expect(audioTakeGroups[key].takes).toHaveLength(1);

    for (let i = 1; i <= 6; i++) {
      recordRetake(key, "cond-a", makeTake(`c${i + 1}`, 100 + i));
    }

    expect(audioTakeGroups[key].takes).toHaveLength(
      IRODORI_MAX_AUTO_RETAKE_COUNT,
    );
    // 裏リテイクを追加しても採用テイク（★）は T1 のまま
    expect(audioTakeGroups[key].selectedTakeId).toBe("c1");
    expect(getSelectedTake(key)?.seed).toBe(100);
  });

  test("同一 conditionKey で再記録しても既存テイク一覧を保持し、採用を切り替えられる", () => {
    const key = AudioKey("line-1");
    recordPrimaryTake(key, "cond-a", makeTake("c1", 100));
    recordRetake(key, "cond-a", makeTake("c2", 101));

    const selected = selectTake(key, "c2");
    expect(selected?.seed).toBe(101);
    expect(audioTakeGroups[key].selectedTakeId).toBe("c2");

    // 採用した T2 で通常再生し直しても T1・T2 の両方残る
    recordPrimaryTake(key, "cond-a", makeTake("c2", 101));
    expect(audioTakeGroups[key].takes.map((t) => t.id)).toEqual(["c1", "c2"]);
    expect(audioTakeGroups[key].selectedTakeId).toBe("c2");

    // テキスト変更などで conditionKey が変わると新しいテイク群に置き換わる
    recordPrimaryTake(key, "cond-b", makeTake("c9", 101));
    expect(audioTakeGroups[key].takes.map((t) => t.id)).toEqual(["c9"]);
  });

  test("続き生成の直前行コンテキスト変更を検知し、元に戻すと解消する", () => {
    const line2 = AudioKey("line-2");
    const group = recordPrimaryTake(
      line2,
      "cond-line2",
      makeTake("l2-t1", 200, "line1-take1"),
    );

    expect(isTakeGroupStaleForContext(group, "line1-take1")).toBe(false);
    expect(isTakeGroupStaleForContext(group, "line1-take2")).toBe(true);
    expect(isTakeGroupStaleForContext(group, undefined)).toBe(true);
    // 元に戻せばズレ解消
    expect(isTakeGroupStaleForContext(group, "line1-take1")).toBe(false);

    // 直前行を参照していない単独生成行はズレ扱いにしない
    const standalone = recordPrimaryTake(
      AudioKey("line-solo"),
      "cond-solo",
      makeTake("solo-1", 300, undefined),
    );
    expect(isTakeGroupStaleForContext(standalone, "line1-take2")).toBe(false);
  });

  test("readWavDurationSec は PCM WAV の秒数を計算する", async () => {
    const blob = makeWavBlob(1.5, 24000);
    const sec = await readWavDurationSec(blob);
    expect(sec).toBeCloseTo(1.5, 3);
  });

  test("removeAudioTakes は対象行のテイクを削除する", () => {
    const key = AudioKey("line-del");
    recordPrimaryTake(key, "cond", makeTake("c1", 1));
    removeAudioTakes(key);
    expect(audioTakeGroups[key]).toBeUndefined();
  });
});
