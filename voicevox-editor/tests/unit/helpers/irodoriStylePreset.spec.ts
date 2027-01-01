import { expect, test } from "vitest";
import { stylePresetFromLine } from "@/helpers/irodoriStylePreset";

test("セリフごとの項目を除いて、話者のスタイル用のプリセットを作る", () => {
  const preset = stylePresetFromLine("ささやき", "uuid-a", {
    speaker: 7,
    query: {
      speedScale: 1.2,
      pitchScale: 0,
      intonationScale: 1,
      volumeScale: 1,
      prePhonemeLength: 0.1,
      postPhonemeLength: 0.1,
      outputStereo: false,
      kana: "あ",
      irodori_text: "あ",
      irodori_seconds: 3,
      irodori_context_audio: { dataUrl: "data:audio/wav;base64,AA==" },
      irodori_caption: "小声で",
      irodori_seed: null,
      irodori_next_text: undefined,
    },
  });
  expect(preset).toEqual({
    id: -1,
    name: "ささやき",
    speaker_uuid: "uuid-a",
    style_id: 7,
    speedScale: 1.2,
    pitchScale: 0,
    intonationScale: 1,
    volumeScale: 1,
    prePhonemeLength: 0.1,
    postPhonemeLength: 0.1,
    irodori_caption: "小声で",
    irodori_seed: null,
    irodori_as_style: true,
  });
});
