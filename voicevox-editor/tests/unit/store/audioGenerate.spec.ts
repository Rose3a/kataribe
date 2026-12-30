import path from "node:path";
import { afterEach, describe, test, expect } from "vitest";
import {
  calculateAudioLength,
  lineSynthesisRequest,
} from "@/store/audioGenerate";
import { convertAudioQueryFromEngineToEditor } from "@/store/proxy";
import { AudioQueryFromJSON } from "@/openapi/models";
import { IRODORI_DEFAULT_SEED, irodoriV5 } from "@/domain/irodori";
import { EngineId, SpeakerId, StyleId } from "@/type/preload";
import type {
  AudioStoreState,
  EditorAudioQuery,
  SettingStoreState,
} from "@/store/type";

const baseEditorAudioQuery: EditorAudioQuery = {
  accentPhrases: [],
  speedScale: 1,
  pitchScale: 0,
  intonationScale: 1,
  volumeScale: 1,
  prePhonemeLength: 0.1,
  postPhonemeLength: 0.1,
  pauseLengthScale: 1,
  outputSamplingRate: 24000,
  outputStereo: false,
  kana: "",
};

describe("audioGenerate", () => {
  describe("画面が合成に送る query", () => {
    afterEach(() => {
      irodoriV5.value = false;
    });

    // エンジンのテスト（irodori-tts/tests/test_screen_api_match.py）が、この query と
    // /audio_query の結果をそのまま送った場合とで同じ音声になるかを確かめる。
    // 画面の既定値を変えたら `vitest --run -u` で書き出し直し、エンジン側のテストも動かすこと。
    test("設定を変えていないセリフの query を、エンジンのテスト用に書き出したものと同じこと", async () => {
      const text =
        "今日は API のテストです。画面と同じ声で読めるか、確かめます。";
      const engineId = EngineId("208cf94d-43d2-4cf5-a0b1-9e2e30a5e4b1");
      const state = {
        engineSettings: { [engineId]: { outputSamplingRate: "engineDefault" } },
        engineManifests: { [engineId]: { defaultSamplingRate: 48000 } },
        savingSetting: { outputStereo: false },
        experimentalSetting: { enableInterrogativeUpspeak: false },
      } as unknown as AudioStoreState & SettingStoreState;
      // エンジンの /audio_query の応答（voicevox_engine._query）
      const engineQuery = {
        accent_phrases: [],
        speedScale: 1.0,
        pitchScale: 0.0,
        intonationScale: 1.0,
        volumeScale: 1.0,
        prePhonemeLength: 0.1,
        postPhonemeLength: 0.1,
        outputSamplingRate: 48000,
        outputStereo: false,
        kana: text,
        irodori_text: text,
      };
      const queries: Record<string, unknown> = {};
      for (const generation of ["v4", "v5"]) {
        irodoriV5.value = generation === "v5";
        const { query } = await lineSynthesisRequest(state, {
          text,
          voice: {
            engineId,
            speakerId: SpeakerId("speaker"),
            styleId: StyleId(1),
          },
          query: convertAudioQueryFromEngineToEditor(
            AudioQueryFromJSON(engineQuery),
          ),
          irodori: { seed: IRODORI_DEFAULT_SEED },
        });
        queries[generation] = query;
      }
      await expect(
        JSON.stringify({ text, queries }, undefined, 2) + "\n",
      ).toMatchFileSnapshot(
        path.resolve(
          import.meta.dirname,
          "../../../../irodori-tts/tests/data/screen_query.json",
        ),
      );
    });
  });

  describe("calculateAudioLength", () => {
    test("アクセント句がない場合は0を返すこと", () => {
      const audioQuery: EditorAudioQuery = {
        ...baseEditorAudioQuery,
        accentPhrases: [],
      };

      expect(calculateAudioLength(audioQuery)).toBe(0);
    });

    test("アクセント句がある場合の計算が正しいこと", () => {
      const audioQuery: EditorAudioQuery = {
        ...baseEditorAudioQuery,
        accentPhrases: [
          {
            moras: [
              {
                text: "あ",
                vowel: "a",
                vowelLength: 0.2,
                pitch: 0,
                consonant: "a",
                consonantLength: 0.1,
              }, // 0.3
              {
                text: "い",
                vowel: "i",
                vowelLength: 0.2,
                pitch: 0,
                consonant: undefined,
                consonantLength: undefined,
              }, // 0.2
            ],
            accent: 1,
            pauseMora: undefined,
          },
        ],
      };

      // 0.1(pre) + 0.3 + 0.2 + 0.1(post) = 0.7
      expect(calculateAudioLength(audioQuery)).toBeCloseTo(0.7);
    });

    test("speedScaleが反映されること", () => {
      const audioQuery: EditorAudioQuery = {
        ...baseEditorAudioQuery,
        accentPhrases: [
          {
            moras: [
              {
                text: "あ",
                vowel: "a",
                vowelLength: 0.2,
                pitch: 0,
                consonant: "a",
                consonantLength: 0.1,
              },
            ],
            accent: 1,
            pauseMora: undefined,
          },
        ],
        speedScale: 2, // 2倍速
      };

      // (0.1(pre) + 0.3 + 0.1(post)) / 2 = 0.25
      expect(calculateAudioLength(audioQuery)).toBeCloseTo(0.25);
    });

    test("ポーズがある場合の計算が正しいこと", () => {
      const audioQuery: EditorAudioQuery = {
        ...baseEditorAudioQuery,
        accentPhrases: [
          {
            moras: [
              {
                text: "あ",
                vowel: "a",
                vowelLength: 0.2,
                pitch: 0,
                consonant: "a",
                consonantLength: 0.1,
              },
            ],
            accent: 1,
            pauseMora: {
              text: "、",
              vowel: "pau",
              vowelLength: 0.5,
              pitch: 0,
            }, // 0.5 * 1.5 = 0.75
          },
        ],
        pauseLengthScale: 1.5,
      };

      // 0.1 + 0.3 + 0.75 + 0.1 = 1.25
      expect(calculateAudioLength(audioQuery)).toBeCloseTo(1.25);
    });
    test("prePhonemeLengthが反映されること", () => {
      const audioQuery: EditorAudioQuery = {
        ...baseEditorAudioQuery,
        accentPhrases: [
          {
            moras: [
              {
                text: "あ",
                vowel: "a",
                vowelLength: 0.2,
                pitch: 0,
                consonant: "a",
                consonantLength: 0.1,
              },
            ],
            accent: 1,
            pauseMora: undefined,
          },
        ],
        prePhonemeLength: 0.5,
      };

      // 0.5(pre) + 0.3 + 0.1(post) = 0.9
      expect(calculateAudioLength(audioQuery)).toBeCloseTo(0.9);
    });

    test("postPhonemeLengthが反映されること", () => {
      const audioQuery: EditorAudioQuery = {
        ...baseEditorAudioQuery,
        accentPhrases: [
          {
            moras: [
              {
                text: "あ",
                vowel: "a",
                vowelLength: 0.2,
                pitch: 0,
                consonant: "a",
                consonantLength: 0.1,
              },
            ],
            accent: 1,
            pauseMora: undefined,
          },
        ],
        postPhonemeLength: 0.5,
      };

      // 0.1(pre) + 0.3 + 0.5(post) = 0.9
      expect(calculateAudioLength(audioQuery)).toBeCloseTo(0.9);
    });
  });
});
