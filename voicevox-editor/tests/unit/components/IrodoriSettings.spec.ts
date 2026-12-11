import { shallowMount } from "@vue/test-utils";
import { describe, expect, it, vi } from "vitest";
import IrodoriSettings from "@/components/Talk/IrodoriSettings.vue";
import { irodoriV5 } from "@/domain/irodori";
import { AudioKey, EngineId, SpeakerId, StyleId } from "@/type/preload";

const engineId = EngineId("074fc39e-678b-4c13-8916-ffca8d505d1d");
const audioKey = AudioKey("audio-1");

vi.mock("@/store", () => ({
  useStore: () => ({
    state: {
      audioItems: {
        [audioKey]: {
          text: "こんにちは",
          voice: {
            engineId,
            speakerId: SpeakerId("04dbd989-32d0-40b4-9e71-17c920f2a8a9"),
            styleId: StyleId(0),
          },
          query: {
            speedScale: 1,
            pitchScale: 0,
            intonationScale: 1,
            volumeScale: 1,
            prePhonemeLength: 0.1,
            postPhonemeLength: 0.1,
            outputSamplingRate: 48000,
            outputStereo: false,
            accentPhrases: [],
          },
          irodori: { seed: 4763674 },
        },
      },
      engineIds: [engineId],
      engineInfos: {},
      altPortInfos: {},
      engineManifests: {
        [engineId]: {
          supportedFeatures: {
            adjustSpeedScale: true,
            adjustPitchScale: false,
            adjustIntonationScale: false,
            adjustVolumeScale: false,
          },
        },
      },
      characterInfos: { [engineId]: [] },
      enableMultiSelect: false,
    },
    getters: {
      UI_LOCKED: false,
      SELECTED_AUDIO_KEYS: [audioKey],
    },
    actions: {
      COMMAND_SET_IRODORI_SETTINGS: vi.fn(),
      COMMAND_CHANGE_AUDIO_TEXT: vi.fn(),
      COMMAND_MULTI_CHANGE_VOICE: vi.fn(),
      COMMAND_MULTI_SET_AUDIO_SPEED_SCALE: vi.fn(),
    },
  }),
}));

describe("IrodoriSettings.vue", () => {
  it("mounts without TDZ/runtime errors in both v5 and v4 modes", () => {
    for (const v5 of [true, false]) {
      irodoriV5.value = v5;
      const wrapper = shallowMount(IrodoriSettings, {
        props: { engineId, activeAudioKey: audioKey },
        global: {
          stubs: {
            QBtn: true,
            QCard: true,
            QCardSection: true,
            QExpansionItem: true,
            QFile: true,
            QIcon: true,
            QInput: true,
            QSelect: true,
            QSeparator: true,
            QSlider: true,
            QToggle: true,
            CharacterButton: true,
            IrodoriVoiceDesign: true,
          },
        },
      });
      expect(wrapper.find(".irodori-settings").exists()).toBe(true);
      wrapper.unmount();
    }
  });
});
