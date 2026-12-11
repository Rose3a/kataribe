import { describe, expect, test, vi, beforeEach } from "vitest";
import { shallowMount } from "@vue/test-utils";
import { reactive } from "vue";
import AudioCell from "@/components/Talk/AudioCell.vue";
import { storeKey } from "@/store";
import { irodoriBlockwise } from "@/domain/irodori";
import {
  clearAudioTakes,
  recordPrimaryTake,
  recordRetake,
} from "@/store/audioTakes";
import { rememberLineAudio } from "@/store/audioGenerate";
import { AudioKey, EngineId, SpeakerId, StyleId } from "@/type/preload";

function createMockStore(overrides?: { autoRetakeCount?: number }) {
  const line1 = AudioKey("line-1");
  const line2 = AudioKey("line-2");
  const engineId = EngineId("engine-1");
  const speakerId = SpeakerId("spk-1");
  const styleId = StyleId(0);

  const state = reactive({
    audioKeys: [line1, line2],
    audioItems: {
      [line1]: {
        text: "1",
        voice: { engineId, speakerId, styleId },
        query: undefined,
      },
      [line2]: {
        text: "2",
        voice: { engineId, speakerId, styleId },
        query: undefined,
      },
    },
    audioStates: {
      [line1]: { nowGenerating: false },
      [line2]: { nowGenerating: false },
    },
    audioKeysWithInitializingSpeaker: [] as AudioKey[],
    nowPlayingAudioKey: undefined as AudioKey | undefined,
    showPlaybackTextFollow: false,
    showTextLineNumber: false,
    showAudioLength: false,
    enableMultiSelect: true,
    splitTextWhenPaste: "PERIOD_AND_NEW_LINE",
    engineIds: [engineId],
    engineInfos: {},
    altPortInfos: {},
    irodoriAutoRetakeCount: overrides?.autoRetakeCount ?? 2,
  });

  const actions = {
    PLAY_AUDIO_TAKE: vi.fn().mockResolvedValue(true),
    SELECT_AUDIO_TAKE: vi.fn().mockResolvedValue(undefined),
    GENERATE_AUDIO_RETAKE: vi.fn().mockResolvedValue(true),
    COMMAND_CHANGE_AUDIO_TEXT: vi.fn(),
    COMMAND_SET_AUDIO_KEYS: vi.fn(),
  };

  const store = {
    state,
    getters: {
      UI_LOCKED: false,
      ACTIVE_AUDIO_KEY: line1,
      SELECTED_AUDIO_KEYS: [line1],
      USER_ORDERED_CHARACTER_INFOS: () => [],
      CHARACTER_INFO: () => undefined,
      ACTIVE_AUDIO_ELEM_CURRENT_TIME_GETTER: () => 0,
    },
    actions,
  };

  return { store, actions, line1, line2 };
}

function mountCell(store: unknown, audioKey: AudioKey) {
  return shallowMount(AudioCell, {
    props: { audioKey },
    global: {
      provide: {
        [storeKey as symbol]: store,
      },
      stubs: {
        QIcon: true,
        QInput: true,
        QBtn: true,
        CharacterButton: true,
        ContextMenu: true,
      },
    },
  });
}

describe("AudioCell take bar", () => {
  beforeEach(() => {
    clearAudioTakes();
    irodoriBlockwise.value = false;
  });

  test("自動リテイク無効(1)かつ1テイクのみのときはテイクバーを表示しない", () => {
    const { store, line1 } = createMockStore({ autoRetakeCount: 1 });
    recordPrimaryTake(line1, "cond-1", {
      id: "t1",
      seed: 100,
      blob: new Blob(["a"]),
      cacheId: "t1",
    });

    const wrapper = mountCell(store, line1);
    expect(wrapper.find('[data-testid="audio-take-bar"]').exists()).toBe(false);
    wrapper.unmount();
  });

  test("複数テイクの試聴・採用・追加ボタンが正しいアクションを呼ぶ", async () => {
    const { store, actions, line1 } = createMockStore({ autoRetakeCount: 2 });
    recordPrimaryTake(line1, "cond-1", {
      id: "t1",
      seed: 100,
      blob: new Blob(["a"]),
      cacheId: "t1",
      durationSec: 1.2,
    });
    recordRetake(line1, "cond-1", {
      id: "t2",
      seed: 101,
      blob: new Blob(["b"]),
      cacheId: "t2",
      durationSec: 1.5,
    });

    const wrapper = mountCell(store, line1);
    expect(wrapper.find('[data-testid="audio-take-bar"]').exists()).toBe(true);

    // テイク2の試聴ボタン → PLAY_AUDIO_TAKE（採用は変えない）
    await wrapper
      .find('[data-testid="audio-take-chip-2"] .audio-take-play')
      .trigger("click");
    expect(actions.PLAY_AUDIO_TAKE).toHaveBeenCalledWith({
      audioKey: line1,
      takeId: "t2",
    });
    expect(actions.SELECT_AUDIO_TAKE).not.toHaveBeenCalled();

    // テイク2の採用ボタン → SELECT_AUDIO_TAKE
    await wrapper
      .find('[data-testid="audio-take-chip-2"] .audio-take-adopt')
      .trigger("click");
    expect(actions.SELECT_AUDIO_TAKE).toHaveBeenCalledWith({
      audioKey: line1,
      takeId: "t2",
    });

    // 追加ボタン → GENERATE_AUDIO_RETAKE({ appendOne: true })
    await wrapper.find('[data-testid="audio-take-add"]').trigger("click");
    expect(actions.GENERATE_AUDIO_RETAKE).toHaveBeenCalledWith({
      audioKey: line1,
      appendOne: true,
    });

    wrapper.unmount();
  });

  test("前の行の採用テイクが変わると2行目に更新案内バッジが出る", async () => {
    irodoriBlockwise.value = true;
    const { store, line1, line2 } = createMockStore({ autoRetakeCount: 2 });
    rememberLineAudio(line1, "line1-t1", new Blob(["a"]));
    recordPrimaryTake(line2, "cond-2", {
      id: "l2-t1",
      seed: 200,
      blob: new Blob(["c"]),
      cacheId: "l2-t1",
      contextId: "line1-t1",
    });

    const wrapper = mountCell(store, line2);
    expect(wrapper.find('[data-testid="audio-take-stale"]').exists()).toBe(
      false,
    );

    // 1行目の採用を t2 へ切り替え
    rememberLineAudio(line1, "line1-t2", new Blob(["b"]));
    await wrapper.vm.$nextTick();
    expect(wrapper.find('[data-testid="audio-take-stale"]').exists()).toBe(
      true,
    );

    // 1行目の採用を t1 へ戻すと消える
    rememberLineAudio(line1, "line1-t1", new Blob(["a"]));
    await wrapper.vm.$nextTick();
    expect(wrapper.find('[data-testid="audio-take-stale"]').exists()).toBe(
      false,
    );

    wrapper.unmount();
  });
});
