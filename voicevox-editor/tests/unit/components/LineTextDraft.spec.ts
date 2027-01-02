import { shallowMount } from "@vue/test-utils";
import { Quasar } from "quasar";
import { expect, test, vi } from "vitest";
import { reactive } from "vue";
import AudioCell from "@/components/Talk/AudioCell.vue";
import { commitLineTextDrafts, lineTextDraft } from "@/helpers/lineTextDraft";
import { storeKey } from "@/store";
import { AudioKey, EngineId, SpeakerId, StyleId } from "@/type/preload";

const audioKey = AudioKey("line-1");

function mountCell(change: (payload: { text: string }) => Promise<void>) {
  const voice = {
    engineId: EngineId("engine-1"),
    speakerId: SpeakerId("spk-1"),
    styleId: StyleId(0),
  };
  const state = reactive({
    audioKeys: [audioKey],
    audioItems: { [audioKey]: { text: "", voice } },
    audioStates: { [audioKey]: { nowGenerating: false } },
    audioKeysWithInitializingSpeaker: [],
    engineIds: [voice.engineId],
    engineInfos: {},
    altPortInfos: {},
    irodoriAutoRetakeCount: 1,
  });
  const store = {
    state,
    getters: {
      UI_LOCKED: false,
      ACTIVE_AUDIO_KEY: audioKey,
      SELECTED_AUDIO_KEYS: [audioKey],
      USER_ORDERED_CHARACTER_INFOS: () => [],
      CHARACTER_INFO: () => undefined,
      ACTIVE_AUDIO_ELEM_CURRENT_TIME_GETTER: () => 0,
    },
    actions: {
      COMMAND_CHANGE_AUDIO_TEXT: change,
      SET_ACTIVE_AUDIO_KEY: vi.fn(),
      SET_SELECTED_AUDIO_KEYS: vi.fn(),
    },
  };
  return shallowMount(AudioCell, {
    props: { audioKey },
    global: {
      plugins: [[Quasar, {}]],
      provide: { [storeKey as symbol]: store },
      stubs: { QInput: false, QField: false },
    },
  });
}

test("打った文字は確定前から見え、欄を離れた直後に呼んでも確定を待つ", async () => {
  let finish = () => {};
  const change = vi.fn(
    () => new Promise<void>((resolve) => (finish = resolve)),
  );
  const wrapper = mountCell(change);
  const field = wrapper.find("textarea");
  await field.setValue("こんにちは");
  expect(lineTextDraft(audioKey)).toBe("こんにちは");
  expect(change).not.toHaveBeenCalled();

  await field.trigger("blur");
  let committed = false;
  const waiting = commitLineTextDrafts().then(() => (committed = true));
  await new Promise((resolve) => setTimeout(resolve, 20));
  expect(change).toHaveBeenCalledTimes(1);
  expect(committed).toBe(false);

  finish();
  await waiting;
  expect(lineTextDraft(audioKey)).toBeUndefined();
  wrapper.unmount();
});

test("確定に失敗しても、次の確定は行う", async () => {
  const change = vi
    .fn<() => Promise<void>>()
    .mockRejectedValueOnce(new Error("offline"))
    .mockResolvedValue(undefined);
  const wrapper = mountCell(change);
  const field = wrapper.find("textarea");
  await field.setValue("一回目");
  await expect(commitLineTextDrafts()).rejects.toThrow("offline");
  await field.setValue("二回目");
  await commitLineTextDrafts();
  expect(change).toHaveBeenLastCalledWith({ audioKey, text: "二回目" });
  wrapper.unmount();
  expect(lineTextDraft(audioKey)).toBeUndefined();
});
