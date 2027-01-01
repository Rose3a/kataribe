import { beforeEach, expect, test } from "vitest";
import { store } from "@/store";
import type { AudioItem } from "@/store/type";
import { AudioKey } from "@/type/preload";
import { resetMockMode, uuid4 } from "@/helpers/random";
import { cloneWithUnwrapProxy } from "@/helpers/cloneWithUnwrapProxy";

const initialState = cloneWithUnwrapProxy(store.state);
beforeEach(() => {
  store.replaceState(cloneWithUnwrapProxy(initialState));

  resetMockMode();
});

test("コマンド実行で履歴が作られる", async () => {
  await store.actions.COMMAND_SET_AUDIO_KEYS({
    audioKeys: [AudioKey(uuid4())],
  });
  const { audioKeys, redoCommands, undoCommands } = store.state;
  expect({ audioKeys, redoCommands, undoCommands }).toMatchSnapshot();
});

test("全部の行を消すと代わりの行が残り、1 回で元に戻せる", async () => {
  const item = (text: string) =>
    ({
      text,
      voice: { engineId: "e", speakerId: "s", styleId: 0 },
    }) as never as AudioItem;
  const keys: AudioKey[] = [];
  for (const text of ["一", "二", "三"])
    keys.push(
      await store.actions.COMMAND_REGISTER_AUDIO_ITEM({
        audioItem: item(text),
        prevAudioKey: keys.at(-1),
      }),
    );
  const replacement = { audioKey: AudioKey(uuid4()), audioItem: item("") };
  void store.actions.COMMAND_MULTI_REMOVE_AUDIO_ITEM({
    audioKeys: keys,
    replacement,
  });
  expect(store.state.audioKeys).toEqual([replacement.audioKey]);
  void store.actions.UNDO({ editor: "talk" });
  expect(store.state.audioKeys).toEqual(keys);
  expect(keys.map((key) => store.state.audioItems[key].text)).toEqual([
    "一",
    "二",
    "三",
  ]);
});
