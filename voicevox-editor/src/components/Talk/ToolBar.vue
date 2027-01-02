<template>
  <QHeader class="q-py-sm">
    <QToolbar>
      <template v-for="button in buttons" :key="button.text">
        <QSpace v-if="button.text == null" />
        <QBtn
          v-else
          unelevated
          color="toolbar-button"
          textColor="toolbar-button-display"
          class="text-no-wrap text-bold q-mr-sm"
          :disable="button.disable.value"
          :data-tutorial-target="button.tutorialTarget"
          @click="button.click"
          >{{ button.text }}</QBtn
        >
      </template>
    </QToolbar>
  </QHeader>
</template>

<script setup lang="ts">
import { computed, type ComputedRef } from "vue";
import { useStore } from "@/store";
import type { AudioKey, ToolbarButtonTagType } from "@/type/preload";
import { getToolbarButtonName } from "@/store/utility";
import { useHotkeyManager } from "@/plugins/hotkeyPlugin";
import { handlePossiblyNotMorphableError } from "@/store/audioGenerate";
import { describeEngineError } from "@/helpers/irodoriError";
import { commitLineTextDrafts } from "@/helpers/lineTextDraft";

type ButtonContent = {
  text: string;
  click(): void;
  disable: ComputedRef<boolean>;
  tutorialTarget?: string;
};

type SpacerContent = {
  text: null;
};

const store = useStore();

const uiLocked = computed(() => store.getters.UI_LOCKED);
const editor = "talk";
const canUndo = computed(() => store.getters.CAN_UNDO(editor));
const canRedo = computed(() => store.getters.CAN_REDO(editor));
const activeAudioKey = computed(() => store.getters.ACTIVE_AUDIO_KEY);
const nowPlayingContinuously = computed(
  () => store.state.nowPlayingContinuously,
);

const { registerHotkeyWithCleanup } = useHotkeyManager();
registerHotkeyWithCleanup({
  editor,
  name: "元に戻す",
  callback: () => {
    if (!uiLocked.value && canUndo.value) {
      undo();
    }
  },
});
registerHotkeyWithCleanup({
  editor,
  name: "やり直す",
  callback: () => {
    if (!uiLocked.value && canRedo.value) {
      redo();
    }
  },
});

registerHotkeyWithCleanup({
  editor,
  name: "連続再生/停止",
  callback: () => {
    if (nowPlayingContinuously.value) {
      stop();
    } else if (!uiLocked.value) {
      void playContinuously();
    }
  },
});

const undo = () => {
  void store.actions.UNDO({ editor });
};
const redo = () => {
  void store.actions.REDO({ editor });
};
/** 連続再生で飛ばした行を、行番号と理由つきで知らせる。同じ理由の行はまとめる。 */
const showContinuousFailures = async (
  failures: { audioKey: AudioKey; error: unknown }[],
) => {
  const linesByReason = new Map<string, number[]>();
  for (const { audioKey, error } of failures) {
    const reason =
      handlePossiblyNotMorphableError(error) ??
      (await describeEngineError(error));
    const line = store.state.audioKeys.indexOf(audioKey) + 1;
    linesByReason.set(reason, [...(linesByReason.get(reason) ?? []), line]);
  }
  void store.actions.SHOW_ALERT_DIALOG({
    title: `${failures.length}行を生成できませんでした`,
    message: [...linesByReason]
      .map(([reason, lines]) => {
        const shown = lines.slice(0, 10).join("・");
        const rest = lines.length > 10 ? ` ほか${lines.length - 10}行` : "";
        return `${shown}行目${rest}：${reason}`;
      })
      .join("\n"),
  });
};
const playContinuously = async () => {
  try {
    await commitLineTextDrafts();
    const failures = await store.actions.PLAY_CONTINUOUSLY_AUDIO();
    if (failures.length > 0) await showContinuousFailures(failures);
  } catch (e) {
    const msg = handlePossiblyNotMorphableError(e);
    void store.actions.SHOW_ALERT_DIALOG({
      title: "再生に失敗しました",
      message: msg ?? (await describeEngineError(e)),
    });
  }
};
const stop = () => {
  void store.actions.STOP_AUDIO();
};
const generateAndSaveSelectedAudio = async () => {
  await store.actions.SHOW_GENERATE_AND_SAVE_SELECTED_AUDIO_DIALOG();
};
const generateAndSaveAllAudio = async () => {
  await store.actions.SHOW_GENERATE_AND_SAVE_ALL_AUDIO_DIALOG();
};
const generateAndConnectAndSaveAudio = async () => {
  await store.actions.SHOW_GENERATE_AND_CONNECT_ALL_AUDIO_DIALOG();
};
const saveProject = async () => {
  await store.actions.SAVE_PROJECT_FILE_OVERWRITE();
};
const importTextFile = () => {
  void store.actions.COMMAND_IMPORT_FROM_FILE({ type: "dialog" });
};

const usableButtons: Record<
  ToolbarButtonTagType,
  Omit<ButtonContent, "text"> | null
> = {
  PLAY_CONTINUOUSLY: {
    click: playContinuously,
    disable: uiLocked,
    tutorialTarget: "play-continuously",
  },
  STOP: {
    click: stop,
    disable: computed(
      () =>
        !store.getters.NOW_PLAYING &&
        !nowPlayingContinuously.value &&
        !uiLocked.value,
    ),
  },
  EXPORT_AUDIO_SELECTED: {
    click: generateAndSaveSelectedAudio,
    disable: computed(() => !activeAudioKey.value || uiLocked.value),
    tutorialTarget: "export-audio-selected",
  },
  EXPORT_AUDIO_ALL: {
    click: generateAndSaveAllAudio,
    disable: uiLocked,
  },
  EXPORT_AUDIO_CONNECT_ALL: {
    click: generateAndConnectAndSaveAudio,
    disable: uiLocked,
  },
  SAVE_PROJECT: {
    click: saveProject,
    disable: uiLocked,
  },
  UNDO: {
    click: undo,
    disable: computed(() => !canUndo.value || uiLocked.value),
  },
  REDO: {
    click: redo,
    disable: computed(() => !canRedo.value || uiLocked.value),
  },
  IMPORT_TEXT: {
    click: importTextFile,
    disable: uiLocked,
  },
  EMPTY: null,
};

const buttons = computed(() =>
  store.state.toolbarSetting.map<ButtonContent | SpacerContent>((tag) => {
    const buttonContent = usableButtons[tag];
    if (buttonContent) {
      return {
        ...buttonContent,
        text: getToolbarButtonName(tag),
      };
    } else {
      return {
        text: null,
      };
    }
  }),
);
</script>
