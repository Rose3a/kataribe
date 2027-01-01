<template>
  <QLayout reveal elevated container class="layout-container">
    <ToolBar />

    <QPageContainer>
      <QPage class="main-row-panes">
        <ProgressView />
        <EngineStartupOverlay
          :isCompletedInitialStartup
          :startupError
          :startupStage
        />

        <QSplitter
          horizontal
          reverse
          unit="px"
          :limits="[
            shouldShowAudioDetail ? audioDetailPaneMinHeight : 0,
            shouldShowAudioDetail ? audioDetailPaneMaxHeight : 0,
          ]"
          separatorClass="home-splitter"
          :separatorStyle="{
            height: shouldShowPanes && shouldShowAudioDetail ? '3px' : '0',
          }"
          class="full-width"
          beforeClass="overflow-hidden"
          :disable="!shouldShowPanes || !shouldShowAudioDetail"
          :modelValue="shouldShowAudioDetail ? audioDetailPaneHeight : 0"
          data-testid="audio-detail-pane-splitter"
          @update:modelValue="updateAudioDetailPane"
        >
          <template #before>
            <QSplitter
              :limits="[MIN_PORTRAIT_PANE_WIDTH, MAX_PORTRAIT_PANE_WIDTH]"
              separatorClass="home-splitter"
              :separatorStyle="{ width: shouldShowPanes ? '3px' : '0' }"
              beforeClass="overflow-hidden"
              :disable="!shouldShowPanes"
              :modelValue="portraitPaneWidth"
              @update:modelValue="updatePortraitPane"
            >
              <template #before>
                <CharacterPortrait />
              </template>
              <template #after>
                <QSplitter
                  reverse
                  unit="px"
                  :limits="[audioInfoPaneMinWidth, audioInfoPaneMaxWidth]"
                  separatorClass="home-splitter"
                  :separatorStyle="{ width: shouldShowPanes ? '3px' : '0' }"
                  class="full-width overflow-hidden"
                  :disable="!shouldShowPanes"
                  :modelValue="audioInfoPaneWidth"
                  @update:modelValue="updateAudioInfoPane"
                >
                  <template #before>
                    <div
                      class="audio-cell-pane"
                      :class="{ 'is-dragging': fileDropEventCounter > 0 }"
                      @dragenter="fileDropEventCounter++"
                      @dragleave="fileDropEventCounter--"
                      @dragover.prevent
                      @drop.prevent="
                        fileDropEventCounter = 0;
                        loadDroppedFile($event);
                      "
                    >
                      <Draggable
                        ref="cellsRef"
                        class="audio-cells"
                        :modelValue="audioKeys"
                        :itemKey
                        ghostClass="ghost"
                        filter="input"
                        :preventOnFilter="false"
                        :disabled="picking"
                        @start="onReorderStart"
                        @end="onReorderEnd"
                        @click.self="onAudioCellPaneClick"
                      >
                        <template #item="{ element: audioKey }">
                          <AudioCell
                            :ref="addAudioCellRef"
                            class="draggable-cursor"
                            :class="{
                              // 並び替え中はドラッグしているAudioCell以外の選択中のAudioCellは非表示にする
                              // TODO: SortableJSのmulti drag pluginを使う（https://github.com/SortableJS/Sortable/tree/master/plugins/MultiDrag）
                              hidden:
                                reorderingState.isReordering &&
                                selectedAudioKeys.includes(audioKey) &&
                                reorderingState.holdingAudioKey !== audioKey,
                            }"
                            :audioKey
                            :picking
                            :picked="pickedKeys.has(audioKey)"
                            @focusCell="focusCell"
                            @pick="pickLine"
                          />
                        </template>
                      </Draggable>
                      <!-- 一覧に重ねると行の削除ボタンが隠れるので、下に帯を分けて置く -->
                      <div
                        v-if="picking"
                        class="line-actions"
                        role="group"
                        aria-label="まとめて削除"
                      >
                        <span class="picked-count" aria-live="polite">{{
                          pickedCount === 0
                            ? "消す行を押してください（Shift で範囲）"
                            : `${pickedCount}行を選択中`
                        }}</span>
                        <QSpace />
                        <QBtn
                          flat
                          dense
                          :label="
                            pickedCount === audioKeys.length
                              ? 'すべて外す'
                              : 'すべて選ぶ'
                          "
                          :disable="uiLocked"
                          @click="pickAllLines"
                        />
                        <QBtn flat dense label="やめる" @click="stopPicking" />
                        <QBtn
                          unelevated
                          dense
                          color="warning"
                          textColor="white"
                          icon="delete_outline"
                          class="q-px-sm"
                          :label="`${pickedCount}行を削除`"
                          :disable="uiLocked || pickedCount === 0"
                          @click="removePickedLines"
                        />
                      </div>
                      <div
                        v-else-if="
                          showAddAudioItemButton || audioKeys.length > 1
                        "
                        class="line-actions"
                      >
                        <QBtn
                          v-if="audioKeys.length > 1"
                          flat
                          dense
                          icon="checklist"
                          label="まとめて削除"
                          class="q-px-sm"
                          :disable="uiLocked"
                          @click="startPicking"
                        />
                        <QSpace />
                        <QBtn
                          v-if="showAddAudioItemButton"
                          round
                          unelevated
                          icon="add"
                          color="primary"
                          textColor="display-on-primary"
                          :disable="uiLocked"
                          aria-label="テキストを追加"
                          @click="addAudioItem"
                        ></QBtn>
                      </div>
                    </div>
                  </template>
                  <template #after>
                    <AudioInfo
                      v-if="activeAudioKey != undefined"
                      :activeAudioKey
                    />
                  </template>
                </QSplitter>
              </template>
            </QSplitter>
          </template>
          <template #after>
            <AudioDetail
              v-if="activeAudioKey != undefined && shouldShowAudioDetail"
              :activeAudioKey
            />
          </template>
        </QSplitter>

        <QResizeObserver
          ref="resizeObserverRef"
          @resize="({ height }) => changeAudioDetailPaneMaxHeight(height)"
        />
      </QPage>
    </QPageContainer>
  </QLayout>
</template>

<script setup lang="ts">
import {
  computed,
  onBeforeUpdate,
  ref,
  toRaw,
  type VNodeRef,
  watch,
} from "vue";
import Draggable from "vuedraggable";
import { Notify, QResizeObserver } from "quasar";
import AudioCell from "./AudioCell.vue";
import AudioDetail from "./AudioDetail.vue";
import AudioInfo from "./AudioInfo.vue";
import CharacterPortrait from "./CharacterPortrait.vue";
import ToolBar from "./ToolBar.vue";
import { useStore } from "@/store";
import ProgressView from "@/components/ProgressView.vue";
import EngineStartupOverlay from "@/components/EngineStartupOverlay.vue";
import type { AudioItem } from "@/store/type";
import {
  AudioKey,
  type PresetKey,
  type SplitterPositionType,
  type Voice,
} from "@/type/preload";
import { uuid4 } from "@/helpers/random";
import { useHotkeyManager } from "@/plugins/hotkeyPlugin";
import onetimeWatch from "@/helpers/onetimeWatch";
import path from "@/helpers/path";
import {
  actionPostfixSelectNthCharacter,
  type HotkeyActionNameType,
} from "@/domain/hotkeyAction";
import { isElectron } from "@/helpers/platform";
import { dragAndDropReorder } from "@/helpers/reorderHelper";
import { handlePossiblyNotMorphableError } from "@/store/audioGenerate";
import { describeEngineError } from "@/helpers/irodoriError";
import { resolveLastUsedVoice } from "@/domain/irodori";

const props = defineProps<{
  isEnginesReady: boolean;
  isProjectFileLoaded: boolean | "waiting";
  startupError: string;
  startupStage: string;
}>();

const store = useStore();

const audioKeys = computed(() => store.state.audioKeys);
const selectedAudioKeys = computed(() => store.getters.SELECTED_AUDIO_KEYS);
const uiLocked = computed(() => store.getters.UI_LOCKED);

const isMultiSelectEnabled = computed(() => store.state.enableMultiSelect);

const { registerHotkeyWithCleanup } = useHotkeyManager();

registerHotkeyWithCleanup({
  editor: "talk",
  name: "音声書き出し",
  callback: () => {
    if (!uiLocked.value) {
      void store.actions.SHOW_GENERATE_AND_SAVE_ALL_AUDIO_DIALOG();
    }
  },
});
registerHotkeyWithCleanup({
  editor: "talk",
  name: "選択音声を書き出し",
  callback: () => {
    if (!uiLocked.value) {
      void store.actions.SHOW_GENERATE_AND_SAVE_SELECTED_AUDIO_DIALOG();
    }
  },
});
registerHotkeyWithCleanup({
  editor: "talk",
  name: "音声を繋げて書き出し",
  callback: () => {
    if (!uiLocked.value) {
      void store.actions.SHOW_GENERATE_AND_CONNECT_ALL_AUDIO_DIALOG();
    }
  },
});
registerHotkeyWithCleanup({
  editor: "talk",
  name: "テキストを繋げて書き出す",
  callback: () => {
    if (!uiLocked.value) {
      void store.actions.SHOW_CONNECT_AND_EXPORT_TEXT_DIALOG();
    }
  },
});
registerHotkeyWithCleanup({
  editor: "talk",
  name: "テキストを読み込む",
  callback: () => {
    if (!uiLocked.value) {
      void store.actions.COMMAND_IMPORT_FROM_FILE({ type: "dialog" });
    }
  },
});
registerHotkeyWithCleanup({
  editor: "talk",
  // テキスト編集中でも使えるようにし、未確定の入力は先に保存する。
  enableInTextbox: true,
  name: "選択中のセリフを生成して再生",
  callback: () => {
    if (!uiLocked.value) {
      void generateAndPlayActiveAudio();
    }
  },
});
// 本家では調整欄（AudioDetail）が登録するが、Irodori では調整欄を出さないのでここで登録する。
// テキスト欄の入力中は効かない（Space は文字の入力に使う）。
registerHotkeyWithCleanup({
  editor: "talk",
  name: "再生/停止",
  callback: () => {
    if (store.getters.NOW_PLAYING) {
      void store.actions.STOP_AUDIO();
      return;
    }
    const audioKey = activeAudioKey.value;
    if (
      !uiLocked.value &&
      audioKey != undefined &&
      !store.state.audioStates[audioKey]?.nowGenerating
    ) {
      void generateAndPlayActiveAudio();
    }
  },
});

registerHotkeyWithCleanup({
  editor: "talk",
  name: "テキスト欄にフォーカスを戻す",
  callback: () => {
    if (activeAudioKey.value != undefined) {
      focusCell({ audioKey: activeAudioKey.value, focusTarget: "textField" });
    }
  },
});
registerHotkeyWithCleanup({
  editor: "talk",
  enableInTextbox: true,
  name: "テキスト欄を複製",
  callback: () => {
    if (activeAudioKey.value != undefined) {
      void duplicateAudioItem();
    }
  },
});
registerHotkeyWithCleanup({
  editor: "talk",
  enableInTextbox: true,
  name: "テキスト欄を追加",
  callback: () => {
    if (!uiLocked.value) {
      void addAudioItem();
    }
  },
});
registerHotkeyWithCleanup({
  editor: "talk",
  enableInTextbox: true,
  name: "テキスト欄を削除",
  callback: () => {
    if (!uiLocked.value) {
      void removeAudioItem();
    }
  },
});
registerHotkeyWithCleanup({
  editor: "talk",
  enableInTextbox: true,
  name: "テキスト欄からフォーカスを外す",
  callback: () => {
    if (!uiLocked.value) {
      if (document.activeElement instanceof HTMLInputElement) {
        document.activeElement.blur();
      }
    }
  },
});
registerHotkeyWithCleanup({
  editor: "talk",
  enableInTextbox: false,
  name: "すべて選択",
  callback: () => {
    if (!uiLocked.value && isMultiSelectEnabled.value) {
      void store.actions.SET_SELECTED_AUDIO_KEYS({
        audioKeys: audioKeys.value,
      });
    }
  },
});
for (let i = 0; i < 10; i++) {
  registerHotkeyWithCleanup({
    editor: "talk",
    enableInTextbox: true,
    name: `${i + 1}${actionPostfixSelectNthCharacter}` as HotkeyActionNameType,
    callback: () => {
      if (!uiLocked.value) {
        void onCharacterSelectHotkey(i);
      }
    },
  });
}

const removeAudioItem = async () => {
  if (activeAudioKey.value == undefined) throw new Error();
  audioCellRefs[activeAudioKey.value].removeCell();
};

const onCharacterSelectHotkey = async (selectedCharacterIndex: number) => {
  if (activeAudioKey.value == undefined) throw new Error();
  audioCellRefs[activeAudioKey.value].selectCharacterAt(selectedCharacterIndex);
};

const generateAndPlayActiveAudio = async () => {
  const audioKey = activeAudioKey.value;
  if (audioKey == undefined) return;

  // Ctrl+Enterをテキスト欄内で押しても、最新の入力内容で生成する。
  await audioCellRefs[audioKey]?.commitText();
  try {
    await store.actions.PLAY_AUDIO({ audioKey });
  } catch (e) {
    const msg = handlePossiblyNotMorphableError(e);
    void store.actions.SHOW_ALERT_DIALOG({
      title: "再生に失敗しました",
      message: msg ?? (await describeEngineError(e)),
    });
  }
};

// view
const DEFAULT_PORTRAIT_PANE_WIDTH = 22; // %
const MIN_PORTRAIT_PANE_WIDTH = 0;
const MAX_PORTRAIT_PANE_WIDTH = 40;
const DEFAULT_AUDIO_INFO_PANE_WIDTH = 300; // px
const MIN_AUDIO_INFO_PANE_WIDTH = 280;
const MAX_AUDIO_INFO_PANE_WIDTH = 420;
const MIN_AUDIO_DETAIL_PANE_HEIGHT = 185; // px
const MAX_AUDIO_DETAIL_PANE_HEIGHT = 500;

const portraitPaneWidth = ref(0);
const audioInfoPaneWidth = ref(0);
const audioInfoPaneMinWidth = ref(0);
const audioInfoPaneMaxWidth = ref(0);
const audioDetailPaneHeight = ref(0);
const audioDetailPaneMinHeight = ref(0);
const audioDetailPaneMaxHeight = ref(0);

const changeAudioDetailPaneMaxHeight = (height: number) => {
  if (!activeAudioKey.value) return;

  const maxHeight = height - 200;
  if (maxHeight > MAX_AUDIO_DETAIL_PANE_HEIGHT) {
    // 最大値以上なら最大値に設定
    audioDetailPaneMaxHeight.value = MAX_AUDIO_DETAIL_PANE_HEIGHT;
  } else if (height < 200 + MIN_AUDIO_DETAIL_PANE_HEIGHT) {
    // 最低値以下になってしまう場合は無制限に
    audioDetailPaneMaxHeight.value = Infinity;
  } else {
    audioDetailPaneMaxHeight.value = maxHeight;
  }
};

const splitterPosition = computed<SplitterPositionType>(
  () => store.state.splitterPosition,
);

const updateSplitterPosition = async (
  propertyName: keyof SplitterPositionType,
  newValue: number,
) => {
  const newSplitterPosition = {
    ...splitterPosition.value,
    [propertyName]: newValue,
  };
  await store.actions.SET_ROOT_MISC_SETTING({
    key: "splitterPosition",
    value: newSplitterPosition,
  });
};

const updatePortraitPane = async (width: number) => {
  portraitPaneWidth.value = width;
  await updateSplitterPosition("portraitPaneWidth", width);
};

const updateAudioInfoPane = async (width: number) => {
  audioInfoPaneWidth.value = width;
  await updateSplitterPosition("audioInfoPaneWidth", width);
};

const updateAudioDetailPane = async (height: number) => {
  audioDetailPaneHeight.value = height;
  await updateSplitterPosition("audioDetailPaneHeight", height);
};
// component
let audioCellRefs: Record<AudioKey, InstanceType<typeof AudioCell>> = {};
const addAudioCellRef: VNodeRef = (audioCellRef) => {
  if (audioCellRef && !(audioCellRef instanceof Element)) {
    const typedAudioCellRef = audioCellRef as InstanceType<typeof AudioCell>;
    audioCellRefs[typedAudioCellRef.audioKey] = typedAudioCellRef;
  }
};
onBeforeUpdate(() => {
  audioCellRefs = {};
});

const resizeObserverRef = ref<QResizeObserver>();

// 並び替え
const itemKey = (key: string) => key;
type DraggableEvent = CustomEvent & {
  oldIndex: number;
  newIndex: number | null;
};

type ReorderingState =
  | { isReordering: false }
  | { isReordering: true; holdingAudioKey: AudioKey };

const reorderingState = ref<ReorderingState>({ isReordering: false });

const onReorderStart = (e: DraggableEvent) => {
  const audioKey = audioKeys.value[e.oldIndex];
  if (!selectedAudioKeys.value.includes(audioKey)) {
    // 選択されていないものがドラッグされた場合は、クリックしたときにフォーカスを移す
    void store.actions.SET_ACTIVE_AUDIO_KEY({ audioKey });
    void store.actions.SET_SELECTED_AUDIO_KEYS({
      audioKeys: [audioKey],
    });
  }
  reorderingState.value = { isReordering: true, holdingAudioKey: audioKey };
};
const onReorderEnd = (e: DraggableEvent) => {
  reorderingState.value = { isReordering: false };
  if (e.newIndex == undefined) return;

  const newAudioKeys = dragAndDropReorder(
    audioKeys.value,
    new Set(selectedAudioKeys.value),
    e.oldIndex,
    e.newIndex,
  );

  void store.actions.COMMAND_SET_AUDIO_KEYS({
    audioKeys: newAudioKeys,
  });
};

// セルを追加
const activeAudioKey = computed<AudioKey | undefined>(
  () => store.getters.ACTIVE_AUDIO_KEY,
);
const addAudioItem = async () => {
  const prevAudioKey = activeAudioKey.value;
  let voice: Voice | undefined = undefined;
  let presetKey: PresetKey | undefined = undefined;
  let baseAudioItem: AudioItem | undefined = undefined;

  if (prevAudioKey != undefined) {
    voice = store.state.audioItems[prevAudioKey].voice;
    presetKey = store.state.audioItems[prevAudioKey].presetKey;
    baseAudioItem = store.state.audioItems[prevAudioKey];
  }

  const audioItem = await store.actions.GENERATE_AUDIO_ITEM({
    voice,
    presetKey,
    baseAudioItem,
  });

  const newAudioKey = await store.actions.COMMAND_REGISTER_AUDIO_ITEM({
    audioItem,
    prevAudioKey: activeAudioKey.value,
  });
  audioCellRefs[newAudioKey].focusCell({ focusTarget: "textField" });
};
const duplicateAudioItem = async () => {
  const prevAudioKey = activeAudioKey.value;

  // audioItemが選択されていない状態で押されたら何もしない
  if (prevAudioKey == undefined) return;

  const prevAudioItem = toRaw(store.state.audioItems[prevAudioKey]);

  const newAudioKey = await store.actions.COMMAND_REGISTER_AUDIO_ITEM({
    audioItem: structuredClone(prevAudioItem),
    prevAudioKey: activeAudioKey.value,
  });
  audioCellRefs[newAudioKey].focusCell({ focusTarget: "textField" });
};

// まとめて削除する行選び
const picking = ref(false);
const picked = ref<AudioKey[]>([]);
let lastPicked: AudioKey | undefined;
/** 選んだあとに元に戻すなどで無くなった行は数えない。 */
const pickedKeys = computed(
  () => new Set(audioKeys.value.filter((key) => picked.value.includes(key))),
);
const pickedCount = computed(() => pickedKeys.value.size);
const startPicking = () => {
  // 複数選択で選んである行があれば、それを選んだ状態から始める
  picked.value =
    isMultiSelectEnabled.value && selectedAudioKeys.value.length > 1
      ? [...selectedAudioKeys.value]
      : [];
  lastPicked = undefined;
  picking.value = true;
};
const stopPicking = () => {
  picking.value = false;
  picked.value = [];
};
const pickLine = (audioKey: AudioKey, range: boolean) => {
  const next = new Set(pickedKeys.value);
  const on = !next.has(audioKey);
  const from =
    lastPicked == undefined ? -1 : audioKeys.value.indexOf(lastPicked);
  const to = audioKeys.value.indexOf(audioKey);
  if (range && from >= 0) {
    // 範囲は、いつも選ぶ方にそろえる
    for (const key of audioKeys.value.slice(
      Math.min(from, to),
      Math.max(from, to) + 1,
    ))
      next.add(key);
  } else if (on) next.add(audioKey);
  else next.delete(audioKey);
  lastPicked = audioKey;
  picked.value = [...next];
};
const pickAllLines = () => {
  picked.value =
    pickedCount.value === audioKeys.value.length ? [] : [...audioKeys.value];
};
const removePickedLines = async () => {
  const removing = pickedKeys.value;
  const keys = [...removing];
  if (uiLocked.value || keys.length === 0) return;
  const active = activeAudioKey.value;
  // 残る行のうち、いまの行に近いもの（上を先に）へ移る
  const index = active == undefined ? 0 : audioKeys.value.indexOf(active);
  let next =
    active != undefined && !removing.has(active)
      ? active
      : (audioKeys.value.slice(0, index).findLast((k) => !removing.has(k)) ??
        audioKeys.value.slice(index).find((k) => !removing.has(k)));
  let replacement: { audioKey: AudioKey; audioItem: AudioItem } | undefined;
  if (next == undefined) {
    // 全部消すときは、同じ話者の空の行を 1 つ残す
    const baseAudioItem = store.state.audioItems[active ?? keys[0]];
    next = AudioKey(uuid4());
    replacement = {
      audioKey: next,
      audioItem: await store.actions.GENERATE_AUDIO_ITEM({
        voice: baseAudioItem.voice,
        presetKey: baseAudioItem.presetKey,
        baseAudioItem,
      }),
    };
  }
  stopPicking();
  if (replacement == undefined) {
    await store.actions.SET_ACTIVE_AUDIO_KEY({ audioKey: next });
    await store.actions.SET_SELECTED_AUDIO_KEYS({ audioKeys: [next] });
  }
  void store.actions.COMMAND_MULTI_REMOVE_AUDIO_ITEM({
    audioKeys: keys,
    replacement,
  });
  const commandId = store.getters.LAST_COMMAND_IDS.talk;
  Notify.create({
    message: `${keys.length}行を削除しました`,
    color: "toast",
    textColor: "toast-display",
    timeout: 7000,
    actions: [
      {
        label: "元に戻す",
        textColor: "toast-button-display",
        handler: () => {
          // このあとに別の操作をしていたら、そちらを戻してしまうので何もしない
          if (
            !uiLocked.value &&
            store.getters.LAST_COMMAND_IDS.talk === commandId
          )
            void store.actions.UNDO({ editor: "talk" });
        },
      },
    ],
  });
};
// 全部消したときと、それを元に戻したときは、いまの行が無くなるので先頭へ移る。
// 行の表示ができてから移らないと、自動スクロールが行を見つけられない
watch(
  activeAudioKey,
  (audioKey) => {
    const first = audioKeys.value[0];
    if (audioKey == undefined && first != undefined) {
      void store.actions.SET_ACTIVE_AUDIO_KEY({ audioKey: first });
      void store.actions.SET_SELECTED_AUDIO_KEYS({ audioKeys: [first] });
    }
  },
  { flush: "post" },
);

// Pane
const shouldShowPanes = computed<boolean>(
  () => store.getters.SHOULD_SHOW_PANES,
);
// Irodori-TTS is text-conditioned audio and has no VOICEVOX mora/pitch canvas.
// Keep the official editor layout while collapsing that pane.
const shouldShowAudioDetail = computed(() => false);
watch(shouldShowPanes, (val, old) => {
  if (val === old) return;

  if (val) {
    const clamp = (value: number, min: number, max: number) =>
      Math.max(Math.min(value, max), min);

    // 設定ファイルを書き換えれば異常な値が入り得るのですべてclampしておく
    portraitPaneWidth.value = clamp(
      splitterPosition.value.portraitPaneWidth ?? DEFAULT_PORTRAIT_PANE_WIDTH,
      MIN_PORTRAIT_PANE_WIDTH,
      MAX_PORTRAIT_PANE_WIDTH,
    );

    audioInfoPaneWidth.value = clamp(
      splitterPosition.value.audioInfoPaneWidth ??
        DEFAULT_AUDIO_INFO_PANE_WIDTH,
      MIN_AUDIO_INFO_PANE_WIDTH,
      MAX_AUDIO_INFO_PANE_WIDTH,
    );
    audioInfoPaneMinWidth.value = MIN_AUDIO_INFO_PANE_WIDTH;
    audioInfoPaneMaxWidth.value = MAX_AUDIO_INFO_PANE_WIDTH;

    audioDetailPaneMinHeight.value = MIN_AUDIO_DETAIL_PANE_HEIGHT;
    changeAudioDetailPaneMaxHeight(
      resizeObserverRef.value?.$el.parentElement.clientHeight,
    );

    audioDetailPaneHeight.value = clamp(
      splitterPosition.value.audioDetailPaneHeight ??
        MIN_AUDIO_DETAIL_PANE_HEIGHT,
      audioDetailPaneMinHeight.value,
      audioDetailPaneMaxHeight.value,
    );
  } else {
    portraitPaneWidth.value = 0;
    audioInfoPaneWidth.value = 0;
    audioInfoPaneMinWidth.value = 0;
    audioInfoPaneMaxWidth.value = 0;
    audioDetailPaneHeight.value = 0;
    audioDetailPaneMinHeight.value = 0;
    audioDetailPaneMaxHeight.value = 0;
  }
});

// セルをフォーカス
const focusCell = ({
  audioKey,
  focusTarget,
}: {
  audioKey: AudioKey;
  focusTarget?: "root" | "textField";
}) => {
  audioCellRefs[audioKey].focusCell({
    focusTarget: focusTarget ?? "textField",
  });
};

const userOrderedCharacterInfos = computed(
  () => store.state.userCharacterOrder,
);
const audioItems = computed(() => store.state.audioItems);
// 並び替え後、テキスト欄が１つで空欄なら話者を更新
// 経緯 https://github.com/VOICEVOX/voicevox/issues/1229
watch(userOrderedCharacterInfos, (userOrderedCharacterInfos) => {
  if (
    !isCompletedInitialStartup.value ||
    userOrderedCharacterInfos.length < 1
  ) {
    return;
  }

  if (audioKeys.value.length === 1) {
    const first = audioKeys.value[0];
    const audioItem = audioItems.value[first];
    if (audioItem.text.length > 0) {
      return;
    }

    const speakerId = userOrderedCharacterInfos[0];
    const defaultStyleId = store.state.defaultStyleIds.find(
      (styleId) => styleId.speakerUuid === speakerId,
    );
    if (!defaultStyleId || audioItem.voice.speakerId === speakerId) return;

    const voice: Voice = {
      engineId: defaultStyleId.engineId,
      speakerId: defaultStyleId.speakerUuid,
      styleId: defaultStyleId.defaultStyleId,
    };

    // FIXME: UNDOができてしまうのでできれば直したい
    void store.actions.COMMAND_MULTI_CHANGE_VOICE({
      audioKeys: [first],
      voice: voice,
    });
  }
});

// エンジン初期化後の処理
const isCompletedInitialStartup = ref(false);
// TODO: Vueっぽくないので解体する
onetimeWatch(
  () => props.isProjectFileLoaded,
  async (isProjectFileLoaded) => {
    if (isProjectFileLoaded == "waiting" || !props.isEnginesReady)
      return "continue";
    if (!isProjectFileLoaded) {
      // 最初のAudioCellを作成
      // Irodori版では、最後に使った話者があればそれを復元し、未保存の初回起動時だけつくよみちゃんを使う。
      const allTalkVoices = store.getters.GET_ALL_VOICES("talk");
      const lastUsedVoice = resolveLastUsedVoice(
        allTalkVoices,
        (voice) =>
          store.getters.CHARACTER_INFO(voice.engineId, voice.styleId)?.metas
            .speakerName,
      );
      const tsukuyomiVoice =
        import.meta.env.VITE_APP_NAME === "voicevox-irodori"
          ? allTalkVoices.find(
              (voice) =>
                store.state.engineManifests[voice.engineId]?.brandName ===
                  "Irodori-TTS" &&
                store.getters.CHARACTER_INFO(voice.engineId, voice.styleId)
                  ?.metas.speakerName === "つくよみちゃん",
            )
          : undefined;
      const audioItem = await store.actions.GENERATE_AUDIO_ITEM({
        voice: lastUsedVoice ?? tsukuyomiVoice,
      });
      const newAudioKey = await store.actions.REGISTER_AUDIO_ITEM({
        audioItem,
      });
      focusCell({ audioKey: newAudioKey, focusTarget: "textField" });

      // 最初の話者を初期化
      void store.actions.SETUP_SPEAKER({
        audioKeys: [newAudioKey],
        engineId: audioItem.voice.engineId,
        styleId: audioItem.voice.styleId,
      });
    }

    isCompletedInitialStartup.value = true;

    return "unwatch";
  },
  {
    immediate: true,
  },
);

// 代替ポート情報の変更を監視
watch(
  () => [store.state.altPortInfos, store.state.isVuexReady],
  async () => {
    // この watch がエンジンが起動した時 (=> 設定ファイルを読み込む前) に発火して, "今後この通知をしない" を無視するのを防ぐ
    if (!store.state.isVuexReady) return;

    // "今後この通知をしない" を考慮
    if (store.state.confirmedTips.engineStartedOnAltPort) return;

    // 代替ポートをトースト通知する
    for (const engineId of store.state.engineIds) {
      const engineName = store.state.engineInfos[engineId].name;
      const defaultPort = store.state.engineInfos[engineId].defaultPort;
      const altPort = store.state.altPortInfos[engineId];
      if (!altPort) return;

      void store.actions.SHOW_NOTIFY_AND_NOT_SHOW_AGAIN_BUTTON({
        message: `${defaultPort}番ポートが使用中であるため ${engineName} は、${altPort}番ポートで起動しました`,
        icon: "compare_arrows",
        tipName: "engineStartedOnAltPort",
      });
    }
  },
);

// ファイルのドロップ
const fileDropEventCounter = ref(0);
const loadDroppedFile = async (event: {
  dataTransfer: DataTransfer | null;
}) => {
  if (!event.dataTransfer || event.dataTransfer.files.length === 0) return;
  const file = event.dataTransfer.files[0];

  // electronの場合のみファイルパスを取得できる
  const filePath = isElectron
    ? await window.backend.getPathForFile(file)
    : undefined;

  switch (path.extname(file.name)) {
    case ".txt":
      if (filePath) {
        void store.actions.COMMAND_IMPORT_FROM_FILE({ type: "path", filePath });
      } else {
        void store.actions.COMMAND_IMPORT_FROM_FILE({ type: "file", file });
      }
      break;

    case ".vvproj":
      if (filePath) {
        void store.actions.LOAD_PROJECT_FILE({ type: "path", filePath });
      } else {
        void store.actions.LOAD_PROJECT_FILE({ type: "file", file });
      }
      break;

    default:
      void store.actions.SHOW_ALERT_DIALOG({
        title: "対応していないファイルです",
        message:
          "テキストファイル (.txt) とVOICEVOXプロジェクトファイル (.vvproj) に対応しています。",
      });
  }
};

// AudioCellの自動スクロール
const cellsRef = ref<InstanceType<typeof Draggable> | undefined>();
watch(activeAudioKey, (audioKey) => {
  if (audioKey == undefined) return;
  const activeCellElement = audioCellRefs[audioKey].$el;
  const cellsElement = cellsRef.value?.$el;
  if (
    !(activeCellElement instanceof Element) ||
    !(cellsElement instanceof Element)
  )
    throw new Error(
      `invalid element: activeCellElement=${activeCellElement}, cellsElement=${cellsElement}`,
    );
  const activeCellRect = activeCellElement.getBoundingClientRect();
  const cellsRect = cellsElement.getBoundingClientRect();
  const overflowTop = activeCellRect.top <= cellsRect.top;
  const overflowBottom = activeCellRect.bottom >= cellsRect.bottom;
  if (overflowTop || overflowBottom) {
    activeCellElement.scrollIntoView(overflowTop || !overflowBottom);
  }
});

const showAddAudioItemButton = computed(() => {
  return store.state.showAddAudioItemButton;
});

// 台本欄の空きスペースがクリックされたら選択解除
const onAudioCellPaneClick = () => {
  if (store.state.enableMultiSelect && activeAudioKey.value) {
    void store.actions.SET_SELECTED_AUDIO_KEYS({
      audioKeys: [activeAudioKey.value],
    });
  }
};
</script>

<style scoped lang="scss">
@use "@/styles/variables" as vars;
@use "@/styles/colors" as colors;

.q-header {
  height: vars.$toolbar-height;
}

.layout-container {
  min-height: calc(100vh - #{vars.$menubar-height});
}

.q-layout-container > :deep(.absolute-full) {
  right: 0 !important;
  > .scroll {
    width: unset !important;
    overflow: hidden;
  }
}

.main-row-panes {
  flex-grow: 1;
  flex-shrink: 1;
  flex-basis: 0;

  display: flex;

  .q-splitter--horizontal {
    height: calc(
      100vh - #{vars.$menubar-height + vars.$toolbar-height +
        vars.$window-border-width}
    );
  }
}

// :not(#dummy) で優先度を上げ、選択中の背景色より優先されるようにする
.ghost:not(#dummy) {
  background-color: rgba(colors.$display-rgb, 0.15);
}

.audio-cell-pane {
  flex-grow: 1;
  flex-shrink: 1;
  flex-basis: 0;

  display: flex;
  flex-direction: column;
  height: 100%;

  &.is-dragging {
    background-color: rgba(colors.$display-rgb, 0.15);
  }

  .audio-cells {
    overflow-x: hidden;
    overflow-y: scroll;

    flex: 1 1 0;
    min-height: 0;
  }

  .draggable-cursor {
    cursor: grab;
  }

  .line-actions {
    flex: none;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 4px 8px;
    min-height: 56px;
    padding: 6px 26px 6px 12px;
    border-top: 1px solid rgba(colors.$display-rgb, 0.15);
    background: colors.$background;
  }

  .picked-count {
    font-size: 0.85rem;
  }
}

.q-splitter > :deep(.home-splitter) {
  background: colors.$splitter !important;
}
</style>
