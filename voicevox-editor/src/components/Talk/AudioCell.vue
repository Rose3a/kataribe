<template>
  <div
    ref="root"
    class="audio-cell"
    tabindex="-1"
    :class="{
      active: isActiveAudioCell,
      picked: picking && picked,
      // selectedクラスはテストで使われているので残す。
      // TODO: テストをこのクラスに依存しないようにして、このクラスを消す。
      selected: isSelectedAudioCell && isMultiSelectEnabled,
      'selected-highlight':
        isSelectedAudioCell &&
        isMultiSelectEnabled &&
        selectedAudioKeys.length > 1,
    }"
    @keydown.prevent.up="moveUpCell"
    @keydown.prevent.down="moveDownCell"
    @click.self="onRootClick"
  >
    <!-- まとめて削除する行を選ぶ間は、行のどこを押しても印が付く -->
    <template v-if="picking">
      <QIcon
        :name="picked ? 'check_box' : 'check_box_outline_blank'"
        :color="picked ? 'warning' : 'display'"
        size="sm"
        class="pick-mark"
      />
      <button
        type="button"
        class="click-hitbox pick-hitbox"
        role="checkbox"
        :aria-checked="picked"
        :aria-label="`${textLineNumberIndex}行目を選ぶ`"
        :disabled="uiLocked"
        @click="emit('pick', audioKey, $event.shiftKey)"
      />
    </template>
    <!-- 複数選択用のヒットボックス -->
    <!-- テキスト欄の範囲選択との競合を防ぐため、activeの時はCtrlでしか出現しないようにする。 -->
    <div
      v-else-if="
        isMultiSelectEnabled && isActiveAudioCell
          ? isCtrlOrCommandKeyDown
          : isCtrlOrCommandKeyDown || isShiftKeyDown
      "
      class="click-hitbox"
      tabindex="-1"
      @click="onClickWithModifierKey"
    />
    <QIcon
      v-if="isActiveAudioCell"
      name="arrow_right"
      color="primary"
      size="sm"
      class="absolute active-arrow"
    />
    <div
      v-if="showTextLineNumber"
      class="line-number"
      :class="{ active: isActiveAudioCell }"
    >
      {{ textLineNumberIndex }}
    </div>
    <CharacterButton
      v-model:selectedVoice="selectedVoice"
      :characterInfos="userOrderedCharacterInfos"
      :loading="isInitializingSpeaker"
      :showEngineInfo="isMultipleEngine"
      :uiLocked
      @focus="
        if (!isSelectedAudioCell) {
          selectAndSetActiveAudioKey();
        }
      "
    />
    <div
      class="audio-cell-body"
      :data-tutorial-target="isActiveAudioCell ? 'audio-cell-input' : undefined"
      @input="onNativeInput"
    >
      <!--
        input.valueをスクリプトから変更した場合は@changeが発火しないため、
        @blurと@keydown.prevent.enter.exactに分けている
      -->
      <QInput
        ref="textField"
        filled
        dense
        autogrow
        type="textarea"
        rows="1"
        hideBottomSpace
        class="full-width"
        :class="{ 'km-following': followChars.length > 0 }"
        color="primary"
        :disable="uiLocked"
        :error="audioTextBuffer.length >= (irodoriV5 ? 500 : 80)"
        :modelValue="audioTextBuffer"
        :aria-label="`${textLineNumberIndex}行目`"
        @update:modelValue="setAudioTextBuffer"
        @focus="
          clearInputSelection();
          selectAndSetActiveAudioKey();
        "
        @blur="pushAudioTextIfNeeded()"
        @paste="pasteOnAudioCell"
        @keydown.prevent.enter.exact="pushAudioTextIfNeeded"
      >
        <template #error>
          文章が長いと正常に動作しない可能性があります。
          句読点の位置で文章を分割してください。
        </template>
        <template #after>
          <span v-if="showDone" class="km-done q-mr-sm" aria-hidden="true">
            <span class="km-done__circle"></span>
            <i class="km-done__star"></i><i class="km-done__star"></i
            ><i class="km-done__star"></i><i class="km-done__star"></i>
            <svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5" /></svg>
          </span>
          <div
            v-if="showAudioLength && audioDuration != undefined"
            class="q-mr-sm audio-length"
          >
            {{ audioDuration.toFixed(2) }}s
          </div>
          <QBtn
            v-if="enableDeleteButton && !picking"
            round
            flat
            icon="delete_outline"
            size="0.8rem"
            :disable="uiLocked"
            :aria-label="`${textLineNumberIndex}行目を削除`"
            @click="removeCell"
          />
        </template>
        <ContextMenu
          ref="contextMenu"
          :header="contextMenuHeader"
          :menudata="contextMenudata"
          @beforeShow="
            startContextMenuOperation();
            readyForContextMenu();
          "
          @beforeHide="endContextMenuOperation()"
        />
      </QInput>
      <!-- 自動リテイク・複数シードテイクバー（入力欄の直下に 1 行で収める） -->
      <div
        v-if="showTakeBar && takeGroup"
        class="audio-take-bar"
        data-testid="audio-take-bar"
        @click.stop
        @keydown.stop
      >
        <div
          v-for="(take, idx) in takeGroup.takes"
          :key="take.id"
          class="audio-take-chip"
          :class="{
            'is-selected': take.id === takeGroup.selectedTakeId,
            'is-playing': isTakePlaying(take.id),
          }"
          :data-testid="`audio-take-chip-${idx + 1}`"
        >
          <button
            type="button"
            class="audio-take-play"
            :aria-label="`テイク ${idx + 1} を${isTakePlaying(take.id) ? '停止' : '試聴'}`"
            :title="`テイク ${idx + 1}（シード ${take.seed}）を試聴（採用は変わりません）`"
            @click="playTake(take.id)"
          >
            <QIcon
              :name="isTakePlaying(take.id) ? 'stop' : 'play_arrow'"
              size="14px"
            />
            <span class="audio-take-index">{{ idx + 1 }}</span>
            <span v-if="take.durationSec != undefined" class="audio-take-sec">
              {{ take.durationSec.toFixed(1) }}s
            </span>
          </button>
          <button
            type="button"
            class="audio-take-adopt"
            :class="{ 'is-selected': take.id === takeGroup.selectedTakeId }"
            :aria-label="`テイク ${idx + 1} を採用`"
            :aria-pressed="take.id === takeGroup.selectedTakeId"
            :title="
              take.id === takeGroup.selectedTakeId
                ? `採用中（シード ${take.seed}・続き生成と書き出しに使用）`
                : `テイク ${idx + 1}（シード ${take.seed}）を採用して続き生成・書き出しに使う`
            "
            @click="adoptTake(take.id)"
          >
            <QIcon
              :name="
                take.id === takeGroup.selectedTakeId ? 'star' : 'star_border'
              "
              size="13px"
            />
          </button>
        </div>
        <span
          v-if="takeGroup.generatingRetakes"
          class="audio-take-status"
          aria-live="polite"
        >
          <span class="audio-take-spinner" aria-hidden="true" />
          生成中 {{ takeGroup.takes.length }}/{{ takeGroup.targetCount }}
        </span>
        <button
          v-else-if="canAppendTake"
          type="button"
          class="audio-take-add"
          data-testid="audio-take-add"
          :disabled="uiLocked"
          aria-label="別シードのテイクを1つ追加生成"
          :title="`別シードで追加生成（最大 ${IRODORI_MAX_AUTO_RETAKE_COUNT} テイク）`"
          @click="appendTake"
        >
          <QIcon name="add" size="14px" />
        </button>
        <span
          v-if="isTakeContextStale"
          class="audio-take-stale"
          data-testid="audio-take-stale"
          title="前のセリフの採用テイクが変更されました。次にこの行を再生すると最新の前の行から作り直します。"
        >
          <QIcon name="sync" size="12px" />
          前の行が変更
        </span>
      </div>
    </div>
    <!-- 再生中のセリフを文字ごとに追う（入力欄の文字の上に重ねる） -->
    <p
      v-if="followChars.length > 0"
      class="km-follow"
      :style="followBox"
      aria-hidden="true"
    >
      <span
        v-for="(item, i) in followChars"
        :key="i"
        class="km-follow__ch"
        :class="{
          'is-read': item.spoken && i < followRead,
          'is-current': item.spoken && i === followCurrent,
        }"
        >{{ item.char }}</span
      >
    </p>
  </div>
</template>

<script setup lang="ts">
import { computed, watch, ref, nextTick, onBeforeUnmount } from "vue";
import { QInput } from "quasar";
import CharacterButton from "@/components/CharacterButton.vue";
import type { MenuItemData } from "@/components/Menu/type";
import { emojiAnnotationGroups } from "@/domain/emojiAnnotations";
import {
  clampAutoRetakeCount,
  IRODORI_MAX_AUTO_RETAKE_COUNT,
  irodoriV5,
  openIrodoriInspectDialog,
} from "@/domain/irodori";
import {
  applyV5BracketTag,
  applyV5ScopedWrap,
  splitTextForPaste,
  type V5BracketTagKind,
  V5_BRACKET_TAG_GROUPS,
  V5_SCOPED_PRESETS,
  V5_SCOPED_TAGS,
} from "@/domain/v5InlineTags";
import ContextMenu from "@/components/Menu/ContextMenu/Container.vue";
import { useStore } from "@/store";
import type { AudioKey, Voice } from "@/type/preload";
import { clearLineTextDraft, setLineTextDraft } from "@/helpers/lineTextDraft";
import { SelectionHelperForQInput } from "@/helpers/SelectionHelperForQInput";
import { isOnCommandOrCtrlKeyDown } from "@/store/utility";
import {
  useShiftKey,
  useCommandOrControlKey,
} from "@/composables/useModifierKey";
import { getDefaultStyle } from "@/domain/talk";
import {
  calculateAudioLength,
  currentPreviousLineContextId,
} from "@/store/audioGenerate";
import {
  audioTakeGroups,
  isTakeGroupStaleForContext,
  playingTakeState,
} from "@/store/audioTakes";
import { getAudioDurationSeconds, getPlaybackBlob } from "@/store/audioPlayer";
import {
  engineEndpoint,
  getAsrTimelineCached,
} from "@/helpers/asrTimelineCache";
import {
  charTimesFromAnchors,
  estimateCharTimes,
  type CharTime,
} from "@/helpers/textFollow";

const props = defineProps<{
  audioKey: AudioKey;
  /** まとめて削除する行を選んでいる間か。 */
  picking?: boolean;
  picked?: boolean;
}>();

const emit = defineEmits<{
  // focusTarget：
  //   textField: テキストフィールドにフォーカス。複数選択が解除される。特別な理由がない限りはこちらを使う。
  //   root: AudioCell自体にフォーカス。こちらは複数選択を解除しない。
  (
    e: "focusCell",
    payload: { audioKey: AudioKey; focusTarget?: "textField" | "root" },
  ): void;
  (e: "pick", audioKey: AudioKey, range: boolean): void;
}>();

defineExpose({
  audioKey: computed(() => props.audioKey),
  focusCell: ({
    focusTarget: baseFocusTarget,
  }: {
    focusTarget?: "textField" | "root";
  }) => {
    const focusTarget = baseFocusTarget ?? "textField";
    if (focusTarget === "textField") {
      textField.value?.focus();
    } else {
      root.value?.focus();
    }
  },
  removeCell: () => {
    void removeCell();
  },
  /** index番目のキャラクターを選ぶ */
  selectCharacterAt: (index: number) => {
    selectCharacterAt(index);
  },
  /** 未確定のテキスト入力を保存してから音声生成に渡せるようにする。 */
  commitText: () => pushAudioTextIfNeeded(),
});

const store = useStore();
const userOrderedCharacterInfos = computed(() => {
  const infos = store.getters.USER_ORDERED_CHARACTER_INFOS("talk");
  if (infos == undefined)
    throw new Error("USER_ORDERED_CHARACTER_INFOS == undefined");
  return infos;
});
const isInitializingSpeaker = computed(() =>
  store.state.audioKeysWithInitializingSpeaker.includes(props.audioKey),
);
const audioItem = computed(() => store.state.audioItems[props.audioKey]);

// ---- kataribe の UI 演出（styles/kataribe-motion.css） ----

// 生成中：波形の棒と、セリフ欄に走る光
const nowGenerating = computed(
  () => store.state.audioStates[props.audioKey]?.nowGenerating ?? false,
);
// 生成できた：チェックを一度だけ出す
const showDone = ref(false);
let doneTimer: number | undefined;
watch(nowGenerating, (now, before) => {
  if (!before || now) return;
  window.clearTimeout(doneTimer);
  showDone.value = false;
  void nextTick(() => {
    showDone.value = true;
    doneTimer = window.setTimeout(() => (showDone.value = false), 1800);
  });
});

// 再生中：セリフを文字ごとに追う（設定でオン）。時刻は口パクと同じ /irodori/timeline を
// 音声ごとにキャッシュして使い（生成時に先読み済み）、届くまでは文字数からの推定で動かす
const showPlaybackTextFollow = computed(
  () => store.state.showPlaybackTextFollow,
);
const isPlayingThisCell = computed(
  () => store.state.nowPlayingAudioKey === props.audioKey,
);
const followChars = ref<CharTime[]>([]);
/** 発話の始まりを過ぎた文字の数（これより前の文字を濃くする） */
const followRead = ref(0);
/** いま話している文字の番号（間の無音では -1） */
const followCurrent = ref(-1);
const followBox = ref<Record<string, string>>({});
let followFrame = 0;
let followRequest = 0;

/** 入力欄の文字の位置と書体に、重ねる層を合わせる */
function measureFollowBox(): boolean {
  const native = (
    textField.value?.$el as HTMLElement | undefined
  )?.querySelector("textarea");
  if (native == undefined || root.value == undefined) return false;
  const field = native.getBoundingClientRect();
  const cell = root.value.getBoundingClientRect();
  const style = getComputedStyle(native);
  followBox.value = {
    left: `${field.left - cell.left}px`,
    top: `${field.top - cell.top}px`,
    width: `${field.width}px`,
    height: `${field.height}px`,
    fontFamily: style.fontFamily,
    fontSize: style.fontSize,
    fontWeight: style.fontWeight,
    lineHeight: style.lineHeight,
    letterSpacing: style.letterSpacing,
    padding: style.padding,
  };
  return true;
}

/**
 * 再生位置から「読み終えた文字数」と「いま話している文字」を求め、変わったときだけ表示を更新する。
 * 毎フレームするのは二分探索だけで、DOM に触るのは文字が変わったとき（1 秒に十数回）だけ。
 */
function tickFollow() {
  const chars = followChars.value;
  const now = store.getters.ACTIVE_AUDIO_ELEM_CURRENT_TIME_GETTER() ?? 0;
  let low = 0;
  let high = chars.length;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (chars[mid].t <= now) low = mid + 1;
    else high = mid;
  }
  const last = chars[low - 1];
  const current = last != undefined && now < last.t + last.d ? low - 1 : -1;
  if (followRead.value !== low) followRead.value = low;
  if (followCurrent.value !== current) followCurrent.value = current;
  followFrame = requestAnimationFrame(tickFollow);
}

async function fetchFollowTimeline(text: string): Promise<CharTime[] | null> {
  const blob = getPlaybackBlob();
  const engineId = audioItem.value?.voice.engineId;
  if (blob == undefined || engineId == undefined) return null;
  const endpoint = engineEndpoint(store.state, engineId);
  if (endpoint == undefined) return null;
  const response = await getAsrTimelineCached(endpoint, text, blob);
  return response?.anchors
    ? charTimesFromAnchors(text, response.anchors)
    : null;
}

watch(
  // 生成しながら鳴らすときは、音声の全体が揃った所で測り直す
  [
    isPlayingThisCell,
    showPlaybackTextFollow,
    () => (isPlayingThisCell.value ? getPlaybackBlob() : undefined),
  ],
  async ([playing, enabled]) => {
    const request = ++followRequest;
    cancelAnimationFrame(followFrame);
    followChars.value = [];
    followRead.value = 0;
    followCurrent.value = -1;
    if (!playing || !enabled) return;
    const text = audioItem.value?.text ?? "";
    if (text === "" || !measureFollowBox()) return;
    tickFollow();
    const measured = fetchFollowTimeline(text);
    // 先読み済み・2 回目以降なら実測がすぐ返るので、そのまま使う
    const early = await Promise.race([
      measured,
      new Promise<null>((resolve) => setTimeout(() => resolve(null), 0)),
    ]);
    if (request !== followRequest) return;
    if (early != null && early.length > 0) {
      followChars.value = early;
      return;
    }
    // まだ無ければ推定で始めて、実測が届いたら差し替える（音声の長さはデコード後に分かる）
    for (let i = 0; i < 20 && getAudioDurationSeconds() <= 0; i++) {
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    if (request !== followRequest) return;
    followChars.value = estimateCharTimes(text, getAudioDurationSeconds());
    const chars = await measured;
    if (request !== followRequest || chars == null || chars.length === 0)
      return;
    followChars.value = chars;
  },
);

onBeforeUnmount(() => {
  ++followRequest;
  cancelAnimationFrame(followFrame);
  window.clearTimeout(doneTimer);
});

const uiLocked = computed(() => store.getters.UI_LOCKED);

const isMultiSelectEnabled = computed(() => store.state.enableMultiSelect);

const selectAndSetActiveAudioKey = () => {
  void store.actions.SET_ACTIVE_AUDIO_KEY({ audioKey: props.audioKey });
  void store.actions.SET_SELECTED_AUDIO_KEYS({
    audioKeys: [props.audioKey],
  });
};

const onRootClick = () => {
  if (uiLocked.value) return;

  selectAndSetActiveAudioKey();
};

const isShiftKeyDown = useShiftKey();
const isCtrlOrCommandKeyDown = useCommandOrControlKey();

// 複数選択：Ctrl（Cmd）またはShiftキーが押されている時のクリック処理
const onClickWithModifierKey = (event: MouseEvent) => {
  if (uiLocked.value) return;
  const currentActiveAudioKey = store.getters.ACTIVE_AUDIO_KEY;
  const currentSelectedAudioKeys = store.getters.SELECTED_AUDIO_KEYS;
  let newActiveAudioKey: AudioKey | undefined = currentActiveAudioKey;
  let newSelectedAudioKeys: AudioKey[] = [...currentSelectedAudioKeys];
  if (event.shiftKey) {
    if (currentActiveAudioKey) {
      const currentAudioIndex = store.state.audioKeys.indexOf(
        currentActiveAudioKey,
      );
      const clickedAudioIndex = store.state.audioKeys.indexOf(props.audioKey);
      const minIndex = Math.min(currentAudioIndex, clickedAudioIndex);
      const maxIndex = Math.max(currentAudioIndex, clickedAudioIndex);
      const audioKeysBetween = store.state.audioKeys.slice(
        minIndex,
        maxIndex + 1,
      );
      newActiveAudioKey = props.audioKey;
      newSelectedAudioKeys = [...currentSelectedAudioKeys, ...audioKeysBetween];
    }
  } else if (isOnCommandOrCtrlKeyDown(event)) {
    // Ctrlキーを押しながらクリックしたとき：
    //   activeなAudioCellなら：
    //     selectedが複数ある場合はactiveを次のselectedに移動し、selectedから除外する。
    //     selectedが1つの場合はなにもしない。
    //   選択していないAudioCellならactiveを移動し、以前の選択をselectedに追加する。
    //   選択しているAudioCellならselectedから除外する。activeは変更しない。
    if (props.audioKey === currentActiveAudioKey) {
      if (currentSelectedAudioKeys.length > 1) {
        const currentAudioIndex = currentSelectedAudioKeys.indexOf(
          currentActiveAudioKey,
        );
        newActiveAudioKey =
          currentSelectedAudioKeys[
            (currentAudioIndex + 1) % currentSelectedAudioKeys.length
          ];
        newSelectedAudioKeys = currentSelectedAudioKeys.filter(
          (audioKey) => audioKey !== props.audioKey,
        );
      }
    } else if (currentSelectedAudioKeys.includes(props.audioKey)) {
      newActiveAudioKey = currentActiveAudioKey;
      newSelectedAudioKeys = currentSelectedAudioKeys.filter(
        (audioKey) => audioKey !== props.audioKey,
      );
    } else {
      newActiveAudioKey = props.audioKey;
      newSelectedAudioKeys = [...currentSelectedAudioKeys, props.audioKey];
    }
  }
  void store.actions.SET_ACTIVE_AUDIO_KEY({ audioKey: newActiveAudioKey });
  void store.actions.SET_SELECTED_AUDIO_KEYS({
    audioKeys: newSelectedAudioKeys,
  });
};

const selectedVoice = computed<Voice | undefined>({
  get() {
    const { engineId, styleId } = audioItem.value.voice;

    if (
      !store.state.engineIds.some((storeEngineId) => storeEngineId === engineId)
    )
      return undefined;

    const speakerInfo =
      userOrderedCharacterInfos.value != undefined
        ? store.getters.CHARACTER_INFO(engineId, styleId)
        : undefined;

    if (speakerInfo == undefined) return undefined;
    return { engineId, speakerId: speakerInfo.metas.speakerUuid, styleId };
  },
  set(voice: Voice | undefined) {
    if (voice == undefined) return;
    void store.actions.COMMAND_MULTI_CHANGE_VOICE({
      audioKeys: isMultiSelectEnabled.value
        ? store.getters.SELECTED_AUDIO_KEYS
        : [props.audioKey],
      voice,
    });
  },
});

const isActiveAudioCell = computed(
  () => props.audioKey === store.getters.ACTIVE_AUDIO_KEY,
);
const selectedAudioKeys = computed(() => store.getters.SELECTED_AUDIO_KEYS);
const isSelectedAudioCell = computed(() =>
  selectedAudioKeys.value.includes(props.audioKey),
);

const audioTextBuffer = ref(audioItem.value.text);
const isChangeFlag = ref(false);
const setAudioTextBuffer = (text: string | number | null) => {
  if (typeof text !== "string") throw new Error("typeof text !== 'string'");
  audioTextBuffer.value = text;
  isChangeFlag.value = true;
  shareTextDraft(text);
};

// 打っている文字を、確定する前から右の欄の再生ボタンなどに知らせる
const shareTextDraft = (text: string) => {
  setLineTextDraft(props.audioKey, {
    text,
    commit: () => pushAudioTextIfNeeded(),
  });
};
// QInputは日本語の変換中は update:modelValue を出さないので、変換中の文字はここで拾う
const onNativeInput = (event: Event) => {
  if (event.target instanceof HTMLTextAreaElement) {
    shareTextDraft(event.target.value);
  }
};
onBeforeUnmount(() => clearLineTextDraft(props.audioKey));

watch(
  // `audioItem` becomes undefined just before the component is unmounted.
  () => audioItem.value?.text,
  (newText) => {
    if (!isChangeFlag.value && newText != undefined) {
      audioTextBuffer.value = newText;
    }
  },
);

const showAudioLength = computed(() => store.state.showAudioLength);

const audioDuration = computed(() => {
  if (!audioItem.value?.query) return undefined;
  const engineId = audioItem.value.voice.engineId;
  const supportedFeatures =
    store.state.engineManifests[engineId]?.supportedFeatures;
  if (!supportedFeatures?.adjustPhonemeLength) return undefined;

  return calculateAudioLength(audioItem.value.query);
});

// 確定の途中にもう一度呼ばれたら、先の確定が終わるまで待つ（欄を離れた直後の再生など）
let committing: Promise<void> = Promise.resolve();
const pushAudioTextIfNeeded = async (event?: KeyboardEvent) => {
  if (event && event.isComposing) return;
  if (!willRemove.value && isChangeFlag.value && !willFocusOrBlur.value) {
    isChangeFlag.value = false;
    const text = audioTextBuffer.value;
    const commit = committing.then(() =>
      store.actions.COMMAND_CHANGE_AUDIO_TEXT({
        audioKey: props.audioKey,
        text,
      }),
    );
    // 一度失敗しても、次の確定は止めない
    committing = commit.catch(() => undefined);
    await commit;
  }
  await committing;
  if (!isChangeFlag.value) clearLineTextDraft(props.audioKey);
};

// バグ修正用
// see https://github.com/VOICEVOX/voicevox/pull/1364#issuecomment-1620594931
const clearInputSelection = () => {
  if (!willFocusOrBlur.value) {
    textFieldSelection.toEmpty();
  }
};

// コピペしたときに句点と改行で区切る
const textSplitType = computed(() => store.state.splitTextWhenPaste);
const pasteOnAudioCell = async (event: ClipboardEvent) => {
  event.preventDefault();
  void paste({ text: event.clipboardData?.getData("text/plain") });
};
/**
 * 貼り付け。
 * ブラウザ版を考えるとClipboard APIをなるべく回避したいため、積極的に`options.text`を指定してください。
 */
const paste = async (options?: { text?: string }) => {
  const text = options ? options.text : await navigator.clipboard.readText();
  if (text == undefined) return;

  // 複数行貼り付けできるか試す
  let pasteText = text;
  if (textSplitType.value !== "OFF") {
    const texts = splitTextForPaste(text, textSplitType.value);

    if (texts.length >= 2 && texts.some((line) => line !== "")) {
      await putMultilineText(texts);
      return;
    }
    if (texts.length === 1 && texts[0] !== text && /[\r\n]/.test(text)) {
      pasteText = texts[0];
    }
  }

  const beforeLength = audioTextBuffer.value.length;
  const end = textFieldSelection.selectionEnd ?? 0;
  setAudioTextBuffer(textFieldSelection.getReplacedStringTo(pasteText));
  await nextTick();
  // 自動的に削除される改行などの文字数を念のため考慮している
  textFieldSelection.setCursorPosition(
    end + audioTextBuffer.value.length - beforeLength,
  );
};
const putMultilineText = async (texts: string[]) => {
  const replaceCurrentCell =
    audioTextBuffer.value === "" ||
    (textFieldSelection.selectionStart === 0 &&
      textFieldSelection.selectionEnd === audioTextBuffer.value.length);

  // フォーカスを外して編集中のテキスト内容を確定させる
  if (
    document.activeElement instanceof HTMLInputElement ||
    document.activeElement instanceof HTMLTextAreaElement
  ) {
    document.activeElement.blur();
  }

  const prevAudioKey = props.audioKey;
  if (replaceCurrentCell) {
    const text = texts.shift();
    if (text == undefined) throw new Error("予期せぬタイプエラーです。");
    setAudioTextBuffer(text);
    await pushAudioTextIfNeeded();
  }

  if (texts.length === 0) return;

  const audioKeys = await store.actions.COMMAND_PUT_TEXTS({
    texts,
    voice: audioItem.value.voice,
    prevAudioKey,
  });
  if (audioKeys.length > 0) {
    emit("focusCell", {
      audioKey: audioKeys[audioKeys.length - 1],
    });
  }
};

// 行番号を表示するかどうか
const showTextLineNumber = computed(() => store.state.showTextLineNumber);
// 行番号
const textLineNumberIndex = computed(
  () => audioKeys.value.indexOf(props.audioKey) + 1,
);
// 行番号の幅: 2桁はデフォで入るように, 3桁以上は1remずつ広げる
const textLineNumberWidth = computed(() => {
  const indexDigits = String(audioKeys.value.length).length;
  if (indexDigits <= 2) return "1.5rem";
  return `${indexDigits - 0.5}rem`;
});

// 上下に移動
const audioKeys = computed(() => store.state.audioKeys);
const moveCell = (offset: number) => (e?: KeyboardEvent) => {
  if (e && e.isComposing) return;
  const index = audioKeys.value.indexOf(props.audioKey) + offset;
  if (index >= 0 && index < audioKeys.value.length) {
    if (isMultiSelectEnabled.value && e?.shiftKey) {
      emit("focusCell", {
        audioKey: audioKeys.value[index],
        focusTarget: "root",
      });
      void store.actions.SET_SELECTED_AUDIO_KEYS({
        audioKeys: [...selectedAudioKeys.value, audioKeys.value[index]],
      });
      void store.actions.SET_ACTIVE_AUDIO_KEY({
        audioKey: audioKeys.value[index],
      });
    } else {
      emit("focusCell", {
        audioKey: audioKeys.value[index],
        focusTarget: "textField",
      });
    }
  }
};
const moveUpCell = moveCell(-1);
const moveDownCell = moveCell(1);

// 消去
const willRemove = ref(false);
const removeCell = async () => {
  let audioKeysToDelete: AudioKey[];
  if (
    isMultiSelectEnabled.value &&
    store.getters.SELECTED_AUDIO_KEYS.includes(props.audioKey)
  ) {
    audioKeysToDelete = store.getters.SELECTED_AUDIO_KEYS;
  } else {
    audioKeysToDelete = [props.audioKey];
  }
  // 全て消える場合はなにもしない
  if (audioKeys.value.length > audioKeysToDelete.length) {
    // フォーカスを外したりREMOVEしたりすると、
    // テキストフィールドのchangeイベントが非同期に飛んでundefinedエラーになる
    // エラー防止のためにまずwillRemoveフラグを建てる
    willRemove.value = true;

    if (audioKeysToDelete.includes(props.audioKey)) {
      // 選択するAudioKeyを決定する。
      // - 削除ボタンが押されたAudioCellから開始
      // - 残るAudioCellを上方向に探す
      // - 上方向になかったら下方向に探す
      // - なかったらエラー（Unreachable）
      const startIndex = audioKeys.value.indexOf(props.audioKey);
      let willNextFocusIndex = -1;
      for (let i = startIndex; i >= 0; i--) {
        if (!audioKeysToDelete.includes(audioKeys.value[i])) {
          willNextFocusIndex = i;
          break;
        }
      }
      if (willNextFocusIndex === -1) {
        for (let i = startIndex; i < audioKeys.value.length; i++) {
          if (!audioKeysToDelete.includes(audioKeys.value[i])) {
            willNextFocusIndex = i;
            break;
          }
        }
      }
      if (willNextFocusIndex === -1) {
        throw new Error(
          "次に選択するaudioKeyが見付かりませんでした（unreachable）",
        );
      }
      emit("focusCell", {
        audioKey: audioKeys.value[willNextFocusIndex],
      });
    }

    void store.actions.COMMAND_MULTI_REMOVE_AUDIO_ITEM({
      audioKeys: audioKeysToDelete,
    });
  }
};

// N番目のキャラクターを選ぶ
const selectCharacterAt = (index: number) => {
  if (userOrderedCharacterInfos.value.length < index + 1) {
    return;
  }
  const speakerUuid = userOrderedCharacterInfos.value[index].metas.speakerUuid;
  const style = getDefaultStyle(
    speakerUuid,
    userOrderedCharacterInfos.value,
    store.state.defaultStyleIds,
  );
  const voice = {
    engineId: style.engineId,
    speakerId: speakerUuid,
    styleId: style.styleId,
  };
  void store.actions.COMMAND_MULTI_CHANGE_VOICE({
    audioKeys: isMultiSelectEnabled.value
      ? store.getters.SELECTED_AUDIO_KEYS
      : [props.audioKey],
    voice,
  });
};

// 削除ボタンの有効／無効判定
const enableDeleteButton = computed(() => {
  return (
    store.state.audioKeys.length >
    (isMultiSelectEnabled.value ? store.getters.SELECTED_AUDIO_KEYS.length : 1)
  );
});

// テキスト編集エリアの右クリック
const contextMenu = ref<InstanceType<typeof ContextMenu>>();

// FIXME: 可能なら`isRangeSelected`と`contextMenuHeader`をcomputedに
const isRangeSelected = ref(false);
const contextMenuHeader = ref<string | undefined>("");
// メニュー操作中のフォーカス移動に影響されないよう、挿入位置を保存する。
let emojiInsertionPosition = 0;
let tagSelectionStart = 0;
let tagSelectionEnd = 0;
const insertEmojiAnnotation = async (emoji: string) => {
  if (store.getters.UI_LOCKED) return;
  const start = emojiInsertionPosition;
  setAudioTextBuffer(
    audioTextBuffer.value.slice(0, start) +
      emoji +
      audioTextBuffer.value.slice(start),
  );
  emojiInsertionPosition = start + emoji.length;
  tagSelectionStart = emojiInsertionPosition;
  tagSelectionEnd = emojiInsertionPosition;
  await nextTick();
  textFieldSelection.setCursorPosition(emojiInsertionPosition);
};
const insertV5BracketTag = async (tag: string, kind: V5BracketTagKind) => {
  if (store.getters.UI_LOCKED) return;
  const { text, cursor } = applyV5BracketTag(
    audioTextBuffer.value,
    emojiInsertionPosition,
    tag,
    kind,
  );
  setAudioTextBuffer(text);
  emojiInsertionPosition = cursor;
  tagSelectionStart = cursor;
  tagSelectionEnd = cursor;
  await nextTick();
  textFieldSelection.setCursorPosition(cursor);
};
const insertV5ScopedTag = async (open: string, close: string) => {
  if (store.getters.UI_LOCKED) return;
  const { text, cursor } = applyV5ScopedWrap(
    audioTextBuffer.value,
    tagSelectionStart,
    tagSelectionEnd,
    open,
    close,
  );
  setAudioTextBuffer(text);
  emojiInsertionPosition = cursor;
  tagSelectionStart = cursor;
  tagSelectionEnd = cursor;
  await nextTick();
  textFieldSelection.setCursorPosition(cursor);
};
const baseContextMenuActions = ref<MenuItemData[]>([
  // NOTE: audioTextBuffer.value の変更が nativeEl.value に反映されるのはnextTick。
  {
    type: "button",
    label: "切り取り",
    onClick: async () => {
      contextMenu.value?.hide();
      if (textFieldSelection.isEmpty) return;

      const text = textFieldSelection.getAsString();
      const start = textFieldSelection.selectionStart;
      setAudioTextBuffer(textFieldSelection.getReplacedStringTo(""));
      await nextTick();
      void navigator.clipboard.writeText(text);
      textFieldSelection.setCursorPosition(start);
    },
    disableWhenUiLocked: true,
  },
  {
    type: "button",
    label: "コピー",
    onClick: () => {
      contextMenu.value?.hide();
      if (textFieldSelection.isEmpty) return;

      void navigator.clipboard.writeText(textFieldSelection.getAsString());
    },
    disableWhenUiLocked: true,
  },
  {
    type: "button",
    label: "貼り付け",
    onClick: async () => {
      contextMenu.value?.hide();
      void paste();
    },
    disableWhenUiLocked: true,
  },
  { type: "separator" },
  {
    type: "button",
    label: "全選択",
    onClick: async () => {
      contextMenu.value?.hide();
      textField.value?.select();
    },
    disableWhenUiLocked: true,
  },
]);
const v5TagMenuItems: MenuItemData[] = [
  {
    type: "root",
    label: "演技タグ（[...] 組み合わせ可）",
    disableWhenUiLocked: true,
    subMenu: V5_BRACKET_TAG_GROUPS.map((group) => ({
      type: "root",
      label: group.label,
      disableWhenUiLocked: true,
      subMenu: group.items.map(({ tag, label, kind }) => ({
        type: "button",
        label: `${tag} ${label}`,
        keepOpenOnClick: true,
        disableWhenUiLocked: true,
        onClick: () => {
          void insertV5BracketTag(tag, kind);
        },
      })),
    })),
  },
  {
    type: "root",
    label: "スコープタグ（選択範囲・行全体を囲む）",
    disableWhenUiLocked: true,
    subMenu: [
      ...V5_SCOPED_TAGS.map(({ name, label }) => ({
        type: "button" as const,
        label: `<${name}> ${label}`,
        disableWhenUiLocked: true,
        onClick: () => {
          contextMenu.value?.hide();
          void insertV5ScopedTag(`<${name}>`, `</${name}>`);
        },
      })),
      { type: "separator" as const },
      {
        type: "root" as const,
        label: "定番セット（スコープ＋演技）",
        disableWhenUiLocked: true,
        subMenu: V5_SCOPED_PRESETS.map(({ open, close, label }) => ({
          type: "button" as const,
          label,
          disableWhenUiLocked: true,
          onClick: () => {
            contextMenu.value?.hide();
            void insertV5ScopedTag(open, close);
          },
        })),
      },
    ],
  },
];
const emojiMenuItem: MenuItemData = {
  type: "root",
  label: "感情・話し方の絵文字",
  disableWhenUiLocked: true,
  subMenu: emojiAnnotationGroups.map((group) => ({
    type: "root",
    label: group.label,
    disableWhenUiLocked: true,
    subMenu: group.items.map(({ emoji, label }) => ({
      type: "button",
      label: emoji + " " + label,
      keepOpenOnClick: true,
      disableWhenUiLocked: true,
      onClick: () => {
        void insertEmojiAnnotation(emoji);
      },
    })),
  })),
};
const contextMenudata = computed<MenuItemData[]>(() => [
  ...(irodoriV5.value ? v5TagMenuItems : [emojiMenuItem]),
  { type: "separator" },
  ...baseContextMenuActions.value,
  { type: "separator" },
  {
    type: "button",
    label: "速度検証・語彙確認...",
    disableWhenUiLocked: false,
    onClick: () => {
      contextMenu.value?.hide();
      void pushAudioTextIfNeeded();
      openIrodoriInspectDialog(props.audioKey);
    },
  },
]);
/**
 * コンテキストメニューの開閉によりFocusやBlurが発生する可能性のある間は`true`。
 */
// no-focus を付けた場合と付けてない場合でタイミングが異なるため、両方に対応。
const willFocusOrBlur = ref(false);
const startContextMenuOperation = () => {
  willFocusOrBlur.value = true;
};
const readyForContextMenu = () => {
  emojiInsertionPosition =
    textFieldSelection.selectionStart ?? audioTextBuffer.value.length;
  tagSelectionStart =
    textFieldSelection.selectionStart ?? audioTextBuffer.value.length;
  tagSelectionEnd = textFieldSelection.selectionEnd ?? tagSelectionStart;
  const getMenuItemButton = (label: string) => {
    const item = baseContextMenuActions.value.find(
      (item) => item.label === label,
    );
    if (item?.type !== "button")
      throw new Error("コンテキストメニューアイテムの取得に失敗しました。");
    return item;
  };

  const MAX_HEADER_LENGTH = 15;
  const SHORTED_HEADER_FRAGMENT_LENGTH = 5;

  // 選択範囲のテキスト
  const selectionText = textFieldSelection.getAsString();
  if (selectionText.length > MAX_HEADER_LENGTH) {
    // 長すぎる場合適度な長さで省略
    contextMenuHeader.value =
      selectionText.length <= MAX_HEADER_LENGTH
        ? selectionText
        : `${selectionText.substring(
            0,
            SHORTED_HEADER_FRAGMENT_LENGTH,
          )} ... ${selectionText.substring(
            selectionText.length - SHORTED_HEADER_FRAGMENT_LENGTH,
          )}`;
  } else {
    contextMenuHeader.value = selectionText;
  }

  if (textFieldSelection.isEmpty) {
    isRangeSelected.value = false;
    getMenuItemButton("切り取り").disabled = true;
    getMenuItemButton("コピー").disabled = true;
  } else {
    isRangeSelected.value = true;
    getMenuItemButton("切り取り").disabled = false;
    getMenuItemButton("コピー").disabled = false;
  }
};
const endContextMenuOperation = async () => {
  await nextTick();
  willFocusOrBlur.value = false;
};

const root = ref<HTMLElement>();

// テキスト欄
const textField = ref<QInput>();
const textFieldSelection = new SelectionHelperForQInput(textField);

// 複数エンジン
const isMultipleEngine = computed(() => store.state.engineIds.length > 1);

// ---- 自動リテイク（複数シードテイクバー） ----
const autoRetakeCount = computed(() =>
  clampAutoRetakeCount(store.state.irodoriAutoRetakeCount),
);
const takeGroup = computed(() => audioTakeGroups[props.audioKey]);
const showTakeBar = computed(() => {
  const group = takeGroup.value;
  if (group == undefined) return false;
  return (
    group.takes.length >= 2 ||
    group.generatingRetakes ||
    (group.takes.length >= 1 && autoRetakeCount.value >= 2)
  );
});
const canAppendTake = computed(() => {
  const group = takeGroup.value;
  if (group == undefined) return false;
  return (
    !group.generatingRetakes &&
    group.takes.length < IRODORI_MAX_AUTO_RETAKE_COUNT
  );
});
const isTakeContextStale = computed(() =>
  takeGroup.value?.contextId == undefined
    ? false
    : isTakeGroupStaleForContext(
        takeGroup.value,
        currentPreviousLineContextId(store.state, props.audioKey),
      ),
);
const isTakePlaying = (takeId: string) =>
  playingTakeState.value?.audioKey === props.audioKey &&
  playingTakeState.value.takeId === takeId;

const playTake = (takeId: string) => {
  void store.actions.PLAY_AUDIO_TAKE({ audioKey: props.audioKey, takeId });
};
const adoptTake = (takeId: string) => {
  void store.actions.SELECT_AUDIO_TAKE({ audioKey: props.audioKey, takeId });
};
const appendTake = () => {
  void store.actions.GENERATE_AUDIO_RETAKE({
    audioKey: props.audioKey,
    appendOne: true,
  });
};
</script>

<style scoped lang="scss">
@use "@/styles/visually-hidden" as visually-hidden;
@use "@/styles/colors" as colors;

.audio-cell {
  display: flex;
  align-items: flex-start;
  position: relative;
  padding: 0.4rem 0.5rem;
  margin: 0.2rem 0.5rem;
  gap: 0px 1rem;
  &:focus {
    // divはフォーカスするとデフォルトで青い枠が出るので消す
    outline: none;
  }
  &.selected-highlight {
    background-color: colors.$active-point-focus;
  }

  &.picked {
    background-color: rgba(colors.$warning-rgb, 0.12);
  }

  &:first-child {
    margin-top: 0.6rem;
  }

  &:last-child {
    margin-bottom: 0.6rem;
  }

  .active-arrow {
    left: -1rem;
    height: 2rem;
  }

  .line-number {
    height: 2rem;
    width: v-bind(textLineNumberWidth);
    line-height: 2rem;
    margin-left: -0.1rem;
    margin-right: -0.4rem;
    opacity: 0.6;
    text-align: right;
    color: colors.$display;
    &.active {
      opacity: 1;
      font-weight: bold;
      color: colors.$primary;
    }
  }

  .q-input {
    :deep(.q-field__control) {
      min-height: 2rem;
      height: auto;
      background: none;
      border-bottom: 1px solid colors.$primary;

      &::before {
        border-bottom: none;
      }
    }

    :deep(.q-field__after) {
      min-height: 2rem;
      height: auto;
      padding-left: 5px;
    }

    // セリフは自動折り返しで下に伸びる。長文でも全体が見えるようにする。
    :deep(.q-field__native) {
      padding: 0;
      line-height: 1.5;
      max-height: 12rem;
      overflow-y: auto;
      resize: none;
      white-space: pre-wrap;
      overflow-wrap: break-word;
    }

    &.q-field--filled.q-field--highlighted :deep(.q-field__control)::before {
      background-color: rgba(colors.$display-rgb, 0.08);
    }
  }

  .audio-cell-body {
    flex: 1 1 auto;
    min-width: 0;
    display: flex;
    flex-direction: column;
  }

  &:not(:hover)
    .audio-cell-body
    > .q-input
    > .q-field__after
    > .q-btn:not(:focus):not(:active) {
    @include visually-hidden.visually-hidden;
  }

  .audio-take-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    margin-top: 5px;
    min-height: 24px;
    position: relative;
    z-index: 2;
  }

  .audio-take-chip {
    display: inline-flex;
    align-items: center;
    height: 24px;
    border-radius: 999px;
    border: 1px solid rgba(colors.$display-rgb, 0.2);
    background-color: rgba(colors.$display-rgb, 0.04);
    overflow: hidden;
    transition:
      border-color 0.12s ease,
      background-color 0.12s ease;

    &.is-selected {
      border-color: colors.$primary;
      background-color: rgba(colors.$primary-rgb, 0.14);
    }

    &.is-playing {
      border-color: colors.$primary;
      box-shadow: 0 0 0 1px rgba(colors.$primary-rgb, 0.35);
    }
  }

  .audio-take-play,
  .audio-take-adopt,
  .audio-take-add {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 3px;
    border: none;
    background: transparent;
    color: colors.$display;
    cursor: pointer;
    height: 100%;
    padding: 0 6px;
    font-size: 0.75rem;
    line-height: 1;
    user-select: none;

    &:hover:not(:disabled) {
      background-color: rgba(colors.$display-rgb, 0.08);
    }

    &:disabled {
      opacity: 0.4;
      cursor: default;
    }
  }

  .audio-take-play {
    padding-left: 6px;
    padding-right: 5px;
  }

  .audio-take-index {
    font-weight: 600;
  }

  .audio-take-sec {
    opacity: 0.65;
    font-size: 0.7rem;
    font-variant-numeric: tabular-nums;
  }

  .audio-take-adopt {
    border-left: 1px solid rgba(colors.$display-rgb, 0.12);
    padding: 0 6px 0 5px;
    opacity: 0.65;

    &.is-selected {
      opacity: 1;
      color: colors.$primary;
    }
  }

  .audio-take-add {
    height: 24px;
    width: 24px;
    padding: 0;
    border-radius: 999px;
    border: 1px dashed rgba(colors.$display-rgb, 0.28);
    opacity: 0.75;

    &:hover:not(:disabled) {
      opacity: 1;
      border-color: colors.$primary;
      color: colors.$primary;
    }
  }

  .audio-take-status {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.72rem;
    opacity: 0.7;
    color: colors.$display;
    padding: 0 4px;
  }

  .audio-take-spinner {
    width: 11px;
    height: 11px;
    border-radius: 50%;
    border: 1.5px solid rgba(colors.$display-rgb, 0.25);
    border-top-color: colors.$primary;
    animation: audio-take-spin 0.75s linear infinite;
  }

  .audio-take-stale {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    font-size: 0.7rem;
    padding: 1px 6px;
    border-radius: 999px;
    color: colors.$warning;
    background-color: rgba(colors.$display-rgb, 0.05);
    border: 1px solid rgba(colors.$display-rgb, 0.15);
    user-select: none;
  }

  @keyframes audio-take-spin {
    to {
      transform: rotate(360deg);
    }
  }

  :deep(input) {
    caret-color: colors.$display;
    color: colors.$display;
  }
}

.click-hitbox {
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
  background: none;
  z-index: 1;
  cursor: default;
}

.pick-mark {
  height: 2rem;
  margin-right: -0.5rem;
}

.pick-hitbox {
  padding: 0;
  border: 0;
  cursor: pointer;

  &:focus-visible {
    outline: 2px solid colors.$primary;
  }
}

.audio-length {
  color: colors.$display;
  opacity: 0.6;
  white-space: nowrap;
  font-size: 0.85rem;
  user-select: none;
}
</style>
