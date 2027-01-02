<template>
  <div class="character-portrait-wrapper">
    <span class="character-name">{{ characterName }}</span>
    <span v-if="isMultipleEngine" class="character-engine-name">{{
      engineName
    }}</span>
    <TachieCanvas
      v-if="puppet"
      class="character-portrait character-portrait-canvas"
      role="img"
      :aria-label="characterName"
      :puppet
      :speaking="isPlaying && lipSyncEnabled"
      :playback="getPlaybackLevels"
      :timeline="currentTimeline"
      :useVowels="useVowels"
      :view="info?.config?.view"
      :speed="store.state.lipSyncSpeed"
      :blink="store.state.lipSyncBlink"
    />
    <img
      v-else-if="portraitPath && found && !info?.psd"
      :src="portraitPath"
      class="character-portrait"
      :alt="characterName"
    />
    <div v-else class="character-portrait-empty" aria-hidden="true"></div>
    <div v-if="info != undefined" class="tachie-controls">
      <QSelect
        v-if="expressionOptions.length > 1"
        class="expression-select"
        dense
        outlined
        optionsDense
        emitValue
        mapOptions
        :disable="uiLocked"
        :modelValue="expression ?? ''"
        :options="expressionOptions"
        aria-label="この行の表情"
        @update:modelValue="setExpression"
      />
      <QBtn
        flat
        dense
        size="sm"
        icon="checkroom"
        :label="info.psd == undefined ? '立ち絵を付ける' : '立ち絵'"
        @click="openTachieDialog"
      />
    </div>
    <div v-if="tachieError" class="tachie-error">{{ tachieError }}</div>
    <div v-if="characterInfo?.credit" class="character-credit">
      {{ characterInfo.credit }}
    </div>
    <div v-if="isInitializingSpeaker" class="loading">
      <QSpinner color="primary" size="5rem" :thickness="4" />
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, shallowRef, watch } from "vue";
import TachieCanvas from "./TachieCanvas.vue";
import {
  moraTimeline,
  moraTimelineFromAnchors,
  usesAsrLipSync,
  type MoraStep,
} from "@/helpers/portraitLipSync";
import {
  expressionsOf,
  imageSetOf,
  loadPortraitImages,
  loadSpeakerPsd,
  loadTachieInfo,
  makePuppet,
  tachieInfo,
} from "@/helpers/tachie/library";
import type { TachiePuppet } from "@/helpers/tachie/puppet";
import type { TachieDocument } from "@/helpers/tachie/renderer";
import { getAsrTimelineCached } from "@/helpers/asrTimelineCache";
import { spokenText } from "@/helpers/spokenText";
import { irodoriBackendInfo } from "@/domain/irodori";
import { createEngineUrl } from "@/domain/url";
import {
  getAudioDurationSeconds,
  getPlaybackBlob,
  getPlaybackLevels,
} from "@/store/audioPlayer";
import { useStore } from "@/store";
import { formatCharacterStyleName } from "@/store/utility";

const store = useStore();

const audioItem = computed(() => {
  const activeAudioKey = store.getters.ACTIVE_AUDIO_KEY;
  return activeAudioKey ? store.state.audioItems[activeAudioKey] : undefined;
});

const characterInfo = computed(() => {
  const engineId = audioItem.value?.voice.engineId;
  const styleId = audioItem.value?.voice.styleId;

  if (
    engineId == undefined ||
    styleId == undefined ||
    !store.state.engineIds.some((id) => id === engineId)
  )
    return undefined;

  return store.getters.CHARACTER_INFO(engineId, styleId);
});

const styleInfo = computed(() =>
  characterInfo.value?.metas.styles.find(
    (style) => style.styleId === audioItem.value?.voice.styleId,
  ),
);

const characterName = computed(() => {
  // 初期化前・未選択時
  if (characterInfo.value == undefined) {
    return "台本の行を選択してください";
  }

  const speakerName = characterInfo.value.metas.speakerName;
  const styleName = styleInfo.value?.styleName;
  return styleName
    ? formatCharacterStyleName(speakerName, styleName)
    : speakerName;
});

const engineName = computed(() => {
  const engineId = audioItem.value?.voice.engineId ?? store.state.engineIds[0];
  const engineManifest = store.state.engineManifests[engineId];
  const engineInfo = store.state.engineInfos[engineId];
  return engineManifest ? engineManifest.brandName : engineInfo.name;
});

const portraitPath = computed(
  () => styleInfo.value?.portraitPath || characterInfo.value?.portraitPath,
);
const isPlaying = computed(() => store.getters.NOW_PLAYING === true);
const uiLocked = computed(() => store.getters.UI_LOCKED);
const lipSyncEnabled = computed(() => store.state.lipSyncMode !== "off");
const useVowels = computed(() => store.state.lipSyncMode === "vowel");

const endpoint = computed(() => {
  const engineId = audioItem.value?.voice.engineId;
  const engine =
    engineId == undefined ? undefined : store.state.engineInfos[engineId];
  if (engineId == undefined || engine == undefined) return undefined;
  return createEngineUrl({
    ...engine,
    port: store.state.altPortInfos[engineId] ?? engine.defaultPort,
  });
});
const speakerUuid = computed(() => characterInfo.value?.metas.speakerUuid);

const found = computed(() =>
  endpoint.value == undefined || speakerUuid.value == undefined
    ? undefined
    : tachieInfo(endpoint.value, speakerUuid.value),
);
const info = computed(() =>
  found.value === "unavailable" ? undefined : found.value,
);
watch(
  // 話者一覧を読み直したときも取り直す（フォルダに置かれた PSD を拾う）
  [endpoint, speakerUuid, characterInfo],
  ([url, speaker]) => {
    if (url == undefined || speaker == undefined) return;
    void loadTachieInfo(url, speaker).catch(() => undefined);
  },
  { immediate: true },
);

const expression = computed(() => audioItem.value?.tachieExpression);
const expressionOptions = computed(() => [
  { label: "いつもの表情", value: "" },
  ...expressionsOf(info.value).map(({ name }) => ({
    label: name,
    value: name,
  })),
]);
function setExpression(value: string) {
  const audioKey = store.getters.ACTIVE_AUDIO_KEY;
  if (audioKey == undefined) return;
  void store.actions.COMMAND_SET_TACHIE_EXPRESSION({
    audioKey,
    expression: value === "" ? undefined : value,
  });
}
function openTachieDialog() {
  void store.actions.SET_DIALOG_OPEN({ isTachieDialogOpen: true });
}

const puppet = shallowRef<TachiePuppet>();
const puppetCache = new WeakMap<TachieDocument, Map<string, TachiePuppet>>();
const MAX_PUPPETS_PER_DOC = 8;
const tachieError = ref("");
/** いま出している絵の元。読み込みを待つ間、別の話者の絵を残さないために見る。 */
let shownSource = "";
let loadId = 0;
const imageSet = computed(() =>
  imageSetOf(characterInfo.value, styleInfo.value),
);
watch(
  [endpoint, speakerUuid, found, expression, imageSet],
  async ([url, speaker, current, name, images]) => {
    const id = ++loadId;
    // PSD があるか分かるまで、別の絵を出さない
    if (current == undefined && speaker != undefined) return;
    const own = current === "unavailable" ? undefined : current;
    const psd = own?.psd;
    const source =
      psd != undefined
        ? `${url} ${speaker} ${psd.version}`
        : JSON.stringify(images ?? "");
    if (source !== shownSource) puppet.value = undefined;
    tachieError.value = "";
    try {
      const document =
        psd != undefined && url != undefined && speaker != undefined
          ? await loadSpeakerPsd(url, speaker, psd.version)
          : images != undefined
            ? await loadPortraitImages(images)
            : undefined;
      if (id !== loadId) return;
      shownSource = source;
      if (document == undefined) {
        puppet.value = undefined;
        return;
      }
      const configInfo = psd != undefined ? own : undefined;
      const puppetKey = `${name ?? ""}\0${configInfo?.config?.state ?? ""}\0${JSON.stringify(configInfo?.config?.parts ?? null)}\0${configInfo?.pfv ?? ""}`;
      let perDoc = puppetCache.get(document);
      if (perDoc == undefined) {
        perDoc = new Map();
        puppetCache.set(document, perDoc);
      }
      let cached = perDoc.get(puppetKey);
      if (cached != undefined) {
        perDoc.delete(puppetKey);
        perDoc.set(puppetKey, cached);
      } else {
        cached = makePuppet(document, configInfo, name);
        perDoc.set(puppetKey, cached);
        if (perDoc.size > MAX_PUPPETS_PER_DOC) {
          const [oldest] = perDoc.keys();
          perDoc.delete(oldest);
        }
      }
      puppet.value = cached;
    } catch (error) {
      if (id !== loadId) return;
      puppet.value = undefined;
      // 画像の組は <img> でそのまま出せるので、PSD のときだけ知らせる
      if (psd != undefined)
        tachieError.value = `立ち絵を読み込めませんでした: ${error instanceof Error ? error.message : String(error)}`;
    }
  },
  { immediate: true },
);

/** いま鳴っているセリフの、文字ごとの口の形と時刻。 */
let timeline: MoraStep[] | undefined;
let timelineId = 0;
const useAsr = computed(
  () =>
    irodoriBackendInfo.value.features.timeline && usesAsrLipSync(store.state),
);
watch(
  [
    isPlaying,
    () => store.getters.ACTIVE_AUDIO_KEY,
    useAsr,
    // 生成しながら鳴らすときは、音声の全体が揃った所で測る
    () => (isPlaying.value ? getPlaybackBlob() : undefined),
  ],
  async ([playing, , asr, audio]) => {
    const id = ++timelineId;
    timeline = undefined;
    const text = audioItem.value?.text ?? "";
    if (
      !playing ||
      !asr ||
      text === "" ||
      audio == undefined ||
      endpoint.value == undefined ||
      !lipSyncEnabled.value
    )
      return;
    // セリフを文字ごとに追う表示と同じ要求を共有する（ASR は音声ごとに 1 回）
    const response = await getAsrTimelineCached(endpoint.value, text, audio);
    if (id !== timelineId || response?.anchors == undefined) return;
    timeline = moraTimelineFromAnchors(response.anchors);
  },
);
function currentTimeline(): readonly MoraStep[] | undefined {
  // ASR を使うときは、測れるまで音量だけで動かす（文字数からの推定はずれる）
  if (
    timeline == undefined &&
    !useAsr.value &&
    useVowels.value &&
    puppet.value?.mouth?.vowels
  ) {
    // 音声の長さはデコードが終わってから分かる
    const duration = getAudioDurationSeconds();
    const text = spokenText(audioItem.value?.text ?? "");
    if (duration > 0 && text !== "") timeline = moraTimeline(text, duration);
  }
  return timeline;
}

const isInitializingSpeaker = computed(() => {
  const activeAudioKey = store.getters.ACTIVE_AUDIO_KEY;
  return (
    activeAudioKey &&
    store.state.audioKeysWithInitializingSpeaker.includes(activeAudioKey)
  );
});

const isMultipleEngine = computed(() => store.state.engineIds.length > 1);
</script>

<style scoped lang="scss">
@use "@/styles/colors" as colors;

.character-name,
.character-engine-name {
  flex: 0 0 auto;
  align-self: stretch;
  padding: 1px 24px 1px 8px;
  background-color: colors.$background;
  color: colors.$display;
  overflow-wrap: anywhere;
}

.character-portrait-wrapper {
  position: relative;
  display: flex;
  flex-direction: column;
  place-items: center;
  width: 100%;
  height: 100%;
  overflow: hidden;
  background: #fff;
  .character-portrait {
    display: block;
    width: 100%;
    height: auto;
    min-height: 0;
    flex: 1 1 auto;
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    object-position: center center;
  }
  .character-portrait-canvas {
    position: relative;
    flex: 1 1 0;
    height: 100%;
  }
  .character-portrait-empty {
    width: 100%;
    height: auto;
    min-height: 0;
    flex: 1 1 auto;
    background: #fff;
  }
  .tachie-controls {
    flex: 0 0 auto;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 4px;
    width: 100%;
    padding: 2px 6px;
    color: #555;
  }
  .expression-select {
    flex: 1 1 auto;
    min-width: 0;
  }
  .tachie-error {
    flex: 0 0 auto;
    padding: 4px 8px;
    color: #b3261e;
    font-size: 0.75rem;
  }
  .character-credit {
    flex: 0 1 auto;
    max-height: 18%;
    overflow-y: auto;
    width: 100%;
    box-sizing: border-box;
    padding: 4px 8px;
    color: #555;
    background: #fff;
    font-size: 0.65rem;
    line-height: 1.35;
    white-space: pre-line;
    overflow-wrap: anywhere;
    text-align: center;
  }
  .loading {
    position: absolute;
    width: 100%;
    height: 100%;
    background-color: rgba(colors.$background-rgb, 0.3);
    display: grid;
    justify-content: center;
    align-content: center;
  }
}
</style>
