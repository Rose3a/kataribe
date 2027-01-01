<template>
  <QDialog
    v-model="dialogOpened"
    maximized
    allowFocusOutside
    transitionShow="jump-up"
    transitionHide="jump-down"
    class="tachie-dialog transparent-backdrop"
    @beforeShow="selectActiveSpeaker"
    @hide="flushSave"
  >
    <QLayout container view="hHh Lpr fFf" class="bg-background">
      <QPageContainer>
        <QHeader class="q-pa-sm">
          <QToolbar>
            <QToolbarTitle class="text-display">立ち絵・アイコン</QToolbarTitle>
            <QSelect
              v-model="speakerUuid"
              class="speaker-select"
              dense
              outlined
              optionsDense
              emitValue
              mapOptions
              label="話者"
              :options="speakerOptions"
              :disable="busy"
            />
            <QSpace />
            <QBtn
              round
              flat
              icon="close"
              color="display"
              aria-label="立ち絵・アイコンを閉じる"
              @click="dialogOpened = false"
            />
          </QToolbar>
        </QHeader>
        <QPage>
          <div class="panes" @dragover.prevent @drop.prevent="dropFile">
            <section class="preview">
              <div
                v-if="puppet"
                ref="stageEl"
                class="stage"
                :class="{
                  'stage-pannable': tab === 'view',
                  'stage-panning': viewDrag != undefined,
                }"
                @pointerdown="startViewDrag"
                @pointermove="moveViewDrag"
                @pointerup="endViewDrag"
                @pointercancel="endViewDrag"
                @wheel="wheelViewZoom"
              >
                <TachieCanvas
                  class="picture"
                  :puppet
                  :speaking="testing && tab !== 'icon'"
                  :playback="testPlayback"
                  :timeline="useVowels ? testTimeline : undefined"
                  :useVowels="useVowels"
                  :view="tab === 'view' ? view : undefined"
                  :speed="store.state.lipSyncSpeed"
                  :blink="tab === 'icon' ? 'off' : store.state.lipSyncBlink"
                />
                <div
                  v-if="tab === 'view'"
                  class="view-center-guide"
                  aria-hidden="true"
                ></div>
                <TachieIconFrame
                  v-if="tab === 'icon' && iconFrame"
                  v-model="iconFrame"
                  class="picture"
                  :width="puppet.document.width"
                  :height="puppet.document.height"
                />
              </div>
              <div v-else class="empty">
                {{ busy ? "読み込んでいます…" : "立ち絵がありません" }}
              </div>
              <QToggle
                v-if="puppet?.mouth"
                v-model="testing"
                dense
                label="口を動かしてみる"
              />
            </section>

            <section class="settings">
              <div v-if="unavailable" class="note">
                {{
                  irodoriBackendInfo.backend === "rust"
                    ? "PSD の立ち絵は、Rust 版のエンジンではまだ使えません。"
                    : "この話者には PSD の立ち絵を付けられません。"
                }}
              </div>
              <template v-else-if="info">
                <div class="file-row">
                  <QBtn
                    outline
                    icon="upload_file"
                    :label="info.psd ? '別の PSD に替える' : 'PSD を選ぶ'"
                    :disable="busy"
                    @click="fileInput?.click()"
                  />
                  <span v-if="info.psd" class="file-name">{{
                    info.psd.name
                  }}</span>
                  <QBtn
                    v-if="info.psd"
                    flat
                    dense
                    icon="delete"
                    label="外す"
                    :disable="busy"
                    @click="removePsd"
                  />
                  <input
                    ref="fileInput"
                    type="file"
                    accept=".psd,.psb,.zip"
                    hidden
                    @change="pickFile"
                  />
                </div>
                <div v-if="error" class="error" role="alert">{{ error }}</div>
                <div v-if="message" class="note" role="status">
                  {{ message }}
                </div>

                <div v-if="choices" class="choices">
                  <div>
                    ZIP に PSD
                    がいくつか入っています。使うものを選んでください。
                  </div>
                  <QBtn
                    v-for="(choice, index) in choices.list"
                    :key="choice.entry"
                    :outline="index > 0"
                    :color="index === 0 ? 'primary' : undefined"
                    :textColor="index === 0 ? 'display-on-primary' : undefined"
                    noCaps
                    align="left"
                    :disable="busy"
                    @click="upload(choices.file, choice.entry)"
                  >
                    {{ choice.name.split("/").at(-1) }}（{{ choice.width }}×{{
                      choice.height
                    }}、{{ Math.round(choice.bytes / 1e6) }}MB）{{
                      index === 0 ? "おすすめ" : ""
                    }}
                  </QBtn>
                </div>

                <div v-if="!info.psd && !choices" class="note">
                  配布されている PSD
                  の立ち絵を、そのまま読み込めます。ここにファイルを落としても選べます（ZIP
                  のままでも構いません）。使ってよい範囲は、配布元の利用条件を確かめてください。
                </div>

                <template v-if="puppet">
                  <QTabs v-model="tab" dense align="left" noCaps>
                    <QTab
                      v-if="info.psd"
                      name="layers"
                      label="着せ替え・表情"
                    />
                    <QTab v-if="info.psd" name="parts" label="口と目" />
                    <QTab v-if="info.psd" name="view" label="表示位置" />
                    <QTab name="icon" label="アイコン" />
                    <QTab v-if="info.readme" name="readme" label="説明" />
                  </QTabs>

                  <div v-if="tab === 'layers' && info.psd" class="tab">
                    <div class="expressions">
                      <QBtn
                        v-for="name in ['', ...expressionNames]"
                        :key="name"
                        dense
                        noCaps
                        unelevated
                        class="expression"
                        :outline="editing !== name"
                        :color="editing === name ? 'primary' : undefined"
                        :textColor="
                          editing === name ? 'display-on-primary' : undefined
                        "
                        :label="name === '' ? 'いつもの見た目' : name"
                        @click="editing = name"
                      />
                    </div>
                    <div class="add-expression">
                      <QInput
                        v-model="newName"
                        dense
                        outlined
                        maxlength="100"
                        placeholder="表情の名前（笑顔 など）"
                        @keydown.enter="addExpression"
                      />
                      <QBtn
                        flat
                        dense
                        icon="add"
                        label="今の見た目を表情に加える"
                        :disable="newName.trim() === '' || pfvBroken"
                        @click="addExpression"
                      />
                      <QBtn
                        v-if="editing !== ''"
                        flat
                        dense
                        icon="delete"
                        :label="`「${editing}」を消す`"
                        @click="deleteExpression"
                      />
                      <QBtn
                        flat
                        dense
                        icon="file_open"
                        label=".pfv を読み込む"
                        @click="pfvInput?.click()"
                      />
                      <input
                        ref="pfvInput"
                        type="file"
                        accept=".pfv"
                        hidden
                        @change="pickPfv"
                      />
                    </div>
                    <div class="note">
                      {{
                        editing === ""
                          ? "いつもの見た目を変えています。服などを変えると、同じ服の表情も一緒に変わります。"
                          : `表情「${editing}」を変えています。行ごとに、立ち絵の下の欄で選べます。`
                      }}
                    </div>
                    <TachieLayerTree
                      v-if="document"
                      :key="info.psd.version"
                      class="tree"
                      :nodes="document.tree.roots"
                      :checked
                      @toggle="toggleLayer"
                    />
                  </div>

                  <div v-else-if="tab === 'parts' && info.psd" class="tab">
                    <div v-for="part in partRows" :key="part.kind" class="part">
                      <div class="part-head">
                        <strong>{{ part.title }}</strong>
                        <QBtnToggle
                          :modelValue="part.mode"
                          dense
                          noCaps
                          unelevated
                          toggleColor="primary"
                          toggleTextColor="display-on-primary"
                          :options="[
                            { label: '自動', value: 'auto' },
                            { label: '自分で選ぶ', value: 'manual' },
                            { label: '動かさない', value: 'none' },
                          ]"
                          @update:modelValue="setPartMode(part.kind, $event)"
                        />
                      </div>
                      <div
                        v-if="part.mode !== 'none' && !part.found"
                        class="note"
                      >
                        {{ part.missing }}
                      </div>
                      <template v-if="part.mode === 'manual' || part.found">
                        <QSelect
                          dense
                          outlined
                          optionsDense
                          emitValue
                          mapOptions
                          useInput
                          hideSelected
                          fillInput
                          inputDebounce="0"
                          :label="part.closedLabel"
                          :readonly="part.mode !== 'manual'"
                          :modelValue="part.closed"
                          :options="filteredLayers"
                          @filter="filterLayers"
                          @update:modelValue="setClosed(part.kind, $event)"
                        />
                        <QSelect
                          dense
                          outlined
                          optionsDense
                          emitValue
                          mapOptions
                          useChips
                          useInput
                          multiple
                          inputDebounce="0"
                          :label="part.stepsLabel"
                          :readonly="part.mode !== 'manual'"
                          :modelValue="part.steps"
                          :options="filteredLayers"
                          @filter="filterLayers"
                          @update:modelValue="setSteps(part.kind, $event)"
                        />
                      </template>
                      <div
                        v-if="
                          part.kind === 'mouth' &&
                          (part.mode === 'manual' ||
                            puppet.mouth?.vowels != undefined)
                        "
                        class="vowel-section"
                      >
                        <div class="note">母音（あいうえお・任意）</div>
                        <div class="vowel-grid">
                          <QSelect
                            v-for="slot in VOWEL_SLOTS"
                            :key="slot.key"
                            dense
                            outlined
                            optionsDense
                            emitValue
                            mapOptions
                            useInput
                            hideSelected
                            fillInput
                            inputDebounce="0"
                            :clearable="part.mode === 'manual'"
                            :label="slot.label"
                            :readonly="part.mode !== 'manual'"
                            :modelValue="part.vowels?.[slot.key] ?? null"
                            :options="filteredLayers"
                            @filter="filterLayers"
                            @update:modelValue="setVowel(slot.key, $event)"
                          />
                        </div>
                        <div
                          v-if="puppet.mouth?.vowels != undefined"
                          class="vowel-option"
                        >
                          <QToggle
                            :modelValue="useVowels"
                            :disable="lipSyncMode === 'off'"
                            dense
                            label="『あいうえお』の口をセリフの母音に合わせる"
                            @update:modelValue="setUseVowels"
                          />
                          <div class="note">
                            {{
                              lipSyncMode === "off"
                                ? "設定の「口パク」が「なし」のため動きません。"
                                : useVowels
                                  ? "セリフの母音に合わせて『あいうえお』を切り替えます。"
                                  : "オフのときは口閉じと口開けだけで動かします。"
                            }}
                          </div>
                        </div>
                        <div v-else class="note">
                          あ・い・う・え・お のレイヤーを選ぶと、セリフの母音に合わせた口パクも使えます。
                        </div>
                      </div>
                    </div>
                  </div>

                  <div v-else-if="tab === 'view' && info.psd" class="tab">
                    <div class="note">
                      左のプレビューをドラッグで移動、ホイールで拡大縮小できます。トーク画面の立ち絵に反映されます。
                    </div>
                    <div class="view-presets">
                      <QBtn
                        outline
                        dense
                        noCaps
                        label="全身"
                        @click="applyViewPreset('full')"
                      />
                      <QBtn
                        outline
                        dense
                        noCaps
                        label="上半身"
                        @click="applyViewPreset('upper')"
                      />
                      <QBtn
                        outline
                        dense
                        noCaps
                        label="顔アップ"
                        @click="applyViewPreset('face')"
                      />
                    </div>
                    <div class="view-slider">
                      <div class="view-slider-label">
                        <span>拡大</span>
                        <span>{{ view.zoom.toFixed(2) }}×</span>
                      </div>
                      <QSlider
                        :modelValue="view.zoom"
                        :min="MIN_TACHIE_ZOOM"
                        :max="MAX_TACHIE_ZOOM"
                        :step="0.05"
                        aria-label="拡大"
                        @update:modelValue="updateView({ zoom: $event ?? 1 })"
                      />
                    </div>
                    <div class="view-slider">
                      <div class="view-slider-label">
                        <span>横位置</span>
                        <span>{{ Math.round(view.x * 100) }}%</span>
                      </div>
                      <QSlider
                        :modelValue="view.x"
                        :min="0"
                        :max="1"
                        :step="0.005"
                        aria-label="横位置"
                        @update:modelValue="updateView({ x: $event ?? 0.5 })"
                      />
                    </div>
                    <div class="view-slider">
                      <div class="view-slider-label">
                        <span>縦位置</span>
                        <span>{{ Math.round(view.y * 100) }}%</span>
                      </div>
                      <QSlider
                        :modelValue="view.y"
                        :min="0"
                        :max="1"
                        :step="0.005"
                        aria-label="縦位置"
                        @update:modelValue="updateView({ y: $event ?? 0.5 })"
                      />
                    </div>
                  </div>

                  <div v-else-if="tab === 'icon'" class="tab">
                    <div class="note">
                      枠を動かして、アイコンにする所を選びます。
                    </div>
                    <div class="view-slider-label">
                      <span>枠の大きさ</span>
                    </div>
                    <QSlider
                      v-if="iconFrame"
                      :modelValue="iconFrame.size"
                      :min="puppet.document.height / 20"
                      :max="
                        Math.max(puppet.document.width, puppet.document.height)
                      "
                      aria-label="枠の大きさ"
                      @update:modelValue="resizeIcon"
                    />
                    <QBtn
                      unelevated
                      color="primary"
                      textColor="display-on-primary"
                      label="この枠をアイコンにする"
                      :loading="busy"
                      @click="saveIcon"
                    />
                  </div>

                  <pre v-else-if="tab === 'readme'" class="tab readme">{{
                    info.readme
                  }}</pre>
                </template>
              </template>
            </section>
          </div>
        </QPage>
      </QPageContainer>
    </QLayout>
  </QDialog>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from "vue";
import TachieIconFrame from "./TachieIconFrame.vue";
import TachieLayerTree from "./TachieLayerTree.vue";
import { showConfirmDialog } from "@/components/Dialog/Dialog";
import TachieCanvas from "@/components/Talk/TachieCanvas.vue";
import {
  emptyPfv,
  parsePfv,
  putExpression,
  removeExpression,
  stringifyPfv,
  type Pfv,
} from "@/domain/tachie/pfv";
import type { PartsOverride, Vowel } from "@/domain/tachie/parts";
import {
  applyPartialState,
  applyState,
  followBase,
  initialChecked,
  serializeChecked,
  toggleNode,
} from "@/domain/tachie/tree";
import { useRootMiscSetting } from "@/composables/useRootMiscSetting";
import { irodoriBackendInfo } from "@/domain/irodori";
import { createEngineUrl } from "@/domain/url";
import type { MoraStep } from "@/helpers/portraitLipSync";
import {
  clampFrame,
  clampView,
  cropIcon,
  DEFAULT_TACHIE_VIEW,
  guessFaceView,
  guessIconFrame,
  guessUpperBodyView,
  isDefaultView,
  MAX_TACHIE_ZOOM,
  MIN_TACHIE_ZOOM,
  type IconFrame,
  type TachieView,
} from "@/helpers/tachie/icon";
import {
  deleteTachie,
  imageSetOf,
  loadPortraitImages,
  loadSpeakerPsd,
  loadTachieInfo,
  saveTachie,
  saveTachieIcon,
  tachieFileProblem,
  tachieInfo,
  uploadTachie,
  type TachieChoice,
} from "@/helpers/tachie/library";
import { TachiePuppet } from "@/helpers/tachie/puppet";
import type { TachieDocument } from "@/helpers/tachie/renderer";
import { useStore } from "@/store";

const dialogOpened = defineModel<boolean>("dialogOpened");
const store = useStore();
const [lipSyncMode, setLipSyncMode] = useRootMiscSetting(store, "lipSyncMode");
const useVowels = computed(() => lipSyncMode.value === "vowel");
function setUseVowels(enabled: boolean) {
  setLipSyncMode(enabled ? "vowel" : "simple");
}

const errorText = (value: unknown) =>
  value instanceof Error ? value.message : String(value);

// ---- 話者 ----
const characters = computed(
  () => store.getters.USER_ORDERED_CHARACTER_INFOS("talk") ?? [],
);
const speakerOptions = computed(() =>
  characters.value.map(({ metas }) => ({
    label: metas.speakerName,
    value: metas.speakerUuid,
  })),
);
const speakerUuid = ref<string>();
const character = computed(() =>
  characters.value.find(({ metas }) => metas.speakerUuid === speakerUuid.value),
);
const engineId = computed(() => character.value?.metas.styles[0]?.engineId);
const endpoint = computed(() => {
  const engine =
    engineId.value == undefined
      ? undefined
      : store.state.engineInfos[engineId.value];
  if (engineId.value == undefined || engine == undefined) return undefined;
  return createEngineUrl({
    ...engine,
    port: store.state.altPortInfos[engineId.value] ?? engine.defaultPort,
  });
});
/** 台本で選んでいる行の話者から始める。 */
function selectActiveSpeaker() {
  const audioKey = store.getters.ACTIVE_AUDIO_KEY;
  const voice =
    audioKey == undefined ? undefined : store.state.audioItems[audioKey]?.voice;
  const active = characters.value.find(({ metas }) =>
    metas.styles.some(
      (style) =>
        style.styleId === voice?.styleId && style.engineId === voice?.engineId,
    ),
  );
  speakerUuid.value = (active ?? characters.value[0])?.metas.speakerUuid;
  testing.value = false;
}

const found = computed(() =>
  endpoint.value == undefined || speakerUuid.value == undefined
    ? undefined
    : tachieInfo(endpoint.value, speakerUuid.value),
);
const unavailable = computed(() => found.value === "unavailable");
const info = computed(() =>
  found.value === "unavailable" ? undefined : found.value,
);

// ---- 編集中の内容 ----
const document = shallowRef<TachieDocument>();
/** いつもの見た目。 */
const base = shallowRef(new Set<string>());
const pfv = shallowRef<Pfv>(emptyPfv());
const pfvBroken = ref(false);
const parts = ref<PartsOverride>({});
const view = ref<TachieView>({ ...DEFAULT_TACHIE_VIEW });
/** いま変えている表情。空文字はいつもの見た目。 */
const editing = ref("");
const newName = ref("");
const tab = ref<"layers" | "parts" | "view" | "icon" | "readme">("layers");

const busy = ref(false);
const error = ref("");
const message = ref("");
const choices = shallowRef<{ file: File; list: TachieChoice[] }>();
const fileInput = ref<HTMLInputElement>();
const pfvInput = ref<HTMLInputElement>();

const expressionNames = computed(() =>
  pfv.value.expressions.map(({ name }) => name),
);
function stateOf(name: string): Set<string> {
  const item = pfv.value.expressions.find((other) => other.name === name);
  return item == undefined || document.value == undefined
    ? base.value
    : applyPartialState(
        document.value.tree,
        base.value,
        item.state,
        item.filters,
      );
}
const checked = computed(() => stateOf(editing.value));
const puppet = computed(() =>
  document.value == undefined
    ? undefined
    : new TachiePuppet(document.value, checked.value, parts.value),
);

/** 話者や PSD が変わったときだけ、保存されている内容から始め直す。 */
let loadId = 0;
watch(
  [
    dialogOpened,
    endpoint,
    speakerUuid,
    () =>
      found.value == undefined ? undefined : (info.value?.psd?.version ?? ""),
  ],
  async ([opened, url, speaker, version], [, , previousSpeaker]) => {
    const id = ++loadId;
    if (!opened || url == undefined || speaker == undefined) return;
    flushSave();
    if (speaker !== previousSpeaker) {
      message.value = "";
      choices.value = undefined;
    }
    error.value = "";
    if (version == undefined) {
      document.value = undefined;
      await loadTachieInfo(url, speaker).catch((e: unknown) => {
        if (id === loadId) error.value = errorText(e);
      });
      return;
    }
    busy.value = true;
    try {
      // 絵の無い話者に出る人型の絵は、立ち絵として扱わない
      const images =
        info.value?.hasPortrait === true
          ? imageSetOf(character.value, character.value?.metas.styles[0])
          : undefined;
      const loaded =
        version !== ""
          ? await loadSpeakerPsd(url, speaker, version)
          : images && (await loadPortraitImages(images));
      if (id !== loadId) return;
      const saved = info.value;
      editing.value = "";
      parts.value = saved?.config?.parts ?? {};
      view.value = saved?.config?.view
        ? clampView(saved.config.view)
        : { ...DEFAULT_TACHIE_VIEW };
      pfvBroken.value = false;
      pfv.value = emptyPfv();
      if (saved?.pfv != undefined) {
        try {
          pfv.value = parsePfv(saved.pfv);
        } catch (e) {
          pfvBroken.value = true;
          error.value = errorText(e);
        }
      }
      if (loaded != undefined) {
        const initial = initialChecked(loaded.tree);
        base.value =
          version !== "" && saved?.config?.state != undefined
            ? applyState(loaded.tree, initial, saved.config.state)
            : initial;
      }
      document.value = loaded;
      tab.value = version === "" ? "icon" : "layers";
      if (version !== "" && saved?.hasIcon === false) await saveIcon();
    } catch (e) {
      if (id !== loadId) return;
      document.value = undefined;
      error.value = `立ち絵を読み込めませんでした: ${errorText(e)}`;
    } finally {
      if (id === loadId) busy.value = false;
    }
  },
);

// ---- 保存（変えるたびに、少し待ってまとめて送る） ----
let saveTimer: number | undefined;
let pendingSave: (() => Promise<void>) | undefined;
let saving = Promise.resolve();
function scheduleSave(includePfv: boolean) {
  const url = endpoint.value;
  const speaker = speakerUuid.value;
  const tree = document.value?.tree;
  if (url == undefined || speaker == undefined || tree == undefined) return;
  const config = {
    ...info.value?.config,
    state: serializeChecked(tree, base.value),
    parts: parts.value,
    view: isDefaultView(view.value) ? undefined : clampView(view.value),
  };
  const withPfv = includePfv || pendingPfv;
  pendingPfv = withPfv;
  const text = withPfv ? stringifyPfv(pfv.value) : undefined;
  pendingSave = async () =>
    await saveTachie(url, speaker, { config, pfv: text });
  window.clearTimeout(saveTimer);
  saveTimer = window.setTimeout(flushSave, 500);
}
let pendingPfv = false;
function flushSave() {
  window.clearTimeout(saveTimer);
  const run = pendingSave;
  pendingSave = undefined;
  pendingPfv = false;
  if (run == undefined) return;
  saving = saving.then(run).catch((e: unknown) => {
    error.value = `保存できませんでした: ${errorText(e)}`;
  });
}
onBeforeUnmount(flushSave);

// ---- 着せ替え・表情 ----
function toggleLayer(path: string) {
  const tree = document.value?.tree;
  if (tree == undefined) return;
  const next = toggleNode(tree, checked.value, path);
  if (editing.value !== "") {
    pfv.value = putExpression(
      pfv.value,
      editing.value,
      serializeChecked(tree, next),
    );
    scheduleSave(true);
    return;
  }
  // 範囲の決まった表情（読み込んだ .pfv）は、もともと服などを変えないのでそのまま
  let updated = pfv.value;
  for (const { name, filters } of pfv.value.expressions) {
    if (filters.length > 0) continue;
    const state = followBase(tree, base.value, next, stateOf(name));
    updated = putExpression(updated, name, serializeChecked(tree, state));
  }
  base.value = next;
  pfv.value = updated;
  scheduleSave(updated.expressions.length > 0);
}
function addExpression() {
  const tree = document.value?.tree;
  const name = newName.value.trim();
  if (tree == undefined || name === "" || pfvBroken.value) return;
  if (expressionNames.value.includes(name)) {
    error.value = `「${name}」はもうあります。別の名前にしてください`;
    return;
  }
  error.value = "";
  pfv.value = putExpression(
    pfv.value,
    name,
    serializeChecked(tree, checked.value),
  );
  editing.value = name;
  newName.value = "";
  scheduleSave(true);
}
function deleteExpression() {
  pfv.value = removeExpression(pfv.value, editing.value);
  editing.value = "";
  scheduleSave(true);
}
async function pickPfv(event: Event) {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = "";
  if (file == undefined) return;
  try {
    const loaded = parsePfv(await file.text());
    if (pfv.value.expressions.length > 0) {
      const result = await showConfirmDialog({
        title: "表情を入れ替えます",
        message: `今ある ${pfv.value.expressions.length} 個の表情を、読み込んだ ${loaded.expressions.length} 個に入れ替えます。`,
        actionName: "入れ替える",
      });
      if (result !== "OK") return;
    }
    editing.value = "";
    pfv.value = loaded;
    pfvBroken.value = false;
    error.value = "";
    message.value = `${loaded.expressions.length} 個の表情を読み込みました`;
    scheduleSave(true);
  } catch (e) {
    error.value = errorText(e);
  }
}

// ---- 口と目 ----
type PartKind = "mouth" | "eyes";
const VOWEL_SLOTS = [
  { key: "a", label: "あ" },
  { key: "i", label: "い" },
  { key: "u", label: "う" },
  { key: "e", label: "え" },
  { key: "o", label: "お" },
] as const;
const layerOptions = computed(() =>
  [...(document.value?.tree.byPath.values() ?? [])]
    .filter((node) => !node.isFlipVariant && node.kind !== "force")
    .map((node) => ({
      label:
        node.parent == undefined
          ? node.label
          : `${node.parent.label} / ${node.label}`,
      value: node.path,
    }))
    .reverse(),
);
const layerFilter = ref("");
const filteredLayers = computed(() =>
  layerFilter.value === ""
    ? layerOptions.value
    : layerOptions.value.filter(({ label }) =>
        label.includes(layerFilter.value),
      ),
);
function filterLayers(value: string, update: (run: () => void) => void) {
  update(() => {
    layerFilter.value = value;
  });
}
const partRows = computed(() => {
  const mode = (kind: PartKind) =>
    parts.value[kind] == undefined
      ? "auto"
      : parts.value[kind] === "none"
        ? "none"
        : "manual";
  const { mouth, eyes } = puppet.value ?? {};
  const manual = parts.value;
  const chosenMouth = manual.mouth === "none" ? undefined : manual.mouth;
  const chosenEyes = manual.eyes === "none" ? undefined : manual.eyes;
  return [
    {
      kind: "mouth" as const,
      title: "口パク",
      mode: mode("mouth"),
      found: mouth != undefined,
      missing:
        "動かせる口を見つけられませんでした。「自分で選ぶ」で、閉じた口と開いた口を選んでください。",
      closedLabel: "閉じた口",
      stepsLabel: "開いた口（小さい順）",
      closed: chosenMouth?.closed ?? mouth?.closed,
      steps: chosenMouth?.opens ?? mouth?.opens ?? [],
      vowels: chosenMouth?.vowels ?? mouth?.vowels ?? {},
    },
    {
      kind: "eyes" as const,
      title: "瞬き",
      mode: mode("eyes"),
      found: eyes != undefined,
      missing:
        "今の目に合う、閉じた目を見つけられませんでした（閉じた目や ＞＜ のような目では瞬きしません）。",
      closedLabel: "閉じた目",
      stepsLabel: "途中の目（開いている順、無くてもよい）",
      closed: chosenEyes?.closed ?? eyes?.closed,
      steps: chosenEyes?.mids ?? eyes?.mids ?? [],
      vowels: undefined,
    },
  ];
});
function compactVowels(
  vowels: Partial<Record<Vowel, string>> | undefined,
): Partial<Record<Vowel, string>> | undefined {
  if (vowels == undefined) return undefined;
  const entries = Object.entries(vowels).filter(
    ([, path]) => typeof path === "string" && path !== "",
  );
  return entries.length > 0
    ? (Object.fromEntries(entries) as Partial<Record<Vowel, string>>)
    : undefined;
}
function setPart(
  kind: PartKind,
  closed: string,
  steps: string[],
  vowels?: Partial<Record<Vowel, string>>,
) {
  if (kind === "mouth") {
    const cleaned = compactVowels(vowels);
    parts.value = {
      ...parts.value,
      mouth: cleaned
        ? { closed, opens: steps, vowels: cleaned }
        : { closed, opens: steps },
    };
  } else {
    parts.value = { ...parts.value, eyes: { closed, mids: steps } };
  }
  scheduleSave(false);
}
function setPartMode(kind: PartKind, mode: "auto" | "manual" | "none") {
  if (mode === "manual") {
    const row = partRows.value.find((item) => item.kind === kind);
    setPart(kind, row?.closed ?? "", [...(row?.steps ?? [])], row?.vowels);
    return;
  }
  const next = { ...parts.value };
  if (mode === "auto") delete next[kind];
  else next[kind] = "none";
  parts.value = next;
  scheduleSave(false);
}
function setClosed(kind: PartKind, closed: string) {
  const row = partRows.value.find((item) => item.kind === kind);
  setPart(kind, closed, [...(row?.steps ?? [])], row?.vowels);
}
function setSteps(kind: PartKind, steps: string[]) {
  const row = partRows.value.find((item) => item.kind === kind);
  setPart(kind, row?.closed ?? "", steps, row?.vowels);
}
function setVowel(vowel: Vowel, path: string | null) {
  const row = partRows.value.find((item) => item.kind === "mouth");
  const nextVowels: Partial<Record<Vowel, string>> = { ...(row?.vowels ?? {}) };
  if (path) nextVowels[vowel] = path;
  else delete nextVowels[vowel];
  setPart("mouth", row?.closed ?? "", [...(row?.steps ?? [])], nextVowels);
}

// ---- 口の試し動かし ----
const testing = ref(false);
/** 1 秒に 5 音ほどの、大きさの違う声。 */
const TEST_LEVELS = Array.from({ length: 200 }, (_, frame) => {
  const syllable = Math.floor(frame / 10);
  if (syllable % 10 === 9) return 0; // 息継ぎ
  const size = [1, 0.35, 0.7, 0.2, 0.9][syllable % 5];
  return 0.2 * size * Math.sin((Math.PI * ((frame % 10) + 0.5)) / 10);
});
const TEST_TIMELINE: MoraStep[] = Array.from({ length: 20 }, (_, i) => ({
  mora: "",
  vowel: (["a", "i", "u", "e", "o"] as const)[i % 5],
  start: i * 0.2,
  end: (i + 1) * 0.2,
}));
const testPlayback = () => ({
  levels: TEST_LEVELS,
  seconds: (performance.now() / 1000) % 4,
});
const testTimeline = () => TEST_TIMELINE;

// ---- 表示位置 ----
const stageEl = ref<HTMLElement>();
const viewDrag = ref<{
  clientX: number;
  clientY: number;
  x: number;
  y: number;
  width: number;
  height: number;
}>();
function updateView(patch: Partial<TachieView>) {
  view.value = clampView({ ...view.value, ...patch });
  scheduleSave(false);
}
function applyViewPreset(preset: "full" | "upper" | "face") {
  if (preset === "full" || puppet.value == undefined) {
    view.value = { ...DEFAULT_TACHIE_VIEW };
  } else if (preset === "upper") {
    view.value = guessUpperBodyView(puppet.value);
  } else {
    view.value = guessFaceView(puppet.value);
  }
  scheduleSave(false);
}
function fittedStageSize(): { width: number; height: number } | undefined {
  const rect = stageEl.value?.getBoundingClientRect();
  const doc = puppet.value?.document;
  if (rect == undefined || doc == undefined || rect.width <= 0 || rect.height <= 0)
    return undefined;
  const aspect = doc.width / Math.max(doc.height, 1);
  const width = Math.min(rect.width, rect.height * aspect);
  const height = Math.min(rect.height, rect.width / aspect);
  return { width: Math.max(width, 1), height: Math.max(height, 1) };
}
function startViewDrag(event: PointerEvent) {
  if (tab.value !== "view" || event.button !== 0) return;
  const size = fittedStageSize();
  if (size == undefined) return;
  stageEl.value?.setPointerCapture(event.pointerId);
  viewDrag.value = {
    clientX: event.clientX,
    clientY: event.clientY,
    x: view.value.x,
    y: view.value.y,
    ...size,
  };
}
function moveViewDrag(event: PointerEvent) {
  const drag = viewDrag.value;
  if (drag == undefined) return;
  const zoom = view.value.zoom;
  const dx = event.clientX - drag.clientX;
  const dy = event.clientY - drag.clientY;
  let nextX = drag.x - dx / (drag.width * zoom);
  if (Math.abs(nextX - 0.5) < 0.012) nextX = 0.5;
  updateView({
    x: nextX,
    y: drag.y - dy / (drag.height * zoom),
  });
}
function endViewDrag(event: PointerEvent) {
  if (viewDrag.value == undefined) return;
  viewDrag.value = undefined;
  if (stageEl.value?.hasPointerCapture(event.pointerId)) {
    stageEl.value.releasePointerCapture(event.pointerId);
  }
}
function wheelViewZoom(event: WheelEvent) {
  if (tab.value !== "view") return;
  event.preventDefault();
  const delta = event.deltaY < 0 ? 0.15 : -0.15;
  updateView({ zoom: view.value.zoom + delta });
}

// ---- アイコン ----
const iconFrame = ref<IconFrame>();
watch([document, tab], () => {
  iconFrame.value =
    puppet.value == undefined ? undefined : guessIconFrame(puppet.value);
});
function resizeIcon(size: number | null) {
  const frame = iconFrame.value;
  if (frame == undefined || size == null || document.value == undefined) return;
  const shift = (frame.size - size) / 2;
  iconFrame.value = clampFrame(document.value, {
    x: frame.x + shift,
    y: frame.y + shift,
    size,
  });
}
async function saveIcon() {
  const url = endpoint.value;
  const speaker = speakerUuid.value;
  const engine = engineId.value;
  if (
    url == undefined ||
    speaker == undefined ||
    engine == undefined ||
    puppet.value == undefined
  )
    return;
  busy.value = true;
  error.value = "";
  try {
    const frame = iconFrame.value ?? guessIconFrame(puppet.value);
    await saveTachieIcon(url, speaker, await cropIcon(puppet.value, frame));
    await store.actions.LOAD_CHARACTER({ engineId: engine });
    message.value = "アイコンを変えました";
  } catch (e) {
    error.value = errorText(e);
  } finally {
    busy.value = false;
  }
}

// ---- ファイル ----
function pickFile(event: Event) {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = "";
  if (file != undefined) void upload(file);
}
function dropFile(event: DragEvent) {
  const file = event.dataTransfer?.files[0];
  if (file != undefined && info.value != undefined && !busy.value)
    void upload(file);
}
async function upload(file: File, entry?: string) {
  const url = endpoint.value;
  const speaker = speakerUuid.value;
  if (url == undefined || speaker == undefined) return;
  const problem = tachieFileProblem(file);
  if (problem != undefined) {
    message.value = "";
    error.value = problem;
    return;
  }
  if (info.value?.psd != undefined && choices.value == undefined) {
    const result = await showConfirmDialog({
      title: "立ち絵を替えます",
      message:
        "今の PSD と、その着せ替え・表情は消えます。アイコンは新しい立ち絵から作り直します。",
      actionName: "替える",
    });
    if (result !== "OK") return;
  }
  flushSave();
  await saving;
  busy.value = true;
  error.value = "";
  message.value = "";
  try {
    const list = await uploadTachie(url, speaker, file, entry);
    choices.value = list == undefined ? undefined : { file, list };
    // アイコンの無い話者には新しい立ち絵から作る（下の watch）。元のアイコンがある話者は、それに戻す
    if (list == undefined && info.value?.hasIcon && engineId.value != undefined)
      await store.actions.LOAD_CHARACTER({ engineId: engineId.value });
  } catch (e) {
    error.value = errorText(e);
  } finally {
    busy.value = false;
  }
}
async function removePsd() {
  const url = endpoint.value;
  const speaker = speakerUuid.value;
  if (url == undefined || speaker == undefined) return;
  const result = await showConfirmDialog({
    title: "立ち絵を外します",
    message:
      "この話者に付けた PSD と、その着せ替え・表情・切り抜いたアイコンを消し、元のアイコンに戻します。元のファイルは消えません。",
    actionName: "外す",
  });
  if (result !== "OK") return;
  flushSave();
  await saving;
  try {
    await deleteTachie(url, speaker);
    if (engineId.value != undefined)
      await store.actions.LOAD_CHARACTER({ engineId: engineId.value });
  } catch (e) {
    error.value = errorText(e);
  }
}
</script>

<style scoped lang="scss">
@use "@/styles/v2/colors" as colors-v2;
@use "@/styles/v2/variables" as vars;

:global(.tachie-dialog) {
  z-index: vars.$z-index-fullscreen-dialog !important;
}
.speaker-select {
  width: min(360px, 40vw);
}
.panes {
  position: absolute;
  inset: 0;
  display: grid;
  grid-template-columns: minmax(0, 2fr) minmax(0, 3fr);
  background-color: colors-v2.$background;
}
.preview {
  display: flex;
  flex-direction: column;
  min-height: 0;
  padding: vars.$padding-2;
  gap: vars.$gap-1;
}
.stage {
  position: relative;
  flex: 1 1 0;
  min-height: 0;
  background: #fff;
}
.stage-pannable {
  touch-action: none;
  cursor: grab;
  box-shadow: inset 0 0 0 1px rgb(0 0 0 / 12%);
}
.view-center-guide {
  position: absolute;
  inset: 0;
  pointer-events: none;
}
.view-center-guide::before,
.view-center-guide::after {
  content: "";
  position: absolute;
  left: 50%;
  height: 28px;
  border-left: 1.5px dashed rgb(220 38 38 / 75%);
  transform: translateX(-50%);
}
.view-center-guide::before {
  top: 0;
}
.view-center-guide::after {
  bottom: 0;
}
.stage-panning {
  cursor: grabbing;
}
.view-presets {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.view-slider {
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.view-slider-label {
  display: flex;
  justify-content: space-between;
  font-size: 0.85rem;
}
.picture {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}
.empty {
  flex: 1 1 0;
  display: grid;
  place-items: center;
}
.settings {
  min-height: 0;
  padding: vars.$padding-2;
  display: flex;
  flex-direction: column;
  gap: vars.$gap-1;
}
.file-row,
.expressions,
.add-expression,
.part-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.file-name {
  overflow-wrap: anywhere;
}
.expression {
  padding: 2px 10px;
}
.choices,
.part,
.tab {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.tab {
  flex: 1 1 0;
  min-height: 0;
  overflow-y: auto;
}
.tree {
  flex: 1 1 0;
  min-height: 0;
  overflow-y: auto;
}
.part {
  padding-bottom: 16px;
}
.vowel-section {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.vowel-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 8px;
}
.vowel-option {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.note {
  font-size: 0.85rem;
  opacity: 0.8;
}
.error {
  color: #d32f2f;
}
.readme {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  font-family: inherit;
}
</style>
