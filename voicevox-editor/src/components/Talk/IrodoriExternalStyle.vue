<!--
ほかのソフト用のスタイル: このセリフの設定（キャプション・ステップ数など）に名前を付けて、
話者のスタイルとして /speakers に出す（エンジンの presets.py）。
話者を選ぶことしかできない VOICEVOX 対応ソフトでも、同じ設定で読み上げられる。
-->
<template>
  <div class="external-style">
    <div class="settings-label">ほかのソフト用のスタイル</div>
    <div class="text-caption">
      このセリフの設定を、話者のスタイルとして VOICEVOX
      対応のソフトに表示します。kataribe の話者一覧には出ません。
    </div>
    <div class="row items-center no-wrap q-gutter-sm save-row">
      <QInput
        v-model="styleName"
        outlined
        dense
        :maxlength="32"
        placeholder="例: ささやき"
        class="col"
        aria-label="スタイルの名前"
      />
      <QBtn
        color="primary"
        unelevated
        label="追加"
        :loading="busy"
        :disable="!canSave"
        @click="save"
      />
    </div>
    <div v-if="hasReferenceAudio" class="text-caption">
      音声参照を使うセリフの設定は追加できません。先に「声づくり」で話者にしてください。
    </div>
    <div
      v-for="style in styles"
      :key="style.id"
      class="row items-center no-wrap"
    >
      <span class="col style-name">{{ style.label }}</span>
      <QBtn
        flat
        dense
        round
        icon="delete_outline"
        :disable="busy || locked"
        :aria-label="`スタイル「${style.name}」を消す`"
        @click="remove(style)"
      />
    </div>
    <div
      v-if="status"
      class="text-caption"
      :class="{ 'text-negative': failed }"
    >
      {{ status }}
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { createEngineUrl } from "@/domain/url";
import { irodoriRequest } from "@/helpers/irodoriEngine";
import { describeEngineError } from "@/helpers/irodoriError";
import { stylePresetFromLine } from "@/helpers/irodoriStylePreset";
import { useStore } from "@/store";
import { lineSynthesisRequest } from "@/store/audioGenerate";
import type { AudioKey, EngineId } from "@/type/preload";

type Preset = {
  id: number;
  name: string;
  speaker_uuid: string;
  irodori_as_style?: boolean;
};

const props = defineProps<{ engineId: EngineId; activeAudioKey: AudioKey }>();
const store = useStore();

const audioItem = computed(() => store.state.audioItems[props.activeAudioKey]);
const locked = computed(() => store.getters.UI_LOCKED);
const endpoint = computed(() => {
  const info = store.state.engineInfos[props.engineId];
  if (!info) return undefined;
  return createEngineUrl({
    ...info,
    port: store.state.altPortInfos[props.engineId] ?? info.defaultPort,
  });
});

const presets = ref<Preset[]>([]);
const styleName = ref("");
const busy = ref(false);
const status = ref("");
const failed = ref(false);

const speakerName = (speakerUuid: string) =>
  (store.state.characterInfos[props.engineId] ?? []).find(
    (item) => item.metas.speakerUuid === speakerUuid,
  )?.metas.speakerName ?? "見つからない話者";
const styles = computed(() =>
  presets.value
    .filter((preset) => preset.irodori_as_style === true)
    .map((preset) => ({
      id: preset.id,
      name: preset.name,
      label: `${speakerName(preset.speaker_uuid)}（${preset.name}）`,
    })),
);
const hasReferenceAudio = computed(
  () => audioItem.value?.irodori?.referenceAudio != undefined,
);
const canSave = computed(
  () =>
    !busy.value &&
    !locked.value &&
    !hasReferenceAudio.value &&
    audioItem.value?.query != undefined &&
    styleName.value.trim() !== "",
);

async function request(path: string, body?: Record<string, unknown>) {
  if (!endpoint.value) throw new Error("エンジンに接続できません");
  const response = await irodoriRequest(
    endpoint.value,
    path,
    body ? { method: "POST", body } : undefined,
  );
  if (!response.ok) {
    throw Object.assign(new Error(`通信エラー (${response.status})`), {
      response,
    });
  }
  return response;
}

async function load() {
  presets.value = (await (await request("/presets")).json()) as Preset[];
}

async function run(task: () => Promise<string>) {
  busy.value = true;
  try {
    status.value = await task();
    failed.value = false;
  } catch (cause) {
    status.value = await describeEngineError(cause);
    failed.value = true;
  } finally {
    busy.value = false;
  }
}

async function save() {
  const item = audioItem.value;
  if (!item) return;
  await run(async () => {
    const name = styleName.value.trim();
    const line = await lineSynthesisRequest(store.state, item);
    await request(
      "/add_preset",
      stylePresetFromLine(name, item.voice.speakerId, line),
    );
    await load();
    styleName.value = "";
    return `「${name}」を追加しました。ほかのソフトで話者を読み込み直すと出ます`;
  });
}

async function remove(style: { id: number; name: string }) {
  await run(async () => {
    await request(`/delete_preset?id=${style.id}`, {});
    await load();
    return `「${style.name}」を消しました`;
  });
}

watch(
  () => props.engineId,
  () => {
    // 古いエンジンには /presets が無い。一覧が空のままになるだけ
    void load().catch(() => undefined);
  },
  { immediate: true },
);
watch(
  () => props.activeAudioKey,
  () => {
    status.value = "";
  },
);
</script>

<style scoped lang="scss">
.external-style {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.settings-label {
  font-size: 0.85rem;
  font-weight: 700;
}
.save-row {
  margin-left: 0;
}
.style-name {
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
</style>
