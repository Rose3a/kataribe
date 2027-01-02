<template>
  <div class="picker">
    <div class="head">
      <div class="slots" role="group" :aria-label="title">
        <button
          v-for="slot in shownSlots"
          :key="slot.key"
          type="button"
          class="slot"
          :class="{ 'slot-active': !readonly && slot.key === activeKey }"
          :disabled="readonly"
          :aria-pressed="!readonly && slot.key === activeKey"
          @click="activeKey = slot.key"
        >
          <span class="slot-label">{{ slot.label }}</span>
          <span class="slot-pictures">
            <span v-if="slot.paths.length === 0" class="blank">なし</span>
            <img
              v-for="path in slot.paths"
              :key="path"
              class="chosen"
              :src="pictures.get(path)"
              :alt="labelOf(path)"
              :title="labelOf(path)"
            />
          </span>
        </button>
      </div>
      <div
        v-if="!readonly && active != undefined"
        class="note"
        aria-live="polite"
      >
        {{ active.hint }}
      </div>
    </div>
    <template v-if="!readonly && active != undefined">
      <div v-if="candidates.length > 0" class="grid">
        <button
          v-for="node in candidates"
          :key="node.path"
          type="button"
          class="choice"
          :class="{ 'choice-on': active.paths.includes(node.path) }"
          :aria-pressed="active.paths.includes(node.path)"
          @click="choose(node.path)"
        >
          <img :src="pictures.get(node.path)" alt="" />
          <span
            v-if="active.multiple && active.paths.includes(node.path)"
            class="order"
            >{{ active.paths.indexOf(node.path) + 1 }}</span
          >
          <span class="choice-label">{{ node.label }}</span>
        </button>
      </div>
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
        :label="
          candidates.length > 0
            ? '上に無いときは、全部のレイヤーから名前で探す'
            : 'レイヤーを名前で探す'
        "
        :modelValue="null"
        :options="filteredLayers"
        @filter="filterLayers"
        @update:modelValue="choose"
      />
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowReactive, watch } from "vue";
import { partCandidates, type PartKind } from "@/domain/tachie/parts";
import type { Checked } from "@/domain/tachie/tree";
import { partPicture, partPictureFrame } from "@/helpers/tachie/partPicture";
import type { TachieDocument } from "@/helpers/tachie/renderer";

export type PartSlot = {
  key: string;
  label: string;
  /** この欄を選んでいる間に出す説明。 */
  hint: string;
  multiple: boolean;
  /** もう一度押すと外せるか。 */
  clearable: boolean;
  paths: readonly string[];
};

const props = defineProps<{
  title: string;
  kind: PartKind;
  document: TachieDocument;
  /** いまの見た目。ここから口か目だけを替えた絵を並べる。 */
  checked: Checked;
  slots: PartSlot[];
  readonly: boolean;
}>();
const emit = defineEmits<{ choose: [key: string, paths: string[]] }>();

const activeKey = ref(props.slots[0]?.key);
const active = computed(() =>
  props.slots.find(({ key }) => key === activeKey.value),
);
/** 見るだけのときは、割り当てのある欄だけを出す。 */
const shownSlots = computed(() =>
  props.readonly
    ? props.slots.filter(({ paths }) => paths.length > 0)
    : props.slots,
);
const candidates = computed(() =>
  partCandidates(props.document.tree, props.checked, props.kind).toReversed(),
);
const labelOf = (path: string) =>
  props.document.tree.byPath.get(path)?.label ?? path;

function choose(path: string | null) {
  const slot = active.value;
  if (slot == undefined || path == null) return;
  const had = slot.paths.includes(path);
  if (slot.multiple) {
    emit(
      "choose",
      slot.key,
      had
        ? slot.paths.filter((other) => other !== path)
        : [...slot.paths, path],
    );
    return;
  }
  if (had && !slot.clearable) return;
  emit("choose", slot.key, had ? [] : [path]);
  // 1 つだけの欄を選び終えたら、次の空いている欄へ進む
  const next = props.slots[props.slots.indexOf(slot) + 1];
  if (!had && next != undefined && next.paths.length === 0)
    activeKey.value = next.key;
}

// ---- 名前で探す ----
const layerOptions = computed(() =>
  [...props.document.tree.byPath.values()]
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

// ---- 見本 ----
/** 描き終えた見本の絵（data URL）。 */
const pictures = shallowReactive(new Map<string, string>());
/** 見本に要るもの。選んだものを先に、自分で選ぶときは候補も全部。 */
const wanted = computed(() => [
  ...new Set([
    ...props.slots.flatMap(({ paths }) => paths),
    ...(props.readonly ? [] : candidates.value.map(({ path }) => path)),
  ]),
]);
const sampleFrame = computed(() =>
  partPictureFrame(
    props.document,
    candidates.value.length > 0
      ? candidates.value.map(({ path }) => path)
      : wanted.value,
    props.kind,
  ),
);
let timer: number | undefined;
function drawNext() {
  window.clearTimeout(timer);
  const frame = sampleFrame.value;
  if (frame == undefined) return;
  // レイヤーの多い立ち絵でも画面が固まらないように、少しずつ描く
  const until = performance.now() + 12;
  for (const path of wanted.value) {
    if (pictures.has(path)) continue;
    if (performance.now() > until) {
      timer = window.setTimeout(drawNext, 0);
      return;
    }
    pictures.set(
      path,
      partPicture(props.document, props.checked, candidates.value, path, frame),
    );
  }
}
watch(
  [() => props.document, () => props.checked, wanted],
  ([document, checked], [oldDocument, oldChecked]) => {
    if (document !== oldDocument || checked !== oldChecked) pictures.clear();
    drawNext();
  },
  { immediate: true },
);
onBeforeUnmount(() => window.clearTimeout(timer));
</script>

<style scoped lang="scss">
@use "@/styles/v2/colors" as colors-v2;

.picker {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.head {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 2px 2px 0;
}
.slots {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
button {
  font: inherit;
  color: inherit;
  cursor: pointer;
}
.slot {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 6px 8px;
  border: 1px solid colors-v2.$border;
  border-radius: 6px;
  background: colors-v2.$background;
  text-align: left;
}
.slot:disabled {
  cursor: default;
  opacity: 1 !important; // 見るだけの欄なので、Quasar の「押せない」薄さにしない
}
.slot-active,
.choice-on {
  border-color: colors-v2.$primary;
  box-shadow: 0 0 0 2px colors-v2.$primary;
}
.slot-label {
  font-size: 0.85rem;
}
.slot-pictures {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  min-height: 56px;
  min-width: 56px;
}
.blank {
  align-self: center;
  margin: 0 auto;
  font-size: 0.85rem;
  opacity: 0.7;
}
.chosen {
  width: 56px;
  height: 56px;
  border-radius: 4px;
  background: #fff;
}
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(88px, 1fr));
  gap: 8px;
  /* 候補が多くても、どの欄を選んでいるかが見えるように、候補だけをこの枠の中で送る */
  max-height: clamp(240px, 45vh, 460px);
  overflow-y: auto;
  padding: 8px;
  border: 1px solid colors-v2.$border;
  border-radius: 6px;
}
.choice {
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  padding: 4px;
  border: 1px solid colors-v2.$border;
  border-radius: 6px;
  background: colors-v2.$background;
}
.choice img {
  width: 100%;
  aspect-ratio: 1;
  border-radius: 4px;
  background: #fff;
}
.choice-label {
  width: 100%;
  overflow: hidden;
  text-align: center;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-size: 0.8rem;
}
.order {
  position: absolute;
  top: 6px;
  left: 6px;
  min-width: 20px;
  padding: 0 5px;
  border-radius: 10px;
  background: colors-v2.$primary;
  color: colors-v2.$display-oncolor;
  text-align: center;
  font-size: 0.8rem;
  line-height: 20px;
}
.note {
  font-size: 0.85rem;
  opacity: 0.8;
}
</style>
