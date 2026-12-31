<template>
  <ul class="layers">
    <li v-for="node in shownNodes" :key="node.path">
      <div class="layer" :class="{ unseen: unseen || !checked.has(node.path) }">
        <QBtn
          v-if="node.children.length > 0"
          flat
          round
          dense
          size="xs"
          :icon="isOpen(node) ? 'expand_more' : 'chevron_right'"
          :aria-label="`${node.label}を${isOpen(node) ? '閉じる' : '開く'}`"
          @click="toggleOpen(node)"
        />
        <span v-else class="caret-space"></span>
        <label v-if="node.kind !== 'force'">
          <input
            :type="node.kind === 'radio' ? 'radio' : 'checkbox'"
            :checked="checked.has(node.path)"
            :disabled="disable"
            @click="toggle($event, node.path)"
          />
          {{ node.label || "（名前なし）" }}
        </label>
        <span v-else class="always" @click="toggleOpen(node)">{{
          node.label
        }}</span>
      </div>
      <TachieLayerTree
        v-if="node.children.length > 0 && isOpen(node)"
        :nodes="node.children"
        :checked
        :disable
        :unseen="unseen || !checked.has(node.path)"
        @toggle="emit('toggle', $event)"
      />
    </li>
  </ul>
</template>

<script setup lang="ts">
import { computed, nextTick, ref } from "vue";
import type { Checked, TachieNode } from "@/domain/tachie/tree";

const props = defineProps<{
  nodes: readonly TachieNode[];
  checked: Checked;
  disable?: boolean;
  /** 親が隠れているか。 */
  unseen?: boolean;
}>();
const emit = defineEmits<{ toggle: [path: string] }>();

/** 押しても状態が変わらないことがあるので、印は必ず実際の状態に合わせ直す。 */
async function toggle(event: Event, path: string) {
  const input = event.target as HTMLInputElement;
  emit("toggle", path);
  await nextTick();
  input.checked = props.checked.has(path);
}

/** 絵を描くソフトと同じく、上のレイヤーを上に出す。 */
const shownNodes = computed(() =>
  [...props.nodes].reverse().filter((node) => !node.isFlipVariant),
);

/** 開け閉めを手で変えたもの。 */
const opened = ref(new Map<string, boolean>());
/** 選べるものを含むフォルダは最初から開く。1 枚絵を重ねただけのフォルダは閉じておく。 */
function isOpen(node: TachieNode): boolean {
  return (
    opened.value.get(node.path) ??
    node.children.some((child) => child.kind === "radio" || child.isFolder)
  );
}
function toggleOpen(node: TachieNode) {
  opened.value.set(node.path, !isOpen(node));
}
</script>

<style scoped lang="scss">
.layers {
  margin: 0;
  padding: 0;
  list-style: none;
  .layers {
    padding-left: 20px;
  }
}
.layer {
  display: flex;
  align-items: center;
  min-height: 26px;
  &.unseen label {
    opacity: 0.6;
  }
  label {
    cursor: pointer;
    overflow-wrap: anywhere;
  }
}
.caret-space {
  flex: 0 0 24px;
}
.always {
  cursor: pointer;
  font-weight: 700;
}
</style>
