<template>
  <!-- 立ち絵と同じ枠に重ね、viewBox で同じ縮め方（全体が収まる大きさ）にそろえる -->
  <svg
    ref="svg"
    class="icon-frame"
    :viewBox="`0 0 ${width} ${height}`"
    @pointermove="move"
    @pointerup="grabbed = undefined"
    @pointercancel="grabbed = undefined"
  >
    <path :d="shade" class="shade" fill-rule="evenodd" />
    <rect
      :x="frame.x"
      :y="frame.y"
      :width="frame.size"
      :height="frame.size"
      class="frame"
      :stroke-width="height / 300"
      @pointerdown="grab"
    />
  </svg>
</template>

<script setup lang="ts">
import { computed, ref } from "vue";
import type { IconFrame } from "@/helpers/tachie/icon";

const props = defineProps<{ width: number; height: number }>();
const frame = defineModel<IconFrame>({ required: true });

const svg = ref<SVGSVGElement>();
const grabbed = ref<{ x: number; y: number }>();

const shade = computed(() => {
  const { x, y, size } = frame.value;
  // 絵の左右・上下の余白まで暗くする（絵の範囲だけだと、縦長の絵で帯のように見える）
  const far = 10 * Math.max(props.width, props.height);
  return `M${-far} ${-far}H${far}V${far}H${-far}Z M${x} ${y}h${size}v${size}h${-size}Z`;
});

function toPicture(event: PointerEvent): DOMPoint | undefined {
  const matrix = svg.value?.getScreenCTM()?.inverse();
  return matrix == undefined
    ? undefined
    : new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix);
}
function grab(event: PointerEvent) {
  const point = toPicture(event);
  if (point == undefined) return;
  svg.value?.setPointerCapture(event.pointerId);
  grabbed.value = { x: point.x - frame.value.x, y: point.y - frame.value.y };
}
function move(event: PointerEvent) {
  const point = toPicture(event);
  if (grabbed.value == undefined || point == undefined) return;
  frame.value = {
    ...frame.value,
    x: point.x - grabbed.value.x,
    y: point.y - grabbed.value.y,
  };
}
</script>

<style scoped lang="scss">
.icon-frame {
  touch-action: none;
}
.shade {
  fill: rgb(0 0 0 / 45%);
  pointer-events: none;
}
.frame {
  fill: transparent;
  stroke: #fff;
  cursor: move;
}
</style>
