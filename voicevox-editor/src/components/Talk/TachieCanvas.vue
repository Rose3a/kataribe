<template>
  <div class="tachie-viewport">
    <canvas ref="canvas" class="tachie-canvas" :style="canvasStyle"></canvas>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import {
  BlinkMotion,
  MouthMotion,
  type PlaybackLevels,
} from "@/domain/tachie/motion";
import type {
  LipSyncBlink,
  LipSyncSpeed,
  MoraStep,
} from "@/helpers/portraitLipSync";
import { isDefaultView, type TachieView } from "@/helpers/tachie/icon";
import type { MouthPose, TachiePuppet } from "@/helpers/tachie/puppet";

const props = defineProps<{
  puppet: TachiePuppet;
  /** 口を動かすか。false の間は、選んだ表情のままの口を出す。 */
  speaking: boolean;
  /** 鳴っている音声の音量と位置。 */
  playback: () => PlaybackLevels | undefined;
  /** 文字ごとの口の形と時刻。 */
  timeline?: () => readonly MoraStep[] | undefined;
  /** 『あいうえお』の口をセリフの母音に合わせて切り替えるか。 */
  useVowels?: boolean;
  /** 表示位置（拡大率・中心座標）。 */
  view?: TachieView;
  speed: LipSyncSpeed;
  blink: LipSyncBlink;
}>();

const canvasStyle = computed(() => {
  const { width, height } = props.puppet.document;
  const aspect = width / Math.max(height, 1);
  const style: Record<string, string> = { "--tachie-aspect": String(aspect) };
  if (props.view != undefined && !isDefaultView(props.view)) {
    const { zoom, x, y } = props.view;
    style.transform = `translate(-50%, -50%) translate(${(0.5 - x) * zoom * 100}%, ${(0.5 - y) * zoom * 100}%) scale(${zoom})`;
  }
  return style;
});

const canvas = ref<HTMLCanvasElement>();
let context: CanvasRenderingContext2D | undefined;
let mouthMotion = new MouthMotion(props.speed);
let blinkMotion = new BlinkMotion(props.blink, performance.now());
let frame: number | undefined;
let timer: number | undefined;

function cancel() {
  if (frame != undefined) cancelAnimationFrame(frame);
  if (timer != undefined) window.clearTimeout(timer);
  frame = timer = undefined;
}

function tick() {
  cancel();
  if (context == undefined) return;
  const { puppet } = props;
  const now = performance.now();
  const speaking = props.speaking && puppet.mouth != undefined;
  let mouth: MouthPose = { type: "rest" };
  if (speaking) {
    const playback = props.playback();
    mouth =
      playback == undefined
        ? { type: "open", stage: 0 }
        : mouthMotion.update(
            playback,
            puppet.mouthStages,
            now,
            props.timeline?.(),
            props.useVowels === true && puppet.mouth?.vowels != undefined,
          );
  }
  const eyes = blinkMotion.update(now, puppet.eyeStages);
  puppet.draw(context, mouth, eyes.stage);
  // 話していない間は、次に目が動くまで何もしない
  if (speaking) frame = requestAnimationFrame(tick);
  else if (eyes.nextAt !== Infinity)
    timer = window.setTimeout(tick, Math.max(0, eyes.nextAt - now));
}

function setUp() {
  const element = canvas.value;
  if (element == undefined) return;
  const { width, height } = props.puppet.document;
  if (element.width !== width || element.height !== height) {
    element.width = width;
    element.height = height;
  }
  context = element.getContext("2d") ?? undefined;
  props.puppet.invalidate();
  tick();
}

onMounted(setUp);
watch(() => props.puppet, setUp);
watch(
  () => props.speed,
  (speed) => {
    mouthMotion = new MouthMotion(speed);
  },
);
watch(
  () => props.blink,
  (blink) => {
    blinkMotion = new BlinkMotion(blink, performance.now());
    tick();
  },
);
watch([() => props.speaking, () => props.useVowels], tick);
onBeforeUnmount(cancel);
</script>

<style scoped lang="scss">
.tachie-viewport {
  position: relative;
  width: 100%;
  height: 100%;
  overflow: hidden;
  container-type: size;
}
.tachie-canvas {
  position: absolute;
  left: 50%;
  top: 50%;
  display: block;
  width: min(100cqw, calc(100cqh * var(--tachie-aspect, 1)));
  height: min(100cqh, calc(100cqw / var(--tachie-aspect, 1)));
  transform: translate(-50%, -50%);
  transform-origin: 50% 50%;
}
</style>
