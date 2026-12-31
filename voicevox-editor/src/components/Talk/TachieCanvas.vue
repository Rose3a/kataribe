<template>
  <canvas ref="canvas" class="tachie-canvas"></canvas>
</template>

<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from "vue";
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
import type { MouthPose, TachiePuppet } from "@/helpers/tachie/puppet";

const props = defineProps<{
  puppet: TachiePuppet;
  /** 口を動かすか。false の間は、選んだ表情のままの口を出す。 */
  speaking: boolean;
  /** 鳴っている音声の音量と位置。 */
  playback: () => PlaybackLevels | undefined;
  /** 文字ごとの口の形と時刻。 */
  timeline?: () => readonly MoraStep[] | undefined;
  speed: LipSyncSpeed;
  blink: LipSyncBlink;
}>();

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
            puppet.mouth?.vowels != undefined,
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
watch(() => props.speaking, tick);
onBeforeUnmount(cancel);
</script>

<style scoped lang="scss">
.tachie-canvas {
  display: block;
  object-fit: contain;
}
</style>
