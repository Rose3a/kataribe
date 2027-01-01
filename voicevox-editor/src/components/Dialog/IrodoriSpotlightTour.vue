<template>
  <Teleport to="body">
    <div
      v-if="isShown"
      class="spotlight-root"
      role="dialog"
      aria-modal="false"
      :aria-label="`操作ガイド ${stepIndex + 1} / ${IRODORI_SPOTLIGHT_STEPS.length}: ${currentStep.title}`"
    >
      <!-- Full-screen dim scrim with rounded cutout -->
      <svg
        class="spotlight-scrim"
        :width="viewportWidth"
        :height="viewportHeight"
        :viewBox="`0 0 ${viewportWidth} ${viewportHeight}`"
        aria-hidden="true"
      >
        <path
          :d="scrimPath"
          fill="rgba(12, 16, 22, 0.56)"
          fill-rule="evenodd"
        />
      </svg>

      <!-- 4 transparent click shields outside cutout so clicks inside pass through -->
      <template v-if="cutout">
        <div
          class="spotlight-shield"
          :style="{
            top: '0px',
            left: '0px',
            width: '100vw',
            height: `${Math.max(0, cutout.top)}px`,
          }"
        />
        <div
          class="spotlight-shield"
          :style="{
            top: `${Math.min(viewportHeight, cutout.top + cutout.height)}px`,
            left: '0px',
            width: '100vw',
            height: `${Math.max(0, viewportHeight - (cutout.top + cutout.height))}px`,
          }"
        />
        <div
          class="spotlight-shield"
          :style="{
            top: `${Math.max(0, cutout.top)}px`,
            left: '0px',
            width: `${Math.max(0, cutout.left)}px`,
            height: `${Math.max(0, cutout.height)}px`,
          }"
        />
        <div
          class="spotlight-shield"
          :style="{
            top: `${Math.max(0, cutout.top)}px`,
            left: `${Math.min(viewportWidth, cutout.left + cutout.width)}px`,
            width: `${Math.max(0, viewportWidth - (cutout.left + cutout.width))}px`,
            height: `${Math.max(0, cutout.height)}px`,
          }"
        />
      </template>
      <div v-else class="spotlight-shield spotlight-shield-full" />

      <!-- Glowing target ring -->
      <div
        v-if="cutout"
        class="spotlight-ring"
        aria-hidden="true"
        :style="{
          top: `${cutout.top}px`,
          left: `${cutout.left}px`,
          width: `${cutout.width}px`,
          height: `${cutout.height}px`,
        }"
      />

      <!-- Floating guide popover -->
      <QCard
        ref="popoverCardRef"
        class="spotlight-popover"
        :class="`placement-${popoverPlacement}`"
        :style="popoverStyle"
        data-testid="spotlight-popover"
      >
        <div class="row items-center no-wrap q-px-md q-pt-sm q-pb-xs">
          <span class="spotlight-badge">
            操作ガイド {{ stepIndex + 1 }} /
            {{ IRODORI_SPOTLIGHT_STEPS.length }}
          </span>
          <div class="spotlight-dots row items-center q-gutter-x-xs q-ml-sm">
            <button
              v-for="(step, idx) in IRODORI_SPOTLIGHT_STEPS"
              :key="step.id"
              type="button"
              class="spotlight-dot"
              :class="{
                active: idx === stepIndex,
                done: completedSteps.has(step.id),
              }"
              :aria-label="`${idx + 1}. ${step.title}へ移動`"
              @click="goToIndex(idx)"
            />
          </div>
          <QSpace />
          <QBtn
            flat
            dense
            round
            size="sm"
            icon="close"
            aria-label="操作ガイドを閉じる"
            @click="closeTour"
          />
        </div>

        <div class="q-px-md q-pb-sm">
          <div class="text-subtitle1 text-weight-bold q-mb-xs">
            {{ currentStep.title }}
          </div>
          <p class="text-body2 spotlight-desc q-mb-sm">
            {{ currentStep.description }}
          </p>

          <div
            class="spotlight-hint row items-center no-wrap q-gutter-x-xs"
            :class="{ completed: isCurrentCompleted }"
            data-testid="spotlight-hint"
          >
            <QIcon
              :name="isCurrentCompleted ? 'check_circle' : 'touch_app'"
              size="18px"
              class="flex-shrink-0"
            />
            <span class="text-caption">
              {{
                isCurrentCompleted
                  ? currentStep.completedHint
                  : currentStep.interactionHint
              }}
            </span>
          </div>
        </div>

        <QSeparator />

        <div class="row items-center no-wrap q-px-sm q-py-xs">
          <QBtn
            flat
            dense
            noCaps
            label="終了"
            data-testid="spotlight-close"
            @click="closeTour"
          />
          <QSpace />
          <QBtn
            v-if="stepIndex > 0"
            flat
            dense
            noCaps
            icon="arrow_back"
            label="前へ"
            class="q-mr-xs"
            data-testid="spotlight-prev"
            @click="goPrev"
          />
          <QBtn
            v-if="!isLastStep"
            color="primary"
            unelevated
            dense
            noCaps
            class="q-px-sm"
            iconRight="arrow_forward"
            label="次へ"
            data-testid="spotlight-next"
            @click="goNext"
          />
          <QBtn
            v-else
            color="primary"
            unelevated
            dense
            noCaps
            class="q-px-sm"
            iconRight="arrow_forward"
            label="環境セットアップへ"
            data-testid="spotlight-to-setup"
            @click="goToSetupWizard"
          />
        </div>
      </QCard>
    </div>
  </Teleport>
</template>

<script setup lang="ts">
import {
  computed,
  nextTick,
  onUnmounted,
  ref,
  watch,
  type ComponentPublicInstance,
} from "vue";
import { useStore } from "@/store";
import {
  IRODORI_SPOTLIGHT_STEPS,
  IRODORI_TUTORIAL_VERSION,
  irodoriSpotlightStepIndex,
  isIrodoriSpotlightActive,
  setIrodoriTutorialStartStep,
  stopIrodoriSpotlightTour,
  type IrodoriSpotlightStepId,
} from "@/domain/irodoriTutorial";

type RectBox = {
  top: number;
  left: number;
  width: number;
  height: number;
};

type Placement = "bottom" | "top" | "left" | "right";

const PADDING = 8;
const CORNER_RADIUS = 10;
const POPOVER_GAP = 16;
const VIEWPORT_MARGIN = 16;
const TRANSITION_MS = 260;
const SETTLE_MS = 480;

const store = useStore();

// 話者の一覧などの画面が前に出ている間は、閉じるまで始めるのを待つ（裏で始まると気付けない）
const isShown = computed(
  () =>
    isIrodoriSpotlightActive.value &&
    !store.state.isOldCharacterOrderDialogOpen &&
    !store.state.isOldDefaultStyleSelectDialogOpen,
);

const stepIndex = computed({
  get: () => irodoriSpotlightStepIndex.value,
  set: (val: number) => {
    irodoriSpotlightStepIndex.value = Math.max(
      0,
      Math.min(IRODORI_SPOTLIGHT_STEPS.length - 1, val),
    );
  },
});

const currentStep = computed(() => IRODORI_SPOTLIGHT_STEPS[stepIndex.value]);
const isLastStep = computed(
  () => stepIndex.value >= IRODORI_SPOTLIGHT_STEPS.length - 1,
);

const completedSteps = ref<Set<IrodoriSpotlightStepId>>(new Set());
const isCurrentCompleted = computed(() =>
  completedSteps.value.has(currentStep.value.id),
);

const viewportWidth = ref(window.innerWidth);
const viewportHeight = ref(window.innerHeight);
const cutout = ref<RectBox | null>(null);
const popoverSize = ref<{ width: number; height: number }>({
  width: 360,
  height: 220,
});
const popoverCardRef = ref<ComponentPublicInstance | HTMLElement | null>(null);

const activeAudioItem = computed(() => {
  const key = store.getters.ACTIVE_AUDIO_KEY;
  return key != undefined ? store.state.audioItems[key] : undefined;
});

const currentVoiceKey = computed(() => {
  const voice = activeAudioItem.value?.voice;
  if (!voice) return "";
  return `${voice.engineId}:${voice.speakerId}:${voice.styleId}`;
});

let baselineText = "";
let baselineVoiceKey = "";
let currentTargetEl: HTMLElement | null = null;
let resizeObserver: ResizeObserver | undefined;
let animFrameId: number | undefined;
let transitionStartTime = 0;
let transitionFromRect: RectBox | null = null;
let settleUntil = 0;

function markStepCompleted(stepId: IrodoriSpotlightStepId) {
  if (!completedSteps.value.has(stepId)) {
    const next = new Set(completedSteps.value);
    next.add(stepId);
    completedSteps.value = next;
  }
}

function findTargetElement(): HTMLElement | null {
  const step = currentStep.value;
  const primary = document.querySelector<HTMLElement>(
    `[data-tutorial-target="${step.target}"]`,
  );
  if (primary && isVisibleElement(primary)) return primary;
  if (step.fallbackTarget) {
    const fallback = document.querySelector<HTMLElement>(
      `[data-tutorial-target="${step.fallbackTarget}"]`,
    );
    if (fallback && isVisibleElement(fallback)) return fallback;
  }
  return primary;
}

function isVisibleElement(el: HTMLElement): boolean {
  const rect = el.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
}

function measureCutout(el: HTMLElement | null): RectBox | null {
  if (!el) return null;
  const rect = el.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const top = Math.max(0, rect.top - PADDING);
  const left = Math.max(0, rect.left - PADDING);
  const right = Math.min(viewportWidth.value, rect.right + PADDING);
  const bottom = Math.min(viewportHeight.value, rect.bottom + PADDING);
  return {
    top,
    left,
    width: Math.max(0, right - left),
    height: Math.max(0, bottom - top),
  };
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function easeOutCubic(t: number): number {
  return 1 - Math.pow(1 - t, 3);
}

function updateViewportSize() {
  viewportWidth.value = window.innerWidth;
  viewportHeight.value = window.innerHeight;
}

function updatePopoverSize() {
  const instance = popoverCardRef.value;
  const el =
    instance instanceof HTMLElement
      ? instance
      : (instance?.$el as HTMLElement | undefined);
  if (!el) return;
  const rect = el.getBoundingClientRect();
  if (rect.width > 0 && rect.height > 0) {
    popoverSize.value = { width: rect.width, height: rect.height };
  }
}

function stopAnimLoop() {
  if (animFrameId != undefined) {
    cancelAnimationFrame(animFrameId);
    animFrameId = undefined;
  }
}

function runTrackLoop() {
  stopAnimLoop();
  const tick = () => {
    if (!isShown.value) return;
    const el = findTargetElement();
    if (el !== currentTargetEl) {
      rebindTargetListeners(el);
    }
    const targetRect = measureCutout(el);
    const now = performance.now();

    if (
      targetRect &&
      transitionFromRect &&
      now - transitionStartTime < TRANSITION_MS
    ) {
      const progress = easeOutCubic(
        Math.min(1, (now - transitionStartTime) / TRANSITION_MS),
      );
      cutout.value = {
        top: lerp(transitionFromRect.top, targetRect.top, progress),
        left: lerp(transitionFromRect.left, targetRect.left, progress),
        width: lerp(transitionFromRect.width, targetRect.width, progress),
        height: lerp(transitionFromRect.height, targetRect.height, progress),
      };
    } else {
      transitionFromRect = null;
      cutout.value = targetRect;
    }

    updatePopoverSize();

    if (now < settleUntil || transitionFromRect != null) {
      animFrameId = requestAnimationFrame(tick);
    } else {
      animFrameId = undefined;
    }
  };
  animFrameId = requestAnimationFrame(tick);
}

function schedulePositionUpdate(animateTransition = false) {
  updateViewportSize();
  if (animateTransition && cutout.value) {
    transitionFromRect = { ...cutout.value };
    transitionStartTime = performance.now();
  } else if (!animateTransition) {
    transitionFromRect = null;
  }
  settleUntil = Math.max(settleUntil, performance.now() + SETTLE_MS);
  runTrackLoop();
}

function onTargetInput() {
  if (currentStep.value.id === "input_text") {
    markStepCompleted("input_text");
  }
}

function onTargetClick() {
  const id = currentStep.value.id;
  if (id === "select_speaker" || id === "play_line" || id === "export_wav") {
    markStepCompleted(id);
  }
}

function unbindTargetListeners() {
  if (currentTargetEl) {
    currentTargetEl.removeEventListener("input", onTargetInput);
    currentTargetEl.removeEventListener("click", onTargetClick, true);
    resizeObserver?.unobserve(currentTargetEl);
    currentTargetEl = null;
  }
}

function rebindTargetListeners(el: HTMLElement | null) {
  unbindTargetListeners();
  currentTargetEl = el;
  if (currentTargetEl) {
    currentTargetEl.addEventListener("input", onTargetInput, { passive: true });
    currentTargetEl.addEventListener("click", onTargetClick, true);
    resizeObserver?.observe(currentTargetEl);
  }
}

function onWindowResizeOrScroll() {
  if (!isShown.value) return;
  schedulePositionUpdate(false);
}

function onWindowKeydown(event: KeyboardEvent) {
  if (!isShown.value) return;
  if (event.key === "Escape") {
    // Allow Quasar dropdowns / menus to handle Escape first
    if (document.querySelector(".q-menu")) return;
    event.preventDefault();
    closeTour();
  }
}

const scrimPath = computed(() => {
  const vw = viewportWidth.value;
  const vh = viewportHeight.value;
  const outer = `M 0 0 H ${vw} V ${vh} H 0 Z`;
  const box = cutout.value;
  if (!box || box.width <= 0 || box.height <= 0) return outer;
  const r = Math.min(CORNER_RADIUS, box.width / 2, box.height / 2);
  const { top: y, left: x, width: w, height: h } = box;
  const inner = [
    `M ${x + r} ${y}`,
    `H ${x + w - r}`,
    `A ${r} ${r} 0 0 1 ${x + w} ${y + r}`,
    `V ${y + h - r}`,
    `A ${r} ${r} 0 0 1 ${x + w - r} ${y + h}`,
    `H ${x + r}`,
    `A ${r} ${r} 0 0 1 ${x} ${y + h - r}`,
    `V ${y + r}`,
    `A ${r} ${r} 0 0 1 ${x + r} ${y}`,
    "Z",
  ].join(" ");
  return `${outer} ${inner}`;
});

const popoverLayout = computed<{
  placement: Placement;
  left: number;
  top: number;
}>(() => {
  const vw = viewportWidth.value;
  const vh = viewportHeight.value;
  const pw = Math.min(360, Math.max(240, vw - VIEWPORT_MARGIN * 2));
  const ph = popoverSize.value.height;
  const box = cutout.value;

  if (!box) {
    return {
      placement: "bottom",
      left: Math.max(VIEWPORT_MARGIN, (vw - pw) / 2),
      top: Math.max(VIEWPORT_MARGIN, (vh - ph) / 2),
    };
  }

  const spaceBottom =
    vh - (box.top + box.height) - POPOVER_GAP - VIEWPORT_MARGIN;
  const spaceTop = box.top - POPOVER_GAP - VIEWPORT_MARGIN;
  const spaceLeft = box.left - POPOVER_GAP - VIEWPORT_MARGIN;
  const spaceRight =
    vw - (box.left + box.width) - POPOVER_GAP - VIEWPORT_MARGIN;

  const candidates: {
    placement: Placement;
    fits: boolean;
    space: number;
    left: number;
    top: number;
  }[] = [
    {
      placement: "bottom",
      fits: spaceBottom >= ph,
      space: spaceBottom,
      left: box.left + box.width / 2 - pw / 2,
      top: box.top + box.height + POPOVER_GAP,
    },
    {
      placement: "left",
      fits: spaceLeft >= pw,
      space: spaceLeft,
      left: box.left - pw - POPOVER_GAP,
      top: box.top + Math.min(0, box.height / 2 - ph / 2),
    },
    {
      placement: "top",
      fits: spaceTop >= ph,
      space: spaceTop,
      left: box.left + box.width / 2 - pw / 2,
      top: box.top - ph - POPOVER_GAP,
    },
    {
      placement: "right",
      fits: spaceRight >= pw,
      space: spaceRight,
      left: box.left + box.width + POPOVER_GAP,
      top: box.top + Math.min(0, box.height / 2 - ph / 2),
    },
  ];

  const chosen =
    candidates.find((c) => c.fits) ??
    candidates.reduce((best, cur) => (cur.space > best.space ? cur : best));

  const clampedLeft = Math.min(
    Math.max(VIEWPORT_MARGIN, chosen.left),
    Math.max(VIEWPORT_MARGIN, vw - pw - VIEWPORT_MARGIN),
  );
  const clampedTop = Math.min(
    Math.max(VIEWPORT_MARGIN, chosen.top),
    Math.max(VIEWPORT_MARGIN, vh - ph - VIEWPORT_MARGIN),
  );

  return {
    placement: chosen.placement,
    left: clampedLeft,
    top: clampedTop,
  };
});

const popoverPlacement = computed(() => popoverLayout.value.placement);
const popoverStyle = computed(() => ({
  left: `${popoverLayout.value.left}px`,
  top: `${popoverLayout.value.top}px`,
}));

function markTutorialVersionDone() {
  if (store.state.irodoriTutorialVersion !== IRODORI_TUTORIAL_VERSION) {
    void store.actions.SET_ROOT_MISC_SETTING({
      key: "irodoriTutorialVersion",
      value: IRODORI_TUTORIAL_VERSION,
    });
  }
}

function goToIndex(idx: number) {
  stepIndex.value = idx;
}

function goPrev() {
  if (stepIndex.value > 0) {
    stepIndex.value -= 1;
  }
}

function goNext() {
  if (!isLastStep.value) {
    stepIndex.value += 1;
  }
}

function closeTour() {
  markTutorialVersionDone();
  stopIrodoriSpotlightTour();
}

function goToSetupWizard() {
  stopIrodoriSpotlightTour();
  setIrodoriTutorialStartStep("backend");
  void store.actions.SET_DIALOG_OPEN({
    isIrodoriTutorialDialogOpen: true,
  });
}

/** 光らせる入力欄と話者欄は、行を選んでいないと画面に無い。 */
function ensureActiveLine() {
  const audioKey = store.state.audioKeys[0];
  if (store.getters.ACTIVE_AUDIO_KEY != undefined || audioKey == undefined) {
    return;
  }
  void store.actions.SET_ACTIVE_AUDIO_KEY({ audioKey });
  void store.actions.SET_SELECTED_AUDIO_KEYS({ audioKeys: [audioKey] });
}

async function activateCurrentStep(animateTransition: boolean) {
  ensureActiveLine();
  await nextTick();
  baselineText = activeAudioItem.value?.text ?? "";
  baselineVoiceKey = currentVoiceKey.value;
  const el = findTargetElement();
  if (el) {
    el.scrollIntoView({
      behavior: "smooth",
      block: "nearest",
      inline: "nearest",
    });
  }
  rebindTargetListeners(el);
  schedulePositionUpdate(animateTransition);
}

watch(
  isShown,
  (active) => {
    if (active) {
      completedSteps.value = new Set();
      resizeObserver = new ResizeObserver(() => schedulePositionUpdate(false));
      window.addEventListener("resize", onWindowResizeOrScroll, {
        passive: true,
      });
      window.addEventListener("scroll", onWindowResizeOrScroll, {
        passive: true,
        capture: true,
      });
      window.addEventListener("keydown", onWindowKeydown);
      void activateCurrentStep(false);
    } else {
      cleanup();
    }
  },
  { immediate: true },
);

watch(stepIndex, () => {
  if (isShown.value) {
    void activateCurrentStep(true);
  }
});

watch(
  () => activeAudioItem.value?.text ?? "",
  (text) => {
    if (
      isShown.value &&
      currentStep.value.id === "input_text" &&
      text.trim().length > 0 &&
      text !== baselineText
    ) {
      markStepCompleted("input_text");
    }
  },
);

watch(currentVoiceKey, (voiceKey) => {
  if (
    isShown.value &&
    currentStep.value.id === "select_speaker" &&
    voiceKey !== "" &&
    voiceKey !== baselineVoiceKey
  ) {
    markStepCompleted("select_speaker");
  }
});

watch(
  () => store.getters.NOW_PLAYING,
  (playing) => {
    if (isShown.value && currentStep.value.id === "play_line" && playing) {
      markStepCompleted("play_line");
    }
  },
);

function cleanup() {
  stopAnimLoop();
  unbindTargetListeners();
  resizeObserver?.disconnect();
  resizeObserver = undefined;
  window.removeEventListener("resize", onWindowResizeOrScroll);
  window.removeEventListener("scroll", onWindowResizeOrScroll, {
    capture: true,
  });
  window.removeEventListener("keydown", onWindowKeydown);
  cutout.value = null;
  transitionFromRect = null;
}

onUnmounted(() => {
  cleanup();
});
</script>

<style scoped lang="scss">
@use "@/styles/colors" as colors;

.spotlight-root {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 3000;
}

.spotlight-scrim {
  position: fixed;
  inset: 0;
  width: 100vw;
  height: 100vh;
  pointer-events: none;
  z-index: 3000;
}

.spotlight-shield {
  position: fixed;
  pointer-events: auto;
  background: transparent;
  z-index: 3000;
}

.spotlight-shield-full {
  inset: 0;
}

.spotlight-ring {
  position: fixed;
  border-radius: 10px;
  border: 2.5px solid colors.$primary;
  pointer-events: none;
  z-index: 3001;
  box-shadow:
    0 0 0 4px rgba(colors.$primary-rgb, 0.28),
    0 0 24px rgba(colors.$primary-rgb, 0.45);
  animation: spotlight-pulse 1.9s ease-in-out infinite;
}

@keyframes spotlight-pulse {
  0%,
  100% {
    box-shadow:
      0 0 0 4px rgba(colors.$primary-rgb, 0.28),
      0 0 20px rgba(colors.$primary-rgb, 0.4);
  }
  50% {
    box-shadow:
      0 0 0 8px rgba(colors.$primary-rgb, 0.14),
      0 0 30px rgba(colors.$primary-rgb, 0.6);
  }
}

.spotlight-popover {
  position: fixed;
  width: min(360px, calc(100vw - 32px));
  max-width: calc(100vw - 32px);
  background-color: colors.$background;
  color: colors.$display;
  border: 1px solid rgba(colors.$primary-rgb, 0.35);
  border-radius: 12px;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.28);
  pointer-events: auto;
  z-index: 3002;
  transition:
    left 220ms cubic-bezier(0.22, 1, 0.36, 1),
    top 220ms cubic-bezier(0.22, 1, 0.36, 1);
}

.spotlight-badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  color: colors.$primary;
  background-color: rgba(colors.$primary-rgb, 0.14);
}

.spotlight-dots {
  line-height: 1;
}

.spotlight-dot {
  width: 8px;
  height: 8px;
  padding: 0;
  border-radius: 50%;
  border: none;
  cursor: pointer;
  background-color: rgba(colors.$display-rgb, 0.22);
  transition:
    transform 150ms ease,
    background-color 150ms ease;

  &.done {
    background-color: #2e7d32;
  }

  &.active {
    background-color: colors.$primary;
    transform: scale(1.25);
  }
}

.spotlight-desc {
  line-height: 1.55;
  opacity: 0.9;
}

.spotlight-hint {
  padding: 7px 10px;
  border-radius: 8px;
  background-color: rgba(colors.$display-rgb, 0.06);
  color: colors.$display;
  transition:
    background-color 200ms ease,
    color 200ms ease;

  &.completed {
    background-color: rgba(46, 125, 50, 0.14);
    color: #2e7d32;
    font-weight: 600;
    animation: hint-pop 280ms cubic-bezier(0.22, 1, 0.36, 1);
  }
}

.flex-shrink-0 {
  flex-shrink: 0;
}

@keyframes hint-pop {
  0% {
    transform: scale(0.96);
  }
  60% {
    transform: scale(1.02);
  }
  100% {
    transform: scale(1);
  }
}
</style>
