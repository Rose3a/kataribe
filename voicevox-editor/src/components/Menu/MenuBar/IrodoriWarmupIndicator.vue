<template>
  <div
    v-if="visible && status"
    class="warmup-indicator row items-center no-wrap"
    data-testid="irodori-warmup"
  >
    <template v-if="status.running">
      <div
        class="row items-center no-wrap warmup-running"
        data-testid="irodori-warmup-running"
      >
        <QIcon
          name="autorenew"
          size="18px"
          class="q-mr-xs warmup-spinner"
          data-testid="irodori-warmup-spinner"
        />
        <span class="warmup-text">
          ウォーミングアップ中 {{ status.done }}/{{ status.total }}
        </span>
        <QTooltip>
          {{ status.current ? `${status.current} を記録しています` : "準備中" }}
          <br />
          CUDA Graph
          を先に記録して、次からの生成を速くします。生成を始めると自動で止まります。
        </QTooltip>
      </div>
      <QBtn
        flat
        dense
        noCaps
        size="sm"
        icon="stop"
        label="中止"
        class="warmup-cancel"
        aria-label="ウォーミングアップを中止"
        data-testid="irodori-warmup-cancel"
        :loading="cancelling"
        @click="cancel"
      >
        <QTooltip
          >ウォーミングアップを止める（次にモデルを読み込むまで自動では行いません）</QTooltip
        >
      </QBtn>
    </template>
    <QBtn
      v-else
      flat
      dense
      noCaps
      size="sm"
      class="warmup-button"
      :icon="justFinished ? 'check' : 'local_fire_department'"
      :label="justFinished ? '準備完了' : undefined"
      :disable="!status.supported || starting"
      aria-label="ウォーミングアップ"
      data-testid="irodori-warmup-start"
      @click="start(false)"
    >
      <QTooltip>{{ idleTooltip }}</QTooltip>
    </QBtn>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from "vue";
import { useStore } from "@/store";
import {
  irodoriWarmupSpeakers,
  isNewIrodoriWarmupLoad,
  shouldAutoWarmup,
  type IrodoriWarmupStatus,
} from "@/domain/irodori";
import {
  cancelIrodoriWarmup,
  fetchIrodoriWarmup,
  startIrodoriWarmup,
} from "@/helpers/irodoriEngine";
import { engineEndpoint } from "@/helpers/asrTimelineCache";

const store = useStore();

const status = ref<IrodoriWarmupStatus>();
const starting = ref(false);
const cancelling = ref(false);
const justFinished = ref(false);

/** 読み込み済みの Irodori エンジン（最初の 1 つ）。 */
const engineId = computed(() =>
  store.state.engineIds.find((id) => store.state.engineStates[id] === "READY"),
);
const endpoint = computed(() =>
  engineId.value == undefined
    ? undefined
    : engineEndpoint(store.state, engineId.value),
);

/** この口が無いエンジン（Rust 版など）と、CUDA Graph を使わないバックエンドでは出さない。 */
const visible = computed(
  () =>
    status.value != undefined &&
    (status.value.supported ||
      status.value.running ||
      status.value.waiting === true),
);

const idleTooltip = computed(() => {
  const s = status.value;
  if (s == undefined) return "";
  if (!s.supported)
    return `ウォーミングアップ: ${s.reason ?? "いまは使えません"}`;
  const last = s.message ? `前回: ${s.message}。` : "";
  const auto = !s.autoEnabled
    ? "自動のウォーミングアップはオフです（設定で変えられます）。"
    : pausedByUser.value
      ? "中止したので、次にモデルを読み込むまで自動では行いません。"
      : "操作が 1 分間ないときも自動で行います。";
  return `ウォーミングアップ（プロジェクトの話者で CUDA Graph を先に記録して、最初の生成を速くする）。${last}${auto}`;
});

/** 生成中・連続再生中は自動で始めない。 */
const busy = computed(
  () =>
    store.state.nowPlayingContinuously ||
    Object.values(store.state.audioStates).some((s) => s.nowGenerating),
);

function speakers(): number[] {
  if (engineId.value == undefined) return [];
  return irodoriWarmupSpeakers(
    store.state.audioKeys,
    store.state.audioItems,
    engineId.value,
  );
}

let lastActivity = Date.now();
let triedSinceActivity = false;
/** 読み込み直後の自動ウォーミングアップをまだ始めていない（生成中なら終わるまで待つ） */
let loadPending = false;
/** × で止めたら、次にモデルを読み込むかボタンで始めるまで自動では始めない */
const pausedByUser = ref(false);
let finishedTimer: number | undefined;

function onActivity() {
  lastActivity = Date.now();
  triedSinceActivity = false;
}
const activityEvents = [
  "keydown",
  "pointerdown",
  "pointermove",
  "wheel",
  "touchstart",
] as const;

function applyStatus(next: IrodoriWarmupStatus | undefined) {
  const wasRunning = status.value?.running === true;
  status.value = next;
  if (wasRunning && next != undefined && !next.running) {
    if (next.result === "done") {
      justFinished.value = true;
      window.clearTimeout(finishedTimer);
      finishedTimer = window.setTimeout(() => {
        justFinished.value = false;
      }, 4000);
    }
  }
}

async function start(auto: boolean) {
  const url = endpoint.value;
  if (url == undefined || starting.value) return;
  if (!auto) pausedByUser.value = false;
  starting.value = true;
  try {
    applyStatus(await startIrodoriWarmup(url, speakers(), auto));
  } catch {
    // エンジンの再起動中などは次の確認で拾い直す
  } finally {
    starting.value = false;
  }
}

async function cancel() {
  const url = endpoint.value;
  if (url == undefined) return;
  cancelling.value = true;
  pausedByUser.value = true;
  try {
    applyStatus(await cancelIrodoriWarmup(url));
  } catch {
    // 次の確認で拾い直す
  } finally {
    cancelling.value = false;
  }
}

let pollTimer: number | undefined;
let stopped = false;
let missCount = 0;
let lastEndpoint: string | undefined;

async function poll() {
  const url = endpoint.value;
  if (url !== lastEndpoint) {
    lastEndpoint = url;
    missCount = 0;
  }
  let next: IrodoriWarmupStatus | undefined;
  if (url != undefined) {
    try {
      next = await fetchIrodoriWarmup(url);
    } catch {
      next = undefined;
    }
  }
  missCount = next == undefined ? Math.min(missCount + 1, 5) : 0;
  const prev = status.value;
  applyStatus(next);
  if (next != undefined && isNewIrodoriWarmupLoad(prev, next)) {
    // モデルを読み込んだ（入れ替えた）直後は、前に自動で頼んだかによらず始める
    loadPending = true;
    pausedByUser.value = false;
  }
  if (next != undefined && !next.supported) loadPending = false;
  if (next != undefined && !next.running && !starting.value) {
    const idle =
      !pausedByUser.value &&
      shouldAutoWarmup({
        status: next,
        idleMs: Date.now() - lastActivity,
        busy: busy.value,
        triedSinceActivity,
      });
    const afterLoad =
      loadPending && next.supported && next.autoEnabled && !busy.value;
    if (!next.autoEnabled) loadPending = false;
    if (idle || afterLoad) {
      loadPending = false;
      triedSinceActivity = true;
      await start(true);
    }
  }
  if (!stopped) {
    const delay = status.value?.running
      ? 500
      : missCount > 0
        ? Math.min(30000, 2000 * 2 ** missCount)
        : 2000;
    pollTimer = window.setTimeout(() => void poll(), delay);
  }
}

onMounted(() => {
  for (const name of activityEvents) {
    window.addEventListener(name, onActivity, { capture: true, passive: true });
  }
  void poll();
});

onUnmounted(() => {
  stopped = true;
  window.clearTimeout(pollTimer);
  window.clearTimeout(finishedTimer);
  for (const name of activityEvents) {
    window.removeEventListener(name, onActivity, { capture: true });
  }
});
</script>

<style scoped lang="scss">
.warmup-indicator {
  -webkit-app-region: no-drag;
  margin-right: 4px;
  font-size: 0.75rem;
}

.warmup-running {
  padding: 1px 8px;
  border-radius: 999px;
  background: rgba(128, 128, 128, 0.14);
}

// 回る矢印（弧が短い瞬間でも形が見えるように、アイコンごと回す）
.warmup-spinner {
  animation: warmup-spin 1s linear infinite;
}

@keyframes warmup-spin {
  to {
    transform: rotate(360deg);
  }
}

.warmup-cancel {
  margin-left: 2px;
}

.warmup-text {
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}

.warmup-button {
  opacity: 0.75;
}

.warmup-button:hover {
  opacity: 1;
}
</style>
