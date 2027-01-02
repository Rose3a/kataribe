<template>
  <div v-if="isShowProgress" class="progress">
    <div v-if="loadingModel" class="loading-model" role="status">
      <div class="loading-title">{{ stageLabel }}</div>
      <QLinearProgress indeterminate rounded size="8px" color="primary" />
      <div class="loading-note">
        最初の1回だけ、1分ほどかかることがあります。<br />2回目からはすぐに始まります。
      </div>
      <div class="loading-elapsed">{{ elapsedSeconds }} 秒経過</div>
    </div>
    <div v-else>
      <QCircularProgress
        v-if="isDeterminate || backendProgress?.active"
        showValue
        :value="displayProgress"
        :min="0"
        :max="1"
        rounded
        font-size="12px"
        color="primary"
        size="xl"
        :thickness="0.3"
      >
        {{ formattedProgress }}%
      </QCircularProgress>
      <div v-if="backendProgress?.stage" class="q-mt-md">
        {{ stageLabel }}
      </div>
      <QCircularProgress
        v-if="!isDeterminate && !backendProgress?.active"
        indeterminate
        color="primary"
        rounded
        :thickness="0.3"
        size="xl"
      />
      <div v-if="!backendProgress?.stage" class="q-mt-md">生成中です...</div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from "vue";
import { useStore } from "@/store";
import { createEngineUrl } from "@/domain/url";
import { fetchIrodoriStatus } from "@/helpers/irodoriEngine";

const store = useStore();

const progress = computed(() => store.getters.PROGRESS);
const activeEngineUrl = computed(() => {
  const activeAudioKey = store.getters.ACTIVE_AUDIO_KEY;
  const audioItem =
    activeAudioKey == undefined
      ? undefined
      : store.state.audioItems[activeAudioKey];
  const engineInfo =
    audioItem == undefined
      ? undefined
      : store.state.engineInfos[audioItem.voice.engineId];
  if (engineInfo == undefined) return undefined;
  return createEngineUrl({
    ...engineInfo,
    port: store.state.altPortInfos[engineInfo.uuid] ?? engineInfo.defaultPort,
  });
});
const backendProgress = ref<{
  active: boolean;
  percent: number;
  stage: string;
}>();
/** エンジンの段階の名前を、画面に出す言葉に直す。 */
const STAGE_LABELS: [RegExp, string][] = [
  [/download/i, "モデルをダウンロードしています"],
  [/^(pre)?load|initializ/i, "音声モデルを読み込んでいます"],
  [/speaker table/i, "話者を読み込んでいます"],
  [/generat|synthesis|sample/i, "音声を作っています"],
];
const stageLabel = computed(() => {
  const stage = backendProgress.value?.stage ?? "";
  if (/[ぁ-んァ-ヶ一-龠]/.test(stage)) return stage;
  return (
    STAGE_LABELS.find(([pattern]) => pattern.test(stage))?.[1] ??
    "準備しています"
  );
});
// 読み込みは途中の割合が分からないので、止まって見える % の代わりに、動く棒と経過秒数を出す
const loadingModel = computed(() =>
  /^preload|initializ/i.test(backendProgress.value?.stage ?? ""),
);
const startedAt = ref(0);
const elapsedSeconds = ref(0);
const isShowProgress = ref<boolean>(false);
const isDeterminate = ref<boolean>(false);

let timeoutId: ReturnType<typeof setTimeout>;
let backendPollTimer: ReturnType<typeof setInterval> | undefined;
let backendPollInFlight = false;

const pollBackendProgress = async () => {
  if (backendPollInFlight || activeEngineUrl.value == undefined) return;
  backendPollInFlight = true;
  try {
    const result = await fetchIrodoriStatus(activeEngineUrl.value, 2000);
    if (
      result.progress?.active === true &&
      typeof result.progress.percent === "number" &&
      typeof result.progress.stage === "string"
    ) {
      backendProgress.value = {
        active: true,
        percent: Math.max(0, Math.min(100, result.progress.percent)),
        stage: result.progress.stage,
      };
    } else {
      backendProgress.value = undefined;
    }
  } catch {
    // Engine startup/restarts must not interrupt normal generation progress.
  } finally {
    backendPollInFlight = false;
  }
};

const startBackendPolling = () => {
  if (backendPollTimer != undefined) return;
  startedAt.value = Date.now();
  elapsedSeconds.value = 0;
  void pollBackendProgress();
  backendPollTimer = setInterval(() => {
    elapsedSeconds.value = Math.floor((Date.now() - startedAt.value) / 1000);
    void pollBackendProgress();
  }, 500);
};

const stopBackendPolling = () => {
  if (backendPollTimer != undefined) clearInterval(backendPollTimer);
  backendPollTimer = undefined;
  backendProgress.value = undefined;
};

const deferredProgressStart = () => {
  // 3秒待ってから表示する
  timeoutId = setTimeout(() => {
    isShowProgress.value = true;
    startBackendPolling();
  }, 3000);
};

watch(progress, (newValue, oldValue) => {
  if (newValue === -1) {
    // → 非表示
    clearTimeout(timeoutId);
    isShowProgress.value = false;
    stopBackendPolling();
  } else if (oldValue === -1 && newValue <= 1) {
    // 非表示 → 処理中
    deferredProgressStart();
    isDeterminate.value = false;
  } else if (oldValue !== -1 && 0 < newValue) {
    // 処理中 → 処理中(0%より大きな値)
    // 0 < value <= 1の間のみ進捗を%で表示する
    isDeterminate.value = true;
  }
});

onUnmounted(() => {
  clearTimeout(timeoutId);
  stopBackendPolling();
});

const formattedProgress = computed(() =>
  (displayProgress.value * 100).toFixed(),
);
const displayProgress = computed(() =>
  backendProgress.value?.active === true
    ? backendProgress.value.percent / 100
    : progress.value,
);
</script>

<style lang="scss" scoped>
@use "@/styles/colors" as colors;

.progress {
  background-color: rgba(colors.$display-rgb, 0.15);
  position: absolute;
  inset: 0;
  z-index: 10;
  display: flex;
  text-align: center;
  align-items: center;
  justify-content: center;

  > div {
    color: colors.$display;
    background: colors.$surface;
    width: 200px;
    border-radius: 6px;
    padding: 14px 48px;
  }

  > .loading-model {
    width: 380px;
    padding: 22px 28px;
  }
}

.loading-title {
  margin-bottom: 14px;
  font-weight: 700;
}
.loading-note {
  margin-top: 14px;
  font-size: 0.85rem;
  line-height: 1.6;
}
.loading-elapsed {
  margin-top: 6px;
  font-size: 0.8rem;
  opacity: 0.7;
  font-variant-numeric: tabular-nums;
}
</style>
