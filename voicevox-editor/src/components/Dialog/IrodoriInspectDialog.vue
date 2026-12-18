<template>
  <QDialog
    v-model="dialogOpened"
    :maximized="maximized"
    transitionShow="fade"
    transitionHide="fade"
    class="irodori-inspect-dialog"
  >
    <QCard class="inspect-card column no-wrap">
      <!-- ヘッダ -->
      <QBar class="inspect-header row items-center no-wrap">
        <QIcon name="speed" size="20px" class="q-mr-xs" />
        <span class="text-weight-bold">速度検証・語彙確認</span>
        <QBadge v-if="speakerLabel" outline color="primary" class="q-ml-sm">
          {{ speakerLabel }}
        </QBadge>
        <QBadge
          v-if="currentModelShort"
          outline
          color="secondary"
          class="q-ml-xs"
        >
          {{ currentModelShort }}
        </QBadge>
        <QSpace />
        <QBtn
          flat
          dense
          round
          :icon="maximized ? 'close_fullscreen' : 'open_in_full'"
          :aria-label="maximized ? '元のサイズに戻す' : '最大化'"
          @click="maximized = !maximized"
        />
        <QBtn
          flat
          dense
          round
          icon="close"
          aria-label="閉じる"
          @click="dialogOpened = false"
        />
      </QBar>

      <QSeparator />

      <QCardSection class="inspect-body col scroll q-gutter-md">
        <!-- 対象テキストと実行バー -->
        <div class="inspect-section">
          <div class="row items-center justify-between q-mb-xs">
            <div class="section-title">検証対象テキスト</div>
            <div class="row items-center q-gutter-xs">
              <QBtn
                dense
                unelevated
                color="primary"
                icon="play_arrow"
                label="このテキストで速度検証を実行"
                :loading="benchmarking"
                :disable="benchmarking || !draftText.trim() || !endpoint"
                @click="runBenchmark"
              />
              <QBtn
                v-if="lastBenchmarkUrl"
                dense
                outline
                color="primary"
                :icon="isPlayingPreview ? 'stop' : 'volume_up'"
                :label="isPlayingPreview ? '停止' : '試聴'"
                @click="togglePreviewAudio"
              />
              <QBtn
                dense
                flat
                icon="refresh"
                label="最新計測を取得"
                :disable="loadingTimings || !endpoint"
                @click="loadTimings"
              />
            </div>
          </div>
          <QInput
            v-model="draftText"
            outlined
            dense
            autogrow
            type="textarea"
            rows="2"
            placeholder="検証するセリフを入力（| で手動区切りも試せます）"
            hideBottomSpace
          />
          <div
            class="row items-center q-gutter-sm q-mt-xs text-caption muted-text"
          >
            <span>文字数: {{ draftText.length }}</span>
            <span>ステップ数: {{ effectiveSteps }}</span>
            <span v-if="effectiveTokenSplit === 'off'">語彙分割: 使わない</span>
            <span v-else>語彙分割: 使う</span>
            <span v-if="draftText !== originalLineText" class="text-warning">
              ※ 履歴・編集テキストを表示中（元のセリフは変更されません）
            </span>
            <QBtn
              v-if="originalLineText && draftText !== originalLineText"
              flat
              dense
              size="xs"
              color="primary"
              label="元のセリフに戻す"
              @click="draftText = originalLineText"
            />
          </div>
        </div>

        <QBanner
          v-if="errorMessage"
          dense
          rounded
          class="bg-negative text-white"
        >
          {{ errorMessage }}
        </QBanner>

        <!-- セクション 1: 速度検証（横長色分けグラフ＋秒/ms詳細） -->
        <div class="inspect-section">
          <div class="row items-center justify-between q-mb-sm">
            <div class="section-title">速度検証（フェーズ別内訳）</div>
            <div v-if="activeTiming" class="row items-center q-gutter-xs">
              <QBadge v-if="activeTiming.backend" color="primary" outline>
                {{ activeTiming.backend }}
              </QBadge>
              <QBadge
                v-if="activeTiming.codecDecoder"
                color="secondary"
                outline
              >
                {{ activeTiming.codecDecoder }}
              </QBadge>
              <QBadge v-if="activeTiming.steps != null" color="info" outline>
                steps={{ activeTiming.steps }}
              </QBadge>
              <QBadge v-if="activeTiming.continuation" color="purple" outline>
                続き生成
              </QBadge>
              <QBadge
                v-if="cudaGraphSummary"
                :color="cudaGraphSummary.color"
                :outline="cudaGraphSummary.state !== 'replay'"
                data-testid="irodori-cuda-graph-badge"
              >
                <QIcon
                  :name="cudaGraphSummary.icon"
                  size="13px"
                  class="q-mr-xs"
                />
                {{ cudaGraphSummary.label }}
                <QTooltip>{{ cudaGraphSummary.tooltip }}</QTooltip>
              </QBadge>
            </div>
          </div>

          <template v-if="activeTiming">
            <!-- 横長スタックバーグラフ -->
            <div
              class="phase-bar-track"
              role="img"
              :aria-label="`合計 ${formatSec(activeTiming.totalMs)}秒`"
            >
              <div
                v-for="seg in barSegments"
                :key="seg.key"
                class="phase-bar-seg"
                :class="`phase-${seg.key}`"
                :style="{ width: `${seg.pct}%` }"
                :title="`${seg.label}: ${formatSec(seg.ms)} s (${seg.ms.toFixed(1)} ms / ${seg.pct.toFixed(1)}%)`"
              >
                <span v-if="seg.pct >= 11" class="phase-bar-label">
                  {{ seg.label }} {{ Math.round(seg.pct) }}%
                </span>
              </div>
            </div>

            <!-- グラフ直下のフェーズ詳細（秒 + ms 表記） -->
            <div class="phase-cards q-mt-sm">
              <div
                v-for="seg in barSegments"
                :key="seg.key"
                class="phase-card"
                :class="`phase-border-${seg.key}`"
              >
                <div class="row items-center justify-between no-wrap">
                  <div class="row items-center no-wrap q-gutter-xs">
                    <span class="phase-dot" :class="`phase-${seg.key}`" />
                    <span class="phase-card-name">{{ seg.label }}</span>
                    <QIcon
                      v-if="seg.graphMark"
                      :name="seg.graphMark.icon"
                      :class="`graph-mark-${seg.graphMark.state}`"
                      size="16px"
                    >
                      <QTooltip>{{ seg.graphMark.text }}</QTooltip>
                    </QIcon>
                  </div>
                  <span class="phase-card-pct">{{ seg.pct.toFixed(1) }}%</span>
                </div>
                <div class="phase-card-time q-mt-xs">
                  <span class="phase-sec">{{ formatSec(seg.ms) }} s</span>
                  <span class="phase-ms">({{ seg.ms.toFixed(1) }} ms)</span>
                </div>
                <div
                  v-if="seg.details.length > 0"
                  class="phase-card-details q-mt-xs"
                >
                  <span
                    v-for="(d, idx) in seg.details"
                    :key="`${d.name}-${idx}`"
                    class="detail-chip"
                  >
                    {{ d.name }}: {{ d.ms.toFixed(1) }}ms
                  </span>
                </div>
                <div
                  v-if="cudaGraphParts[seg.key]?.length"
                  class="phase-card-graph q-mt-xs"
                  data-testid="irodori-cuda-graph-phase"
                >
                  <div class="phase-card-graph-title">CUDA Graph</div>
                  <div
                    v-for="part in cudaGraphParts[seg.key]"
                    :key="part.name"
                    class="graph-row"
                    :class="`graph-row-${part.state}`"
                  >
                    <QIcon :name="part.icon" size="14px" />
                    <span class="graph-row-label">{{ part.label }}</span>
                    <span class="graph-row-status">{{ part.statusText }}</span>
                    <QTooltip>{{ part.tooltip }}</QTooltip>
                  </div>
                </div>
              </div>
            </div>

            <!-- 合計・RTF・VRAM サマリー -->
            <div class="summary-strip q-mt-sm">
              <div class="summary-item">
                <span class="summary-label">合計時間</span>
                <span class="summary-val">
                  {{ formatSec(activeTiming.totalMs) }} s
                  <small>({{ activeTiming.totalMs.toFixed(1) }} ms)</small>
                </span>
              </div>
              <div v-if="activeTiming.audioSec != null" class="summary-item">
                <span class="summary-label">生成音声長</span>
                <span class="summary-val">
                  {{ activeTiming.audioSec.toFixed(2) }} s
                </span>
              </div>
              <div v-if="activeTiming.rtf != null" class="summary-item">
                <span class="summary-label">RTF / 速度比</span>
                <span class="summary-val">
                  {{ activeTiming.rtf.toFixed(3) }}x
                  <small v-if="activeTiming.rtf > 0">
                    (実時間の {{ (1 / activeTiming.rtf).toFixed(1) }} 倍速)
                  </small>
                </span>
              </div>
              <div
                v-if="cudaGraphSummary"
                class="summary-item cuda-graph-summary"
              >
                <span class="summary-label">CUDA Graph</span>
                <span class="summary-val row items-center no-wrap">
                  <QIcon
                    :name="cudaGraphSummary.icon"
                    :class="`graph-mark-${cudaGraphSummary.state}`"
                    size="18px"
                    class="q-mr-xs"
                  />
                  {{ cudaGraphSummary.headline }}
                </span>
                <div
                  v-if="cudaGraphParts.other?.length"
                  class="phase-card-graph"
                >
                  <div
                    v-for="part in cudaGraphParts.other"
                    :key="part.name"
                    class="graph-row"
                    :class="`graph-row-${part.state}`"
                  >
                    <QIcon :name="part.icon" size="14px" />
                    <span class="graph-row-label">{{ part.label }}</span>
                    <span class="graph-row-status">{{ part.statusText }}</span>
                  </div>
                </div>
                <small
                  v-if="cudaGraphSummary.totalParts > 0"
                  class="summary-note"
                >
                  {{ IRODORI_CUDA_GRAPH_LEGEND }}
                </small>
              </div>
              <div v-if="activeTiming.vram" class="summary-item">
                <span class="summary-label">VRAM</span>
                <span class="summary-val">
                  エンジン {{ mbToGb(activeTiming.vram.reservedMb) }} GB
                  <small>
                    / 確保中 {{ mbToGb(activeTiming.vram.allocMb) }} GB / 最大
                    {{ mbToGb(activeTiming.vram.peakMb) }} GB
                  </small>
                </span>
              </div>
            </div>

            <!-- 計測履歴切替 -->
            <div v-if="timingItems.length > 1" class="history-strip q-mt-sm">
              <span class="history-label">履歴:</span>
              <button
                v-for="{ item, graphMark } in timingHistory"
                :key="item.id"
                type="button"
                class="history-pill"
                :class="{ active: item.id === activeTiming.id }"
                :title="item.text"
                @click="selectTimingItem(item)"
              >
                <QIcon
                  v-if="graphMark"
                  :name="graphMark.icon"
                  :class="`graph-mark-${graphMark.state}`"
                  size="13px"
                />
                #{{ item.id }} {{ formatSec(item.totalMs) }}s ({{
                  Math.round(item.totalMs)
                }}ms) · {{ item.text.length }}字
              </button>
            </div>
          </template>
          <div v-else class="empty-box">
            まだ計測結果がありません。「このテキストで速度検証を実行」を押すか、エディタでセリフを生成してください。
          </div>
        </div>

        <!-- セクション 2: 語彙・トークン確認 -->
        <div class="inspect-section">
          <div class="row items-center justify-between q-mb-sm">
            <div class="row items-center q-gutter-sm">
              <div class="section-title">語彙・トークン確認</div>
              <QBadge v-if="tokenResult" outline color="primary">
                {{ finalTokenCount }} トークン
              </QBadge>
              <QBadge v-if="v5BucketSize != null" outline color="info">
                v5 bucket {{ v5BucketSize }}
              </QBadge>
              <QBadge
                v-if="changedTokenCount > 0"
                color="orange-8"
                textColor="white"
              >
                分割 {{ changedTokenCount }} トークン
              </QBadge>
            </div>
            <div class="row items-center q-gutter-sm">
              <QToggle
                v-model="applyReading"
                dense
                size="sm"
                label="読み辞書・英語変換を適用"
              />
              <QToggle
                v-model="showScores"
                dense
                size="sm"
                label="出現度スコア表示"
              />
            </div>
          </div>

          <!-- 読み変換後テキスト（元テキストと異なる場合） -->
          <div
            v-if="preparedText && preparedText !== draftText"
            class="prepared-box q-mb-sm"
          >
            <span class="prepared-label">モデルに渡る読み:</span>
            <span class="prepared-text">{{ preparedText }}</span>
          </div>

          <!-- 凡例 -->
          <div class="token-legend q-mb-sm">
            <span class="legend-item">
              <span class="legend-swatch swatch-normal" />通常トークン
            </span>
            <span class="legend-item">
              <span class="legend-swatch swatch-split" />分割されたトークン
            </span>
            <span class="legend-item">
              <span class="legend-swatch swatch-tag" />演技タグ
            </span>
            <span class="legend-item">
              <span class="legend-swatch swatch-mark" />手動区切り (|)
            </span>
            <span v-if="tokenResponse" class="legend-meta">
              トークナイザ:
              {{
                tokenResponse.source === "model"
                  ? "読み込み中モデル"
                  : "既定フォールバック"
              }}
              <template v-if="tokenResponse.listed">
                · v5分け方辞書適用</template
              >
              <template
                v-else-if="
                  tokenResponse.applies && tokenResponse.threshold != null
                "
              >
                · 境目 {{ tokenResponse.threshold }}
              </template>
              <template v-if="tokenResponse.bunsetsu"> · 文節分割ON</template>
            </span>
          </div>

          <div v-if="loadingTokens" class="empty-box">トークンを解析中...</div>
          <template v-else-if="tokenResult">
            <!-- 分割後（モデル入力）トークン一覧 -->
            <div class="token-list">
              <template
                v-for="(tok, idx) in tokenResult.tokens"
                :key="`tok-${idx}`"
              >
                <span
                  v-if="tok.split"
                  class="token-chip token-manual-split"
                  title="手動区切り (|)"
                >
                  |
                </span>
                <span
                  v-else
                  class="token-chip"
                  :class="{
                    'token-changed': tok.changed,
                    'token-tag': tok.tag,
                  }"
                  :title="tokenTooltip(tok)"
                >
                  <span class="token-text">{{
                    formatTokenText(tok.text)
                  }}</span>
                  <span v-if="showScores" class="token-score">
                    {{ tok.score.toFixed(1) }}
                  </span>
                </span>
              </template>
            </div>

            <!-- 分割が発生している場合は分割前トークンも並べて比較 -->
            <div v-if="hasSplitDiff" class="q-mt-md">
              <div class="sub-title q-mb-xs">
                分割前（元トークン: {{ originalTokenCount }} →
                {{ finalTokenCount }}、赤枠が分割対象）
              </div>
              <div class="token-list token-list-orig">
                <template
                  v-for="(tok, idx) in tokenResult.original"
                  :key="`orig-${idx}`"
                >
                  <span
                    v-if="tok.split"
                    class="token-chip token-manual-split"
                    title="手動区切り (|)"
                  >
                    |
                  </span>
                  <span
                    v-else
                    class="token-chip"
                    :class="{
                      'token-low': tok.low,
                      'token-tag': tok.tag,
                    }"
                    :title="tokenTooltip(tok)"
                  >
                    <span class="token-text">{{
                      formatTokenText(tok.text)
                    }}</span>
                    <span v-if="showScores" class="token-score">
                      {{ tok.score.toFixed(1) }}
                    </span>
                  </span>
                </template>
              </div>
            </div>
          </template>
          <div v-else class="empty-box">
            テキストを入力するとトークン分割を表示します。
          </div>
        </div>
      </QCardSection>
    </QCard>
  </QDialog>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { useStore } from "@/store";
import type { AudioKey } from "@/type/preload";
import {
  closeIrodoriInspectDialog,
  IRODORI_DEFAULT_CFG_CAPTION,
  IRODORI_DEFAULT_CFG_STYLE,
  IRODORI_DEFAULT_CFG_TAG,
  IRODORI_DEFAULT_CFG_TEXT,
  IRODORI_DEFAULT_CFG_VOICE,
  IRODORI_DEFAULT_ENGLISH_SPACING,
  IRODORI_DEFAULT_KANA_STYLE,
  IRODORI_DEFAULT_SCHEDULE,
  IRODORI_DEFAULT_SEED,
  IRODORI_DEFAULT_SPEAKER_STRENGTH,
  IRODORI_DEFAULT_TOKEN_SPLIT,
  irodoriDefaultCfgRange,
  irodoriDefaultCfgSpeaker,
  irodoriDefaultEnglishReading,
  irodoriDefaultSteps,
  IRODORI_CUDA_GRAPH_LEGEND,
  irodoriCudaGraphPartView,
  irodoriCudaGraphSummary,
  type IrodoriCudaGraphPartView,
  irodoriInspectAudioKey,
  irodoriV5,
  type IrodoriTimingRecord,
  type IrodoriTokenItem,
  type IrodoriTokenizeResponse,
} from "@/domain/irodori";
import {
  fetchIrodoriTimings,
  fetchIrodoriTokens,
  irodoriRequest,
} from "@/helpers/irodoriEngine";
import { engineEndpoint } from "@/helpers/asrTimelineCache";

const store = useStore();

const maximized = ref(false);
const draftText = ref("");
const applyReading = ref(true);
const showScores = ref(false);
const loadingTimings = ref(false);
const loadingTokens = ref(false);
const benchmarking = ref(false);
const errorMessage = ref("");

const timingItems = ref<IrodoriTimingRecord[]>([]);
const selectedTimingId = ref<number | null>(null);
const currentModel = ref<string | null>(null);
const tokenResponse = ref<IrodoriTokenizeResponse | null>(null);

const lastBenchmarkUrl = ref<string | null>(null);
const isPlayingPreview = ref(false);
let previewAudio: HTMLAudioElement | null = null;
let tokenizeTimer: number | undefined;

const dialogOpened = computed({
  get: () => irodoriInspectAudioKey.value != null,
  set: (val: boolean) => {
    if (!val) {
      stopPreviewAudio();
      closeIrodoriInspectDialog();
    }
  },
});

const targetAudioKey = computed<AudioKey | undefined>(
  () => (irodoriInspectAudioKey.value as AudioKey | null) ?? undefined,
);

const audioItem = computed(() =>
  targetAudioKey.value != undefined
    ? store.state.audioItems[targetAudioKey.value]
    : undefined,
);

const originalLineText = computed(() => audioItem.value?.text ?? "");

const endpoint = computed(() => {
  const engineId = audioItem.value?.voice.engineId ?? store.state.engineIds[0];
  if (!engineId) return undefined;
  return engineEndpoint(store.state, engineId);
});

const speakerLabel = computed(() => {
  const voice = audioItem.value?.voice;
  if (!voice) return "";
  return (
    store.getters.CHARACTER_INFO(voice.engineId, voice.styleId)?.metas
      .speakerName ?? ""
  );
});

const currentModelShort = computed(() => {
  const m = currentModel.value;
  if (!m) return "";
  const parts = m.split("/");
  return parts[parts.length - 1] || m;
});

const effectiveSteps = computed(
  () => audioItem.value?.irodori?.steps ?? irodoriDefaultSteps.value,
);

const effectiveTokenSplit = computed(
  () => audioItem.value?.irodori?.tokenSplit ?? IRODORI_DEFAULT_TOKEN_SPLIT,
);

const activeTiming = computed<IrodoriTimingRecord | undefined>(() => {
  if (timingItems.value.length === 0) return undefined;
  if (selectedTimingId.value != null) {
    const found = timingItems.value.find(
      (x) => x.id === selectedTimingId.value,
    );
    if (found) return found;
  }
  return timingItems.value[0];
});

const cudaGraphSummary = computed(() =>
  irodoriCudaGraphSummary(activeTiming.value?.cudaGraph),
);

/** 段階（言語予測・生成など）ごとの CUDA Graph の処理。段階の分からないものは other。 */
const cudaGraphParts = computed(() => {
  const byPhase: Record<string, IrodoriCudaGraphPartView[]> = {};
  const graph = activeTiming.value?.cudaGraph;
  if (!graph?.enabled) return byPhase;
  for (const part of graph.parts) {
    const view = irodoriCudaGraphPartView(part);
    const key = view.phase ?? "other";
    (byPhase[key] ??= []).push(view);
  }
  return byPhase;
});

/** 段階の名前の横に出す印（1 つでも初回記録なら ●、全部リプレイなら ⚡）。 */
function cudaGraphPhaseMark(
  phase: string,
): { icon: string; state: string; text: string } | undefined {
  const parts = cudaGraphParts.value[phase];
  if (!parts?.length) return undefined;
  if (parts.some((p) => p.state === "capture")) {
    return {
      icon: "radio_button_checked",
      state: "capture",
      text: "この段階に初回記録あり（次からリプレイ）",
    };
  }
  if (parts.every((p) => p.state === "replay")) {
    return { icon: "bolt", state: "replay", text: "この段階はリプレイ" };
  }
  if (parts.some((p) => p.state === "mixed" || p.state === "replay")) {
    return { icon: "bolt", state: "partial", text: "この段階は一部リプレイ" };
  }
  return undefined;
}

/** 履歴のボタンに出す印（リプレイ ⚡・初回記録 ●）。 */
function historyGraphMark(
  item: IrodoriTimingRecord,
): { icon: string; state: string } | undefined {
  const summary = irodoriCudaGraphSummary(item.cudaGraph);
  if (!summary) return undefined;
  if (summary.state === "capture" || summary.state === "replay") {
    return { icon: summary.icon, state: summary.state };
  }
  if (summary.state === "partial") return { icon: "bolt", state: "partial" };
  return undefined;
}

const timingHistory = computed(() =>
  timingItems.value.map((item) => ({
    item,
    graphMark: historyGraphMark(item),
  })),
);

const barSegments = computed(() => {
  const rec = activeTiming.value;
  if (!rec) return [];
  const total = Math.max(
    rec.groups.reduce((acc, g) => acc + g.ms, 0),
    rec.totalMs,
    0.1,
  );
  return rec.groups.map((g) => ({
    ...g,
    pct: Math.max(0, (g.ms / total) * 100),
    graphMark: cudaGraphPhaseMark(g.key),
  }));
});

const tokenResult = computed(() => tokenResponse.value?.results[0]);
const preparedText = computed(
  () => tokenResponse.value?.preparedTexts?.[0] ?? "",
);

const finalTokenCount = computed(
  () => (tokenResult.value?.tokens ?? []).filter((t) => !t.split).length,
);

const originalTokenCount = computed(
  () => (tokenResult.value?.original ?? []).filter((t) => !t.split).length,
);

const changedTokenCount = computed(
  () =>
    (tokenResult.value?.tokens ?? []).filter((t) => !t.split && t.changed)
      .length,
);

const hasSplitDiff = computed(() => {
  if (!tokenResult.value) return false;
  if (changedTokenCount.value > 0) return true;
  return originalTokenCount.value !== finalTokenCount.value;
});

const v5BucketSize = computed<number | null>(() => {
  if (!irodoriV5.value || !tokenResult.value) return null;
  const n = finalTokenCount.value;
  for (const b of [32, 64, 128, 256, 512, 1024]) {
    if (n <= b) return b;
  }
  return 1024;
});

function selectTimingItem(item: IrodoriTimingRecord) {
  selectedTimingId.value = item.id;
  if (item.text && draftText.value !== item.text) {
    draftText.value = item.text;
    window.clearTimeout(tokenizeTimer);
    void loadTokens();
  }
}

function formatSec(ms: number): string {
  return (ms / 1000).toFixed(3);
}

function mbToGb(mb: number): string {
  return (mb / 1024).toFixed(2);
}

function formatTokenText(text: string): string {
  return text === " " ? "␣" : text.replace(/ /g, "␣");
}

function tokenTooltip(
  tok: Extract<IrodoriTokenItem, { split?: false }>,
): string {
  const parts = [`ID: ${tok.id}`, `出現度: ${tok.score.toFixed(2)}`];
  if (tok.tag) parts.push("演技タグ");
  if (tok.changed) {
    parts.push(tok.from ? `分割元: 「${tok.from}」` : "分割されたトークン");
  }
  if (tok.low) parts.push("語彙分割の対象");
  return parts.join(" / ");
}

function stopPreviewAudio() {
  if (previewAudio) {
    previewAudio.pause();
    previewAudio.currentTime = 0;
    previewAudio = null;
  }
  isPlayingPreview.value = false;
}

function togglePreviewAudio() {
  if (!lastBenchmarkUrl.value) return;
  if (isPlayingPreview.value) {
    stopPreviewAudio();
    return;
  }
  stopPreviewAudio();
  const audio = new Audio(lastBenchmarkUrl.value);
  previewAudio = audio;
  isPlayingPreview.value = true;
  audio.onended = () => {
    isPlayingPreview.value = false;
  };
  audio.onerror = () => {
    isPlayingPreview.value = false;
  };
  void audio.play().catch(() => {
    isPlayingPreview.value = false;
  });
}

async function loadTimings() {
  if (!endpoint.value) return;
  loadingTimings.value = true;
  try {
    const res = await fetchIrodoriTimings(endpoint.value);
    timingItems.value = res.items;
    currentModel.value = res.model;
    // 対象テキストに一致する最新計測があれば優先して選択
    const exact = res.items.find((x) => x.text === draftText.value.trim());
    selectedTimingId.value = exact?.id ?? res.items[0]?.id ?? null;
  } catch (err) {
    errorMessage.value =
      err instanceof Error ? err.message : "計測履歴の取得に失敗しました";
  } finally {
    loadingTimings.value = false;
  }
}

async function loadTokens() {
  if (!endpoint.value) return;
  const text = draftText.value;
  if (!text.trim()) {
    tokenResponse.value = null;
    return;
  }
  loadingTokens.value = true;
  try {
    const line = audioItem.value?.irodori;
    tokenResponse.value = await fetchIrodoriTokens(endpoint.value, {
      texts: [text],
      apply_reading: applyReading.value,
      english_reading: line?.englishReading ?? irodoriDefaultEnglishReading(),
      english_spacing: line?.englishSpacing ?? IRODORI_DEFAULT_ENGLISH_SPACING,
      kana_style: line?.kanaStyle ?? IRODORI_DEFAULT_KANA_STYLE,
      token_split: line?.tokenSplit ?? IRODORI_DEFAULT_TOKEN_SPLIT,
    });
  } catch (err) {
    errorMessage.value =
      err instanceof Error ? err.message : "語彙確認に失敗しました";
  } finally {
    loadingTokens.value = false;
  }
}

async function runBenchmark() {
  if (!endpoint.value || !draftText.value.trim()) return;
  const voice = audioItem.value?.voice;
  if (!voice) return;
  benchmarking.value = true;
  errorMessage.value = "";
  stopPreviewAudio();
  try {
    const line = audioItem.value?.irodori;
    const isV5 = irodoriV5.value;
    const query: Record<string, unknown> = {
      accent_phrases: [],
      speedScale: audioItem.value?.query?.speedScale ?? 1.0,
      pitchScale: 0.0,
      intonationScale: 1.0,
      volumeScale: 1.0,
      prePhonemeLength: 0.1,
      postPhonemeLength: 0.1,
      outputSamplingRate: 48000,
      outputStereo: false,
      kana: draftText.value,
      irodori_text: draftText.value,
      irodori_steps: line?.steps ?? irodoriDefaultSteps.value,
      irodori_schedule: line?.schedule ?? IRODORI_DEFAULT_SCHEDULE,
      irodori_seed: line?.seed ?? IRODORI_DEFAULT_SEED,
      irodori_seconds: line?.seconds ?? null,
      irodori_cfg_text: line?.cfgText ?? IRODORI_DEFAULT_CFG_TEXT,
      irodori_cfg_caption: line?.cfgCaption ?? IRODORI_DEFAULT_CFG_CAPTION,
      irodori_cfg_speaker: line?.cfgSpeaker ?? irodoriDefaultCfgSpeaker(isV5),
      irodori_cfg_voice: line?.cfgVoice ?? IRODORI_DEFAULT_CFG_VOICE,
      irodori_cfg_style: line?.cfgStyle ?? IRODORI_DEFAULT_CFG_STYLE,
      irodori_cfg_tag: line?.cfgTag ?? IRODORI_DEFAULT_CFG_TAG,
      irodori_cfg_range: line?.cfgRange ?? irodoriDefaultCfgRange(isV5),
      irodori_speaker_strength:
        line?.speakerStrength ?? IRODORI_DEFAULT_SPEAKER_STRENGTH,
      irodori_english_reading:
        line?.englishReading ?? irodoriDefaultEnglishReading(),
      irodori_english_spacing:
        line?.englishSpacing ?? IRODORI_DEFAULT_ENGLISH_SPACING,
      irodori_kana_style: line?.kanaStyle ?? IRODORI_DEFAULT_KANA_STYLE,
      irodori_token_split: line?.tokenSplit ?? IRODORI_DEFAULT_TOKEN_SPLIT,
    };
    if (line?.voiceCaption) query.irodori_voice_caption = line.voiceCaption;
    if (line?.styleCaption) query.irodori_style_caption = line.styleCaption;
    if (line?.caption) query.irodori_caption = line.caption;

    const response = await irodoriRequest(
      endpoint.value,
      `/synthesis?speaker=${encodeURIComponent(String(voice.styleId))}`,
      {
        method: "POST",
        body: query,
        timeoutMs: 120000,
      },
    );
    if (!response.ok) {
      throw new Error(
        `合成に失敗しました (${response.status}): ${await response.text()}`,
      );
    }
    const blob = await response.blob();
    if (lastBenchmarkUrl.value) {
      URL.revokeObjectURL(lastBenchmarkUrl.value);
    }
    lastBenchmarkUrl.value = URL.createObjectURL(blob);
    await loadTimings();
    // 最新の計測結果を選択
    if (timingItems.value.length > 0) {
      selectedTimingId.value = timingItems.value[0].id;
    }
  } catch (err) {
    errorMessage.value =
      err instanceof Error ? err.message : "速度検証に失敗しました";
  } finally {
    benchmarking.value = false;
  }
}

watch(dialogOpened, (opened) => {
  if (!opened) return;
  errorMessage.value = "";
  draftText.value = originalLineText.value;
  void loadTimings();
  void loadTokens();
});

watch([draftText, applyReading], () => {
  if (!dialogOpened.value) return;
  window.clearTimeout(tokenizeTimer);
  tokenizeTimer = window.setTimeout(() => {
    void loadTokens();
  }, 200);
});

onBeforeUnmount(() => {
  window.clearTimeout(tokenizeTimer);
  stopPreviewAudio();
  if (lastBenchmarkUrl.value) {
    URL.revokeObjectURL(lastBenchmarkUrl.value);
  }
});
</script>

<style scoped lang="scss">
.inspect-card {
  width: min(960px, 94vw);
  max-width: 96vw;
  max-height: 90vh;
  background: var(--color-background);
  color: var(--color-display);
}

.inspect-header {
  min-height: 44px;
  padding: 0 12px;
  background: var(--color-surface);
}

.inspect-body {
  padding: 16px;
}

.inspect-section {
  background: var(--color-surface);
  border: 1px solid rgba(128, 128, 128, 0.22);
  border-radius: 10px;
  padding: 14px 16px;
}

.section-title {
  font-size: 0.95rem;
  font-weight: 700;
}

.sub-title {
  font-size: 0.8rem;
  font-weight: 600;
  opacity: 0.85;
}

.muted-text {
  opacity: 0.78;
}

.empty-box {
  padding: 16px;
  text-align: center;
  opacity: 0.72;
  font-size: 0.88rem;
  border: 1px dashed rgba(128, 128, 128, 0.3);
  border-radius: 8px;
}

/* 横長色分けグラフ */
.phase-bar-track {
  display: flex;
  width: 100%;
  height: 36px;
  border-radius: 8px;
  overflow: hidden;
  background: rgba(128, 128, 128, 0.14);
}

.phase-bar-seg {
  display: flex;
  align-items: center;
  justify-content: center;
  min-width: 2px;
  transition: width 0.25s ease;
  color: #fff;
  font-size: 0.78rem;
  font-weight: 700;
  white-space: nowrap;
  overflow: hidden;
  padding: 0 4px;
  text-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
}

.phase-preprocess {
  background: #3b82f6;
}
.phase-duration {
  background: #10b981;
}
.phase-generate {
  background: #8b5cf6;
}
.phase-decode {
  background: #f59e0b;
}

.phase-border-preprocess {
  border-left: 4px solid #3b82f6;
}
.phase-border-duration {
  border-left: 4px solid #10b981;
}
.phase-border-generate {
  border-left: 4px solid #8b5cf6;
}
.phase-border-decode {
  border-left: 4px solid #f59e0b;
}

.phase-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}

.phase-cards {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
}

@media (max-width: 720px) {
  .phase-cards {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

.phase-card {
  background: var(--color-background);
  border: 1px solid rgba(128, 128, 128, 0.2);
  border-radius: 8px;
  padding: 10px 12px;
}

.phase-card-name {
  font-size: 0.85rem;
  font-weight: 700;
}

.phase-card-pct {
  font-size: 0.78rem;
  opacity: 0.72;
  font-variant-numeric: tabular-nums;
}

.phase-card-time {
  font-variant-numeric: tabular-nums;
  display: flex;
  align-items: baseline;
  gap: 6px;
  flex-wrap: wrap;
}

.phase-sec {
  font-size: 1.05rem;
  font-weight: 700;
}

.phase-ms {
  font-size: 0.82rem;
  opacity: 0.8;
}

.phase-card-details {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.detail-chip {
  font-size: 0.7rem;
  padding: 1px 5px;
  border-radius: 4px;
  background: rgba(128, 128, 128, 0.14);
  font-variant-numeric: tabular-nums;
}

.phase-card-graph {
  display: flex;
  flex-direction: column;
  gap: 3px;
}

.phase-card-graph-title {
  font-size: 0.68rem;
  opacity: 0.7;
}

.graph-row {
  display: flex;
  align-items: center;
  gap: 4px;
  font-size: 0.74rem;
  padding: 2px 6px;
  border-radius: 4px;
  border-left: 3px solid transparent;
}

.graph-row-label {
  flex: 1 1 auto;
  min-width: 0;
}

.graph-row-status {
  font-weight: 700;
  white-space: nowrap;
}

.graph-row-replay {
  background: rgba(33, 186, 69, 0.16);
  border-left-color: #21ba45;
}

.graph-row-replay .q-icon,
.graph-row-mixed .q-icon,
.graph-mark-replay {
  color: #21ba45;
}

.graph-row-capture {
  background: rgba(255, 152, 0, 0.18);
  border-left-color: #ff9800;
}

.graph-row-capture .q-icon,
.graph-mark-capture {
  color: #ff9800;
}

.graph-row-mixed {
  background: rgba(255, 179, 0, 0.16);
  border-left-color: #ffb300;
}

.graph-mark-partial {
  color: #ffb300;
}

.graph-row-eager {
  background: rgba(128, 128, 128, 0.12);
  border-left-color: rgba(128, 128, 128, 0.5);
  opacity: 0.8;
}

.graph-mark-off,
.graph-mark-none,
.graph-mark-eager {
  color: rgba(128, 128, 128, 0.9);
}

.cuda-graph-summary {
  flex: 1 1 260px;
  max-width: 520px;
}

.summary-note {
  font-size: 0.68rem;
  opacity: 0.7;
  line-height: 1.35;
}

.summary-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 20px;
  padding: 10px 12px;
  border-radius: 8px;
  background: var(--color-background);
  border: 1px solid rgba(128, 128, 128, 0.18);
}

.summary-item {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.summary-label {
  font-size: 0.72rem;
  opacity: 0.72;
}

.summary-val {
  font-size: 0.9rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  small {
    font-weight: 500;
    opacity: 0.8;
  }
}

.history-strip {
  display: flex;
  align-items: center;
  gap: 6px;
  overflow-x: auto;
  padding-bottom: 2px;
}

.history-label {
  font-size: 0.75rem;
  opacity: 0.75;
  flex-shrink: 0;
}

.history-pill {
  border: 1px solid rgba(128, 128, 128, 0.3);
  background: var(--color-background);
  color: inherit;
  border-radius: 999px;
  padding: 3px 10px;
  font-size: 0.75rem;
  cursor: pointer;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}

.history-pill .q-icon {
  vertical-align: -2px;
  margin-right: 2px;
}

.history-pill.active {
  border-color: #3b82f6;
  background: rgba(59, 130, 246, 0.16);
  font-weight: 700;
}

/* 語彙・トークン表示 */
.prepared-box {
  padding: 8px 10px;
  border-radius: 6px;
  background: var(--color-background);
  border: 1px solid rgba(128, 128, 128, 0.2);
  font-size: 0.84rem;
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}

.prepared-label {
  font-weight: 700;
  opacity: 0.78;
}

.token-legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  font-size: 0.78rem;
}

.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

.legend-swatch {
  width: 12px;
  height: 12px;
  border-radius: 3px;
  display: inline-block;
}

.swatch-normal {
  background: rgba(128, 128, 128, 0.15);
  border: 1px solid rgba(128, 128, 128, 0.45);
}

.swatch-split {
  background: rgba(245, 158, 11, 0.24);
  border: 1.5px solid #d97706;
}

.swatch-tag {
  background: rgba(139, 92, 246, 0.22);
  border: 1.5px solid #7c3aed;
}

.swatch-mark {
  background: rgba(59, 130, 246, 0.22);
  border: 1.5px solid #2563eb;
}

.legend-meta {
  margin-left: auto;
  opacity: 0.75;
}

.token-list {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  padding: 10px;
  border-radius: 8px;
  background: var(--color-background);
  border: 1px solid rgba(128, 128, 128, 0.2);
}

.token-chip {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  padding: 4px 8px;
  border-radius: 6px;
  font-size: 0.88rem;
  line-height: 1.25;
  background: rgba(128, 128, 128, 0.11);
  border: 1px solid rgba(128, 128, 128, 0.32);
  cursor: default;
}

.token-chip.token-changed {
  background: rgba(245, 158, 11, 0.22);
  border: 1.5px solid #d97706;
  font-weight: 600;
}

.token-chip.token-low {
  background: rgba(239, 68, 68, 0.16);
  border: 1.5px dashed #dc2626;
}

.token-chip.token-tag {
  background: rgba(139, 92, 246, 0.2);
  border: 1.5px solid #7c3aed;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.8rem;
}

.token-chip.token-manual-split {
  background: rgba(59, 130, 246, 0.2);
  border: 1.5px solid #2563eb;
  color: #2563eb;
  font-weight: 700;
  padding: 4px 6px;
}

.token-score {
  font-size: 0.66rem;
  opacity: 0.72;
  font-variant-numeric: tabular-nums;
}
</style>
