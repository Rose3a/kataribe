<template>
  <QDialog
    v-model="dialogOpened"
    persistent
    transitionShow="jump-up"
    transitionHide="jump-down"
    class="tutorial-dialog"
  >
    <QCard class="tutorial-card column no-wrap">
      <!-- Header -->
      <div class="tutorial-header row items-center no-wrap q-px-md q-py-sm">
        <QIcon name="school" size="sm" color="primary" class="q-mr-sm" />
        <div class="col min-width-0">
          <div class="text-subtitle1 text-weight-bold ellipsis">
            kataribe チュートリアル
          </div>
          <div class="text-caption tutorial-muted">
            {{ currentStepIndex + 1 }} / {{ IRODORI_TUTORIAL_STEPS.length }} ・
            {{ currentStep.title }}
          </div>
        </div>
        <QBtn
          flat
          dense
          round
          icon="close"
          aria-label="チュートリアルを閉じる"
          @click="finishOrSkip"
        />
      </div>

      <QSeparator />

      <!-- Body -->
      <div class="tutorial-body col row no-wrap overflow-hidden">
        <!-- Chapter sidebar -->
        <aside class="tutorial-sidebar q-pa-sm scroll">
          <div
            v-for="(step, idx) in IRODORI_TUTORIAL_STEPS"
            :key="step.id"
            class="tutorial-chapter row items-center no-wrap q-pa-sm q-mb-xs"
            :class="{
              active: step.id === currentStepId,
              visited: visitedSteps.has(step.id) && step.id !== currentStepId,
            }"
            role="button"
            tabindex="0"
            @click="goToStep(step.id)"
            @keydown.enter.prevent="goToStep(step.id)"
            @keydown.space.prevent="goToStep(step.id)"
          >
            <div class="chapter-badge q-mr-sm">
              <QIcon
                v-if="visitedSteps.has(step.id) && step.id !== currentStepId"
                name="check"
                size="14px"
              />
              <span v-else>{{ idx + 1 }}</span>
            </div>
            <div class="col min-width-0">
              <div class="text-body2 ellipsis">{{ step.shortTitle }}</div>
            </div>
          </div>
        </aside>

        <QSeparator vertical class="tutorial-sidebar-divider" />

        <!-- Content pane -->
        <div class="tutorial-content col q-pa-md scroll">
          <div class="row items-center q-gutter-x-sm q-mb-xs">
            <QIcon :name="currentStep.icon" size="md" color="primary" />
            <h2 class="text-h6 text-weight-bold q-my-none">
              {{ currentStep.title }}
            </h2>
          </div>
          <p class="text-body2 tutorial-muted q-mb-md">
            {{ currentStep.summary }}
          </p>

          <!-- Step 1: Welcome -->
          <template v-if="currentStepId === 'welcome'">
            <div class="tutorial-grid q-mb-md">
              <QCard flat bordered class="q-pa-md info-card">
                <div class="row items-center q-gutter-x-xs q-mb-xs">
                  <QIcon name="edit_note" color="primary" />
                  <span class="text-weight-bold">1. セリフを入力</span>
                </div>
                <div class="text-body2">
                  中央のテキスト欄に読ませたいセリフを入力します。右下の「＋」ボタンや
                  <code>Shift+Enter</code> で行を追加できます。
                </div>
              </QCard>
              <QCard flat bordered class="q-pa-md info-card">
                <div class="row items-center q-gutter-x-xs q-mb-xs">
                  <QIcon name="face" color="primary" />
                  <span class="text-weight-bold">2. 話者を選ぶ</span>
                </div>
                <div class="text-body2">
                  行の左側アイコンや右パネルの「話者と声質」からキャラクターを選びます。初回は「つくよみちゃん」が選ばれています。
                </div>
              </QCard>
              <QCard flat bordered class="q-pa-md info-card">
                <div class="row items-center q-gutter-x-xs q-mb-xs">
                  <QIcon name="play_arrow" color="primary" />
                  <span class="text-weight-bold">3. 再生・書き出し</span>
                </div>
                <div class="text-body2">
                  <code>Ctrl+Enter</code>（またはテキスト欄の外で
                  <code>Space</code
                  >）で選択中のセリフを生成して再生します。上のツールバーから
                  WAV 書き出しができます。
                </div>
              </QCard>
            </div>
            <QBanner rounded class="tutorial-callout q-mb-md">
              <template #avatar>
                <QIcon name="touch_app" color="primary" />
              </template>
              <div class="row items-center justify-between q-gutter-sm">
                <div class="col" style="min-width: 220px">
                  <div class="text-weight-bold">
                    実際の画面を光らせて確認する
                  </div>
                  <div class="text-caption tutorial-muted">
                    入力欄・話者・再生・書き出しの位置を4ステップで順番に案内します。
                  </div>
                </div>
                <QBtn
                  color="primary"
                  unelevated
                  noCaps
                  icon="touch_app"
                  label="画面を見ながら操作を体験する（約30秒）"
                  data-testid="tutorial-start-spotlight"
                  @click="startSpotlight"
                />
              </div>
            </QBanner>
            <QBanner rounded class="tutorial-callout">
              <template #avatar>
                <QIcon name="info" color="primary" />
              </template>
              このチュートリアルは左下の「スキップ」からいつでも閉じられます。あとから見返したいときは、メニューの「設定
              → チュートリアルのおさらい」や「ヘルプ →
              チュートリアルのおさらい」から好きな章を直接開けます。
            </QBanner>
          </template>

          <!-- Step 2: Backend -->
          <template v-else-if="currentStepId === 'backend'">
            <div v-if="isRustEngine" class="tutorial-callout q-pa-sm q-mb-md">
              現在は <strong>Rust 版エンジン</strong> が使われています。
              バックエンドやモデルの切り替えは「設定 → オプション →
              使用エンジン」で Python 版に切り替えると行えます。
            </div>
            <div v-else-if="draftSettings" class="q-mb-md">
              <div class="text-caption tutorial-muted q-mb-xs">
                この PC で使えるバックエンドを選んで適用できます
              </div>
              <div class="backend-list q-gutter-y-sm q-mb-md">
                <QCard
                  v-for="item in backendCards"
                  :key="item.value"
                  flat
                  bordered
                  class="q-pa-sm select-card"
                  :class="{
                    selected: draftSettings.backend === item.value,
                    disabled: !item.available,
                  }"
                  @click="item.available && selectBackend(item.value)"
                >
                  <div class="row items-center no-wrap">
                    <QRadio
                      :modelValue="draftSettings.backend"
                      :val="item.value"
                      :disable="!item.available || busy"
                      dense
                      @update:modelValue="selectBackend(item.value)"
                    />
                    <div class="col q-ml-sm">
                      <div class="row items-center q-gutter-x-sm">
                        <span class="text-weight-bold">{{ item.label }}</span>
                        <QBadge
                          v-if="item.available"
                          color="positive"
                          label="利用可"
                        />
                        <QBadge v-else color="grey-7" label="未対応・未導入" />
                      </div>
                      <div class="text-caption tutorial-muted">
                        {{ item.description }}
                      </div>
                    </div>
                  </div>
                </QCard>
              </div>
              <div class="row items-center q-gutter-sm">
                <QBtn
                  color="primary"
                  unelevated
                  noCaps
                  label="バックエンドを適用"
                  :loading="busy"
                  :disable="busy || !hasBackendChange"
                  @click="applyCurrentDraft(false)"
                />
                <span
                  v-if="!hasBackendChange"
                  class="text-caption tutorial-muted"
                >
                  現在の設定: {{ currentBackendLabel }}
                </span>
              </div>
              <QBanner
                v-if="canInstallTriton"
                rounded
                class="tutorial-callout q-mt-md"
              >
                <template #avatar>
                  <QIcon name="bolt" color="primary" />
                </template>
                NVIDIA CUDA が使える環境では、plan 変換なしで v5 モデル（特に
                W8A8）を高速化できる「win-triton」（約 180 MB）も「設定 →
                オプション」から追加インストールできます。
              </QBanner>
              <QBanner
                v-if="canInstallTensorrt"
                rounded
                class="tutorial-callout q-mt-md"
              >
                <template #avatar>
                  <QIcon name="bolt" color="warning" />
                </template>
                NVIDIA CUDA が使えるのに TensorRT が未導入です。「設定 →
                オプション」の「TensorRT
                をインストール」ボタンを押すと、さらに高速な推論ランタイムを導入できます。
              </QBanner>
            </div>
            <div v-else class="text-caption tutorial-muted q-mb-md">
              {{ loadMessage }}
            </div>
          </template>

          <!-- Step 3: Model selection & download -->
          <template v-else-if="currentStepId === 'model'">
            <div v-if="isRustEngine" class="tutorial-callout q-pa-sm q-mb-md">
              Rust 版エンジンでは plan
              作成済みのモデルのみ利用できます。他のモデルのダウンロードは
              Python 版エンジンに切り替えて行ってください。
            </div>
            <template v-else>
              <div
                v-if="statusData?.modelInfo"
                class="tutorial-callout q-pa-sm q-mb-md row items-center q-gutter-sm"
              >
                <QIcon name="inventory_2" color="primary" size="sm" />
                <div class="col text-caption">
                  現在のモデル:
                  <strong>{{ statusData.modelInfo.source }}</strong>
                  <span v-if="statusData.modelInfo.downloaded" class="q-ml-xs">
                    （ダウンロード済み）
                  </span>
                  <span
                    v-else-if="statusData.modelInfo.kind === 'hf'"
                    class="q-ml-xs"
                  >
                    （未ダウンロード）
                  </span>
                </div>
              </div>
              <div class="model-grid q-mb-md">
                <QCard
                  v-for="model in IRODORI_TUTORIAL_RECOMMENDED_MODELS"
                  :key="model.value"
                  flat
                  bordered
                  class="q-pa-sm select-card"
                  :class="{
                    selected: draftSettings?.model === model.value,
                    disabled:
                      !modelSwitchAvailable || isModelUnsupported(model),
                  }"
                  @click="
                    modelSwitchAvailable &&
                    !isModelUnsupported(model) &&
                    selectModel(model.value)
                  "
                >
                  <div class="row items-start no-wrap">
                    <QRadio
                      v-if="draftSettings"
                      :modelValue="draftSettings.model"
                      :val="model.value"
                      :disable="
                        busy ||
                        !modelSwitchAvailable ||
                        isModelUnsupported(model)
                      "
                      dense
                      class="q-mt-xs"
                      @update:modelValue="selectModel(model.value)"
                    />
                    <div class="col q-ml-sm min-width-0">
                      <div class="row items-center q-gutter-xs">
                        <span class="text-weight-bold text-body2">{{
                          model.label
                        }}</span>
                        <QBadge
                          v-for="badge in model.badges"
                          :key="badge.label"
                          :color="badge.color"
                          :label="badge.label"
                        />
                        <QBadge
                          v-if="appliedSettings?.model === model.value"
                          outline
                          color="primary"
                          label="現在選択中"
                        />
                      </div>
                      <div class="text-caption tutorial-muted q-mt-xs">
                        {{ model.description }}
                      </div>
                      <div class="text-caption q-mt-xs">
                        容量目安: {{ model.approxSize }}
                        <span
                          v-if="isModelUnsupported(model)"
                          class="text-warning q-ml-xs"
                        >
                          （現在のバックエンドでは非対応）
                        </span>
                      </div>
                    </div>
                  </div>
                </QCard>
              </div>
              <div class="row items-center q-gutter-sm">
                <QBtn
                  color="primary"
                  unelevated
                  noCaps
                  icon="download"
                  label="このモデルを適用して準備する"
                  :loading="busy"
                  :disable="busy || !draftSettings || !modelSwitchAvailable"
                  @click="applyCurrentDraft(true)"
                />
                <QBtn
                  flat
                  noCaps
                  label="他のモデル・ローカルモデルをオプションで選ぶ"
                  @click="openOptionDialog"
                />
              </div>
              <p class="text-caption tutorial-muted q-mt-sm q-mb-none">
                未ダウンロードのモデルは、適用後または初回生成時に自動で取得します。TensorRT
                では初回だけ GPU 用の plan 変換に数分かかります。
              </p>
            </template>
          </template>

          <!-- Step 4: Vocoder & Steps -->
          <template v-else-if="currentStepId === 'vocoder_steps'">
            <div v-if="draftSettings" class="q-gutter-y-md">
              <div>
                <div class="text-subtitle2 text-weight-bold q-mb-xs">
                  ボコーダ（音声デコーダ）
                </div>
                <QSelect
                  v-model="draftCodecDecoder"
                  outlined
                  dense
                  emitValue
                  mapOptions
                  :options="vocoderOptions"
                  :disable="busy || isRustEngine"
                >
                  <template #option="scope">
                    <QItem v-bind="scope.itemProps">
                      <QItemSection>
                        <QItemLabel>{{ scope.opt.label }}</QItemLabel>
                        <QItemLabel caption>{{
                          scope.opt.description
                        }}</QItemLabel>
                      </QItemSection>
                    </QItem>
                  </template>
                </QSelect>
                <div class="text-caption tutorial-muted q-mt-xs">
                  高い声・吐息・演技の伸びを重視するなら「通常版 48kHz
                  フル」、速度を優先するなら「蒸留 768ch」や「Fast Decoder
                  24kHz」がおすすめです。
                </div>
              </div>

              <div>
                <div class="text-subtitle2 text-weight-bold q-mb-xs">
                  ボコーダの実行方式（読み込み方法）
                </div>
                <QSelect
                  v-model="draftCodecBackend"
                  outlined
                  dense
                  emitValue
                  mapOptions
                  :options="codecBackendOptions"
                  :disable="busy || isRustEngine"
                >
                  <template #option="scope">
                    <QItem v-bind="scope.itemProps">
                      <QItemSection>
                        <QItemLabel>{{ scope.opt.label }}</QItemLabel>
                        <QItemLabel caption>{{
                          scope.opt.description
                        }}</QItemLabel>
                      </QItemSection>
                    </QItem>
                  </template>
                </QSelect>
                <div class="text-caption tutorial-muted q-mt-xs">
                  「自動」なら、選んだエンジンと同じ方式を使います（TensorRT
                  なら TensorRT）。ふだんは「自動」のままで大丈夫です。
                </div>
              </div>

              <div>
                <div class="text-subtitle2 text-weight-bold q-mb-xs">
                  既定ステップ数（1〜80）
                </div>
                <div class="row items-center q-gutter-sm">
                  <QInput
                    v-model.number="draftDefaultSteps"
                    outlined
                    dense
                    type="number"
                    :min="IRODORI_MIN_STEPS"
                    :max="IRODORI_MAX_STEPS"
                    :disable="busy"
                    style="max-width: 160px"
                  />
                  <QBtn
                    v-for="preset in stepPresets"
                    :key="preset.value"
                    dense
                    outline
                    noCaps
                    :color="
                      draftDefaultSteps === preset.value ? 'primary' : undefined
                    "
                    :label="preset.label"
                    :disable="busy"
                    @click="draftDefaultSteps = preset.value"
                  />
                </div>
                <div class="text-caption tutorial-muted q-mt-xs">
                  ステップ数が多いほど丁寧・低速になります。PDD
                  蒸留モデル（2step /
                  4step）はモデル固定のステップ数で動くため、ここでの値は他の通常モデル（RF
                  / MeanFlow）用として保持されます。
                </div>
              </div>

              <div class="row items-center q-gutter-sm">
                <QBtn
                  color="primary"
                  unelevated
                  noCaps
                  label="ボコーダ・ステップ数を適用"
                  :loading="busy"
                  :disable="busy"
                  @click="applyCurrentDraft(false)"
                />
                <QBtn
                  flat
                  noCaps
                  label="省VRAM・速度優先などの詳細設定を開く"
                  @click="openOptionDialog"
                />
              </div>
            </div>
            <div v-else class="text-caption tutorial-muted">
              {{ loadMessage }}
            </div>
          </template>

          <!-- Step 5: Expression -->
          <template v-else-if="currentStepId === 'expression'">
            <div class="tutorial-grid">
              <QCard flat bordered class="q-pa-md info-card">
                <div class="text-weight-bold q-mb-xs">
                  話者・話者ミックス・音声参照
                </div>
                <div class="text-body2">
                  右パネル「話者と声質」で基本の話者と強度を調整できます。「話者を追加」で最大
                  3
                  人まで声を混ぜられ、気に入った組み合わせは新しい話者として保存できます。手持ちの参照音声を直接指定することも可能です。
                </div>
              </QCard>
              <QCard flat bordered class="q-pa-md info-card">
                <div class="text-weight-bold q-mb-xs">
                  スタイル / 声質キャプション（v5）
                </div>
                <div class="text-body2">
                  v5
                  モデルでは「スタイルキャプション」（話し方・感情・場面）と「声質キャプション」（話者なし時の声の特徴）が分かれており、話者の声質を保ったまま演技だけ変えやすくなっています。
                </div>
              </QCard>
              <QCard flat bordered class="q-pa-md info-card">
                <div class="text-weight-bold q-mb-xs">インライン演技タグ</div>
                <div class="text-body2">
                  セリフ中に <code>[laughing]</code> や
                  <code>&lt;whisper&gt;ここだけの秘密だよ&lt;/whisper&gt;</code>
                  のように書くと、v5
                  モデルが直接演技として解釈します。右パネルの「インライン演技タグを挿入（v5）」から簡単に選べます。
                </div>
              </QCard>
              <QCard flat bordered class="q-pa-md info-card">
                <div class="text-weight-bold q-mb-xs">
                  話速・詳細設定（ステップ数 / シード / CFG）
                </div>
                <div class="text-body2">
                  セリフごとの話速スライダーや、「詳細設定」内のステップ数・シード・CFG
                  調整で言い回しや品質を追い込めます。シードを空欄にすると生成ごとにランダムになります。
                </div>
              </QCard>
            </div>
          </template>

          <!-- Step 6: Reading tips & productivity -->
          <template v-else-if="currentStepId === 'reading_tips'">
            <div class="tutorial-grid q-mb-md">
              <QCard flat bordered class="q-pa-md info-card">
                <div class="text-weight-bold q-mb-xs">
                  読めない語は <code>|</code> で区切る
                </div>
                <div class="text-body2">
                  語の途中に
                  <code>|</code> を入れるとその位置で分けて読みます（例:
                  <code>テレビに松本|人|志が出ていた。</code>）。<code>|</code>
                  自体は読まれず、書き出しファイル名にも残りません。
                </div>
              </QCard>
              <QCard flat bordered class="q-pa-md info-card">
                <div class="text-weight-bold q-mb-xs">
                  語彙分割・英語の読み・辞書
                </div>
                <div class="text-body2">
                  よく使う固有名詞や読み替えは「読み方＆アクセント辞書」に登録できます。英単語・英文をカタカナ／ひらがな／そのままにする設定も行ごとに選べます。
                </div>
              </QCard>
              <QCard flat bordered class="q-pa-md info-card">
                <div class="text-weight-bold q-mb-xs">
                  続き生成・自動リテイク
                </div>
                <div class="text-body2">
                  「前のセリフから続けて生成」（Blockwise /
                  v5）をオンにすると、同じ話者の会話の間や抑揚が自然につながります。オプションの「自動リテイク回数」を増やすと、別シードのテイクを裏で自動生成して聴き比べられます。
                </div>
              </QCard>
              <QCard flat bordered class="q-pa-md info-card">
                <div class="text-weight-bold q-mb-xs">速度検証・話者学習</div>
                <div class="text-body2">
                  セリフのメニュー「速度検証・語彙確認...」で生成時間やトークン分割を確認できます。「設定
                  →
                  話者学習」で許可を得た音声データから話者埋め込みを作る手順は、次の章でゼロから詳しく解説しています。
                </div>
              </QCard>
            </div>
            <div class="row q-gutter-sm">
              <QBtn
                outline
                noCaps
                icon="menu_book"
                label="読み方＆アクセント辞書を開く"
                @click="openDictionaryDialog"
              />
              <QBtn
                outline
                noCaps
                icon="settings"
                label="オプション設定を開く"
                @click="openOptionDialog"
              />
            </div>
          </template>

          <!-- Step 7: Speaker embedding training -->
          <template v-else-if="currentStepId === 'speaker_training'">
            <IrodoriSpeakerTrainTutorial
              :speakerTrainAvailable
              :isRustEngine
              @openSpeakerTrain="openSpeakerTrainDialog"
              @openOption="openOptionDialog"
              @goToModelStep="goToStep('model')"
            />
          </template>

          <!-- Shared live status / progress / error -->
          <div v-if="progress.active" class="q-mt-md">
            <QLinearProgress :value="progress.percent / 100" rounded />
            <div class="text-caption tutorial-muted q-mt-xs">
              {{ progress.percent }}% - {{ progress.stage }}
            </div>
          </div>
          <div v-if="statusMessage" class="text-caption text-positive q-mt-sm">
            {{ statusMessage }}
          </div>
          <div
            v-if="errorMessage"
            role="alert"
            class="text-caption text-negative q-mt-sm"
            style="white-space: pre-wrap"
          >
            {{ errorMessage }}
          </div>
        </div>
      </div>

      <QSeparator />

      <!-- Footer -->
      <div class="tutorial-footer row items-center no-wrap q-px-md q-py-sm">
        <QBtn
          v-if="!isLastStep"
          flat
          noCaps
          label="スキップ"
          data-testid="tutorial-skip"
          @click="finishOrSkip"
        />
        <QSpace />
        <QBtn
          v-if="currentStepIndex > 0"
          flat
          noCaps
          icon="arrow_back"
          label="前へ"
          class="q-mr-sm"
          @click="goPrev"
        />
        <QBtn
          v-if="!isLastStep"
          color="primary"
          unelevated
          noCaps
          iconRight="arrow_forward"
          label="次へ"
          data-testid="tutorial-next"
          @click="goNext"
        />
        <QBtn
          v-else
          color="primary"
          unelevated
          noCaps
          icon="check"
          label="完了して始める"
          data-testid="tutorial-finish"
          @click="finishOrSkip"
        />
      </div>
    </QCard>
  </QDialog>
</template>

<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from "vue";
import { useStore } from "@/store";
import { createEngineUrl } from "@/domain/url";
import { clearAudioCache } from "@/store/audioGenerate";
import {
  IRODORI_DEFAULT_CODEC_BACKEND,
  IRODORI_DEFAULT_CODEC_DECODER,
  IRODORI_DEFAULT_STEPS,
  IRODORI_MAX_STEPS,
  IRODORI_MIN_STEPS,
  irodoriBackendInfo,
  type IrodoriCodecBackend,
  type IrodoriCodecDecoder,
  type IrodoriSettings,
  type IrodoriStatus,
} from "@/domain/irodori";
import {
  IRODORI_TUTORIAL_RECOMMENDED_MODELS,
  IRODORI_TUTORIAL_STEPS,
  IRODORI_TUTORIAL_VERSION,
  irodoriTutorialStartStep,
  startIrodoriSpotlightTour,
  type IrodoriTutorialRecommendedModel,
  type IrodoriTutorialStepId,
} from "@/domain/irodoriTutorial";
import {
  fetchIrodoriStatus,
  refreshIrodoriSpeakers,
  saveIrodoriSettings,
} from "@/helpers/irodoriEngine";
import IrodoriSpeakerTrainTutorial from "@/components/Dialog/IrodoriSpeakerTrainTutorial.vue";

const dialogOpened = defineModel<boolean>("dialogOpened", { default: false });

const store = useStore();

const currentStepId = ref<IrodoriTutorialStepId>("welcome");
const visitedSteps = ref<Set<IrodoriTutorialStepId>>(new Set(["welcome"]));

const currentStepIndex = computed(() =>
  Math.max(
    0,
    IRODORI_TUTORIAL_STEPS.findIndex((s) => s.id === currentStepId.value),
  ),
);
const currentStep = computed(
  () => IRODORI_TUTORIAL_STEPS[currentStepIndex.value],
);
const isLastStep = computed(
  () => currentStepIndex.value >= IRODORI_TUTORIAL_STEPS.length - 1,
);

const statusData = ref<IrodoriStatus>();
const appliedSettings = ref<IrodoriSettings>();
const draftSettings = ref<IrodoriSettings>();
const progress = ref<IrodoriStatus["progress"]>({
  active: false,
  percent: 0,
  stage: "idle",
});
const busy = ref(false);
const loadMessage = ref("エンジン設定を読み込み中…");
const statusMessage = ref("");
const errorMessage = ref("");

const isRustEngine = computed(
  () => irodoriBackendInfo.value.backend === "rust",
);
const modelSwitchAvailable = computed(
  () => irodoriBackendInfo.value.features.model_switch,
);
const speakerTrainAvailable = computed(
  () => irodoriBackendInfo.value.features.speaker_train,
);

const targetEngineId = computed(() => {
  const defaultEngine = Object.values(store.state.engineInfos).find(
    (info) => info.isDefault,
  );
  return defaultEngine?.uuid ?? store.state.engineIds[0];
});

const endpoint = computed(() => {
  const engineId = targetEngineId.value;
  if (!engineId) return undefined;
  const info = store.state.engineInfos[engineId];
  if (!info) return undefined;
  return createEngineUrl({
    ...info,
    port: store.state.altPortInfos[engineId] ?? info.defaultPort,
  });
});

const backendDefinitions = [
  {
    value: "trt",
    label: "NVIDIA / TensorRT（最速・推奨）",
    description:
      "NVIDIA GPU 専用の高速推論ランタイムです。初回だけ plan 変換に数分かかりますが、以降の生成が最速になります。",
  },
  {
    value: "triton",
    label: "NVIDIA / CUDA (win-triton・plan 不要で高速)",
    description:
      "NVIDIA RTX 30 系以降向け。plan 変換なしで v5 モデル（特に W8A8）を TensorRT に近い速度で推論できます。",
  },
  {
    value: "cuda",
    label: "NVIDIA / CUDA（PyTorch）",
    description:
      "NVIDIA GPU で動作します。plan 変換なしで試せ、話者学習や各種量子化モデルも幅広く利用できます。",
  },
  {
    value: "radeon",
    label: "AMD / DirectML",
    description: "AMD Radeon GPU 向けです（一部 v5 モデル等は非対応です）。",
  },
  {
    value: "cpu",
    label: "CPU / PyTorch",
    description:
      "GPU がない環境でも動作します。生成には GPU より時間がかかります。",
  },
] as const;

const availableBackends = computed<Record<string, boolean>>(
  () => statusData.value?.availableBackends ?? { cpu: true },
);
const backendCards = computed(() =>
  backendDefinitions.map((item) => ({
    ...item,
    available: availableBackends.value[item.value] === true,
  })),
);
const currentBackendLabel = computed(() => {
  const cur = appliedSettings.value?.backend;
  return (
    backendDefinitions.find((b) => b.value === cur)?.label ?? cur ?? "不明"
  );
});
const hasBackendChange = computed(
  () =>
    draftSettings.value != undefined &&
    appliedSettings.value != undefined &&
    draftSettings.value.backend !== appliedSettings.value.backend,
);
const canInstallTriton = computed(
  () =>
    availableBackends.value.cuda === true &&
    availableBackends.value.triton !== true,
);
const canInstallTensorrt = computed(
  () =>
    availableBackends.value.cuda === true &&
    availableBackends.value.trt !== true,
);

const vocoderOptions: {
  label: string;
  value: IrodoriCodecDecoder;
  description: string;
}[] = [
  {
    label: "通常版 48kHz フル（既定・高音質）",
    value: "full",
    description: "高い声・吐息・演技まで元の音のまま出ます。",
  },
  {
    label: "蒸留 48kHz 768ch（高速）",
    value: "w768-48k",
    description: "通常版よりデコードが速く、VRAM も減ります。",
  },
  {
    label: "蒸留 48kHz 384ch（省VRAM）",
    value: "w384-48k",
    description: "さらに軽く高速ですが、高域がわずかに丸くなります。",
  },
  {
    label: "Fast Decoder 24kHz（読み上げ向け・最速）",
    value: "fast-24k",
    description: "最速・軽量ですが 12kHz より上の帯域は出ません。",
  },
];

const stepPresets = [
  { label: "4（高速）", value: 4 },
  { label: "8（既定）", value: 8 },
  { label: "16（高品質）", value: 16 },
];

const draftCodecDecoder = computed<IrodoriCodecDecoder>({
  get: () =>
    draftSettings.value?.codec_decoder ?? IRODORI_DEFAULT_CODEC_DECODER,
  set: (value) => {
    if (draftSettings.value) draftSettings.value.codec_decoder = value;
  },
});

const canUseTrtCodec = computed(
  () =>
    availableBackends.value.trt === true &&
    ["trt", "triton", "cuda"].includes(draftSettings.value?.backend ?? ""),
);

const codecBackendOptions = computed<
  {
    label: string;
    value: IrodoriCodecBackend;
    description: string;
    disable?: boolean;
  }[]
>(() => [
  {
    label: "自動（推奨）",
    value: "auto",
    description:
      "選んだエンジンと同じ方式を使います。TensorRT では TensorRT、win-triton の通常 48kHz と 24kHz では Triton、それ以外は PyTorch です。",
  },
  {
    label: "PyTorch（plan 変換なし）",
    value: "pytorch",
    description: "TensorRT codec plan を使わず PyTorch でデコードします。",
  },
  {
    label: "TensorRT（最速・省VRAM）",
    value: "trt",
    description: canUseTrtCodec.value
      ? "中〜長文のデコードを高速化・省VRAM化します。"
      : "TensorRT 未導入、または非 NVIDIA バックエンドのため利用できません。",
    disable: !canUseTrtCodec.value,
  },
]);

const draftCodecBackend = computed<IrodoriCodecBackend>({
  get: () =>
    draftSettings.value?.codec_backend ?? IRODORI_DEFAULT_CODEC_BACKEND,
  set: (value) => {
    if (draftSettings.value) draftSettings.value.codec_backend = value;
  },
});

const draftDefaultSteps = computed<number>({
  get: () => draftSettings.value?.default_steps ?? IRODORI_DEFAULT_STEPS,
  set: (value) => {
    if (!draftSettings.value) return;
    const steps = Math.round(Number(value));
    draftSettings.value.default_steps = Number.isFinite(steps)
      ? Math.min(IRODORI_MAX_STEPS, Math.max(IRODORI_MIN_STEPS, steps))
      : IRODORI_DEFAULT_STEPS;
  },
});

function isModelUnsupported(model: IrodoriTutorialRecommendedModel): boolean {
  const backend =
    draftSettings.value?.backend ?? appliedSettings.value?.backend;
  return (
    backend != undefined &&
    (model.unsupportedBackends?.includes(backend) ?? false)
  );
}

function selectBackend(backend: string) {
  if (!draftSettings.value) return;
  draftSettings.value.backend = backend;
  if (
    draftSettings.value.codec_backend === "trt" &&
    !["trt", "triton", "cuda"].includes(backend)
  ) {
    draftSettings.value.codec_backend = "auto";
  }
  statusMessage.value = "";
  errorMessage.value = "";
}

function selectModel(modelValue: string) {
  if (!draftSettings.value) return;
  draftSettings.value.model = modelValue;
  statusMessage.value = "";
  errorMessage.value = "";
}

function goToStep(stepId: IrodoriTutorialStepId) {
  currentStepId.value = stepId;
  visitedSteps.value.add(stepId);
  statusMessage.value = "";
  errorMessage.value = "";
}

function goPrev() {
  if (currentStepIndex.value > 0) {
    goToStep(IRODORI_TUTORIAL_STEPS[currentStepIndex.value - 1].id);
  }
}

function goNext() {
  if (!isLastStep.value) {
    goToStep(IRODORI_TUTORIAL_STEPS[currentStepIndex.value + 1].id);
  }
}

function markCompleted() {
  if (store.state.irodoriTutorialVersion !== IRODORI_TUTORIAL_VERSION) {
    void store.actions.SET_ROOT_MISC_SETTING({
      key: "irodoriTutorialVersion",
      value: IRODORI_TUTORIAL_VERSION,
    });
  }
}

function finishOrSkip() {
  markCompleted();
  dialogOpened.value = false;
}

function startSpotlight() {
  dialogOpened.value = false;
  startIrodoriSpotlightTour();
}

function openOptionDialog() {
  markCompleted();
  void store.actions.SET_DIALOG_OPEN({
    isIrodoriTutorialDialogOpen: false,
    isSettingDialogOpen: true,
  });
}

function openDictionaryDialog() {
  markCompleted();
  void store.actions.SET_DIALOG_OPEN({
    isIrodoriTutorialDialogOpen: false,
    isDictionaryManageDialogOpen: true,
  });
}

function openSpeakerTrainDialog() {
  markCompleted();
  void store.actions.SET_DIALOG_OPEN({
    isIrodoriTutorialDialogOpen: false,
    isSpeakerTrainDialogOpen: true,
  });
}

async function loadStatus() {
  const url = endpoint.value;
  if (!url) {
    loadMessage.value = "エンジンがまだ準備できていません。";
    return;
  }
  try {
    const result = await fetchIrodoriStatus(url, 10000);
    statusData.value = result;
    appliedSettings.value = { ...result.settings };
    if (!draftSettings.value) {
      draftSettings.value = { ...result.settings };
    }
    progress.value = result.progress;
    loadMessage.value = "";
  } catch (cause) {
    loadMessage.value = `設定の取得に失敗しました: ${cause instanceof Error ? cause.message : String(cause)}`;
  }
}

async function pollStatus() {
  const url = endpoint.value;
  if (!url || busy.value) return;
  try {
    const result = await fetchIrodoriStatus(url, 10000);
    statusData.value = result;
    progress.value = result.progress;
  } catch {
    // エンジン再起動中などは静かにスキップする
  }
}

async function applyCurrentDraft(refreshSpeakers: boolean) {
  const url = endpoint.value;
  const engineId = targetEngineId.value;
  if (!url || !draftSettings.value || busy.value) return;
  busy.value = true;
  errorMessage.value = "";
  statusMessage.value = "";
  try {
    const modelChanged =
      draftSettings.value.model !== appliedSettings.value?.model;
    const result = await saveIrodoriSettings(url, draftSettings.value, 60000);
    statusData.value = result;
    appliedSettings.value = { ...result.settings };
    draftSettings.value = { ...result.settings };
    progress.value = result.progress;
    if ((refreshSpeakers || modelChanged) && engineId) {
      try {
        await refreshIrodoriSpeakers(url);
      } finally {
        await store.actions.LOAD_CHARACTER({ engineId });
      }
    }
    clearAudioCache();
    statusMessage.value = result.loaded
      ? "設定を適用し、モデルを読み込みました。"
      : "設定を適用しました。未ダウンロードのモデルはバックグラウンドまたは初回生成時に準備します。";
  } catch (cause) {
    errorMessage.value = cause instanceof Error ? cause.message : String(cause);
  } finally {
    busy.value = false;
  }
}

let pollTimer: ReturnType<typeof setInterval> | undefined;

function startPolling() {
  stopPolling();
  pollTimer = setInterval(() => void pollStatus(), 1500);
}

function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = undefined;
  }
}

watch(
  dialogOpened,
  (opened) => {
    if (opened) {
      currentStepId.value = irodoriTutorialStartStep.value;
      visitedSteps.value = new Set([irodoriTutorialStartStep.value]);
      statusMessage.value = "";
      errorMessage.value = "";
      draftSettings.value = undefined;
      void loadStatus();
      startPolling();
    } else {
      stopPolling();
    }
  },
  { immediate: true },
);

onUnmounted(() => {
  stopPolling();
});
</script>

<style scoped lang="scss">
@use "@/styles/colors" as colors;

.tutorial-card {
  width: min(920px, 94vw);
  max-width: 94vw;
  height: min(680px, 88vh);
  max-height: 88vh;
  background-color: colors.$background;
  color: colors.$display;
}

.tutorial-sidebar {
  width: 200px;
  flex-shrink: 0;
  background-color: rgba(colors.$primary-rgb, 0.03);
}

.tutorial-chapter {
  border-radius: 6px;
  cursor: pointer;
  transition: background-color 0.15s ease;

  &:hover {
    background-color: rgba(colors.$primary-rgb, 0.08);
  }

  &.active {
    background-color: rgba(colors.$primary-rgb, 0.18);
    font-weight: 600;
  }
}

.chapter-badge {
  width: 22px;
  height: 22px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 12px;
  flex-shrink: 0;
  border: 1px solid rgba(colors.$display-rgb, 0.25);

  .active & {
    background-color: colors.$primary;
    color: colors.$display-on-primary;
    border-color: colors.$primary;
  }

  .visited & {
    border-color: colors.$primary;
    color: colors.$primary;
  }
}

.tutorial-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
  gap: 12px;
}

.model-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
  gap: 10px;
}

.info-card,
.select-card {
  background-color: colors.$surface;
}

.select-card {
  cursor: pointer;
  transition: border-color 0.15s ease;

  &.selected {
    border-color: colors.$primary;
  }

  &.disabled {
    cursor: not-allowed;
    opacity: 0.6;
  }
}

.tutorial-callout {
  background-color: rgba(colors.$primary-rgb, 0.08);
  border-radius: 6px;
}

.tutorial-muted {
  opacity: 0.78;
}

.min-width-0 {
  min-width: 0;
}

code {
  padding: 1px 4px;
  border-radius: 4px;
  background-color: rgba(colors.$display-rgb, 0.08);
  font-size: 0.92em;
}

@media (max-width: 680px) {
  .tutorial-body {
    flex-direction: column;
  }

  .tutorial-sidebar {
    width: 100%;
    display: flex;
    flex-direction: row;
    gap: 4px;
    overflow-x: auto;
    flex-shrink: 0;
  }

  .tutorial-chapter {
    margin-bottom: 0;
    flex-shrink: 0;
  }

  .tutorial-sidebar-divider {
    display: none;
  }
}
</style>
