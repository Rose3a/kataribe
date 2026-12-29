<template>
  <section class="q-pa-md">
    <div class="text-subtitle1 q-mb-sm">Irodori-TTS</div>
    <div class="text-caption q-mb-sm">全行共通の生成設定</div>
    <template v-if="settings">
      <QSelect
        :ref="closeWhenScrolledAway"
        v-model="settings.backend"
        outlined
        dense
        :label="
          isRustEngine
            ? '実行バックエンド'
            : 'Python 版の実行バックエンド（CPU / CUDA / win-triton / TensorRT）'
        "
        :options="backends"
        emitValue
        mapOptions
        :disable="locked || (isRustEngine && backends.length <= 1)"
        class="q-mb-sm"
      />
      <div v-if="canInstallTriton" class="q-mb-sm">
        <QBtn
          dense
          outline
          noCaps
          color="primary"
          icon="download"
          label="win-triton をインストール"
          :disable="locked"
          data-testid="install-triton-windows"
          @click="installTriton"
        />
        <span class="text-caption q-ml-sm"
          >NVIDIA RTX 30 系以降で TensorRT の plan 変換なしに v5 モデル（特に
          W8A8）を高速推論するためのコンパイラです。導入すると「NVIDIA / CUDA
          (win-triton)」を選べます。</span
        >
      </div>
      <div v-if="canInstallTensorrt" class="q-mb-sm">
        <QBtn
          dense
          outline
          noCaps
          color="primary"
          icon="download"
          label="TensorRT をインストール"
          :disable="locked"
          data-testid="install-tensorrt"
          @click="installTensorrt"
        />
        <span class="text-caption q-ml-sm"
          >NVIDIA GPU
          で高速に推論するためのランタイムです。インストールすると「NVIDIA /
          TensorRT」を選べます。</span
        >
      </div>
      <QSelect
        :ref="closeWhenScrolledAway"
        v-model="settings.model"
        outlined
        dense
        :label="
          isRustEngine
            ? 'モデル（plan 作成済みのモデル）'
            : 'モデル（ファイル名 または Hugging Face repo_id）'
        "
        :options="displayedModelOptions"
        emitValue
        mapOptions
        :useInput="!isRustEngine"
        :fillInput="!isRustEngine"
        :hideSelected="!isRustEngine"
        newValueMode="add-unique"
        :hint="
          isRustEngine
            ? 'Rust 版エンジンでは、plan を作成済みのモデルのみ選択できます'
            : '一覧から選択（models フォルダのモデルも表示されます）、または .safetensors かモデルフォルダの絶対パスを入力'
        "
        :disable="locked || !modelSwitchAvailable"
        class="q-mb-sm"
        @newValue="setCustomModel"
      >
        <template #option="scope">
          <QItemLabel
            v-if="
              scope.opt.group &&
              scope.opt.group !== displayedModelOptions[scope.index - 1]?.group
            "
            header
            class="q-pb-xs"
          >
            {{ scope.opt.group }}
          </QItemLabel>
          <QItem v-bind="scope.itemProps">
            <QItemSection>
              <QItemLabel>{{ scope.opt.label }}</QItemLabel>
              <QItemLabel caption>{{ scope.opt.description }}</QItemLabel>
            </QItemSection>
          </QItem>
        </template>
      </QSelect>
      <div v-if="modelInfo" class="text-caption q-mb-sm">
        <span v-if="modelInfo.v5" class="text-primary text-weight-bold"
          >v5 ·
        </span>
        {{ modelInfo.kind === "hf" ? "Hugging Face" : "ローカル" }} ·
        {{ modelInfo.flowParameterization }} · 既定
        {{ modelInfo.defaultSteps }} ステップ
        <span v-if="modelInfo.quantization">
          · 量子化 {{ modelInfo.quantization }}
        </span>
        <span v-if="modelInfo.kind === 'hf' && !modelInfo.downloaded">
          （未ダウンロード: 適用時に取得します）
        </span>
      </div>
      <div v-if="licenseName" class="text-caption q-mb-sm">
        ライセンス:
        <a
          v-if="licenseUrl"
          :href="licenseUrl"
          target="_blank"
          rel="noopener noreferrer"
        >
          {{ licenseName }}
        </a>
        <span v-else>{{ licenseName }}</span>
      </div>
      <div v-if="selectedModelOption?.note" class="text-caption q-mb-sm">
        {{ selectedModelOption.note }}
      </div>
      <div v-if="modelInfo?.pdd" class="text-caption q-mb-sm">
        PDD 蒸留モデル: 学習済みの {{ modelInfo.pddSteps ?? 2 }}
        ステップ固定で生成されます（Schedule と CFG
        は蒸留済み・未使用）。下の既定ステップ数は他のモデル用に保持されます。
      </div>
      <div v-else-if="modelInfo?.meanflow" class="text-caption q-mb-sm">
        MeanFlow モデル: ScheduleとCFGは未使用。ステップ数はモデル自身の既定が{{
          modelInfo.modelDefaultSteps ?? 4
        }}ですが、下の既定ステップ数に従います。
      </div>
      <QSelect
        :ref="closeWhenScrolledAway"
        v-model="codecDecoder"
        outlined
        dense
        label="ボコーダ（音声デコーダ）"
        :options="codecDecoderOptions"
        emitValue
        mapOptions
        :disable="locked || isRustEngine"
        class="q-mb-xs"
      >
        <template #option="scope">
          <QItem v-bind="scope.itemProps">
            <QItemSection>
              <QItemLabel>{{ scope.opt.label }}</QItemLabel>
              <QItemLabel caption>{{ scope.opt.description }}</QItemLabel>
            </QItemSection>
          </QItem>
        </template>
      </QSelect>
      <div class="text-caption q-mb-sm">
        {{ selectedCodecDecoderOption?.note }}
        <template v-if="codecDecoder !== 'full'">
          （ライセンス:
          <a
            :href="selectedCodecDecoderOption?.url"
            target="_blank"
            rel="noopener noreferrer"
            >MIT</a
          >）
        </template>
      </div>
      <QSelect
        :ref="closeWhenScrolledAway"
        v-model="codecBackend"
        outlined
        dense
        label="ボコーダの実行方式（読み込み方法）"
        :options="codecBackendOptions"
        emitValue
        mapOptions
        :disable="locked || isRustEngine"
        class="q-mb-xs"
      >
        <template #option="scope">
          <QItem v-bind="scope.itemProps">
            <QItemSection>
              <QItemLabel>{{ scope.opt.label }}</QItemLabel>
              <QItemLabel caption>{{ scope.opt.description }}</QItemLabel>
            </QItemSection>
          </QItem>
        </template>
      </QSelect>
      <div class="text-caption q-mb-sm">
        {{ codecBackendNote }}
      </div>
      <QInput
        v-model.number="defaultStepsSetting"
        outlined
        dense
        type="number"
        :min="IRODORI_MIN_STEPS"
        :max="IRODORI_MAX_STEPS"
        label="既定ステップ数（全行共通・1〜80）"
        hint="ステップ数を指定していないセリフに使います。多いほど高品質・低速。「設定を適用」で反映されます。"
        :disable="locked"
        class="q-mb-md"
      />
      <QSelect
        :ref="closeWhenScrolledAway"
        v-model="tokenSplitThreshold"
        outlined
        dense
        label="語彙分割の境目（読めない語の対策）"
        :options="tokenSplitThresholds"
        emitValue
        mapOptions
        :disable="locked"
        class="q-mb-sm"
      />
      <div class="text-caption q-mb-sm">
        4
        文字以上で出現度（トークナイザーのスコア）が境目以下のまとまりトークン（浦和レッズ
        など）を使わず、細かいトークンに分けて読ませます。-10
        に近いほど分割する語が増え、誤読は減りますが、間が増えて発話が少し長くなります。出現度は
        v4 Small
        系（modernbert-ja）のものなので、それらのモデルにのみ適用されます。{{
          tokenSplitNote
        }}
      </div>
      <QToggle
        v-model="tokenSplitBunsetsu"
        dense
        label="文節の頭でも分ける（試験中）"
        :disable="locked || tokenSplit?.bunsetsuAvailable === false"
      />
      <div class="text-caption q-mb-sm">
        助詞・助動詞のあとに自立語が来る位置でも分けて読ませます（に乗|ったら →
        に|乗った|ら、 はありますか →
        は|ありますか）。文脈で読みが決まる語（上手・寒気など）の読み精度が少し改善します。語彙分割と同じく
        v4 Small 系・v5 Small
        系のモデルにのみ適用され、セリフごとの語彙分割が「使う」のときに有効です。{{
          tokenSplitBunsetsuNote
        }}
      </div>
      <QToggle
        v-model="actingTags"
        dense
        label="他の TTS の演技タグを絵文字にする"
        :disable="locked || modelInfo?.v5 === true"
      />
      <div class="text-caption q-mb-sm">
        <template v-if="modelInfo?.v5">
          v5 モデルでは [laughing] や &lt;whisper&gt;
          などの演技タグをモデルが直接解釈するため、絵文字への自動変換は無効になります。
        </template>
        <template v-else>
          [laughing]・&lt;sigh&gt;・(laughs)・(笑)
          のような演技指定を、Irodori-TTS が対応する絵文字（🤭・😮‍💨
          など）に置き換えます。[short pause] などの間は ⏸️ の数に変換します。[]
          と &lt;&gt; の中で表にないもの（効果音・話者タグなど）は削除し、()
          は表にあるときだけ置き換えます。オフにすると、タグをそのまま読み上げます（切り替え時にすぐ保存されます）。
        </template>
      </div>
      <QToggle
        v-model="streamPlayback"
        dense
        label="ストリーミング再生（生成の完了を待たずに再生を始める）"
        :disable="locked"
      />
      <div class="text-caption q-mb-sm">
        長いセリフで再生が始まるまでの待ち時間が短くなります（切り替え時にすぐ保存されます）。
        参照音声を使うセリフは、電子透かしを入れるため生成後にまとめて再生します。ストリーミング中はクリック位置からの再生や口パクは使えず、再生終了後に通常の再生へ戻ります。
      </div>
      <template v-if="settings.auto_warmup != undefined">
        <QToggle
          v-model="autoWarmup"
          dense
          label="自動でウォーミングアップ（読み込み直後と、操作が 1 分間ないとき）"
          :disable="locked"
          data-testid="irodori-auto-warmup"
        />
        <div class="text-caption q-mb-sm">
          TensorRT
          版で、プロジェクトの話者の短い・中くらい・長い文を裏で生成して CUDA
          Graph を先に記録し、その長さの最初の生成を速くします（1
          回あたり数秒）。生成を始めると自動で止まり、タイトルバーの「中止」でも止められます。タイトルバーの炎のボタンでいつでも手動で行えます（切り替え時にすぐ保存されます）。
        </div>
      </template>
      <QToggle
        v-model="blockwise"
        dense
        label="前のセリフから続けて生成（Blockwise / v5 対応モデル）"
        :disable="locked || !blockwiseAvailable"
      />
      <div class="text-caption q-mb-sm">
        直前のセリフが同じ話者で生成済みなら、その音声の末尾を参照して生成するため、セリフの間や抑揚が自然につながります。連続再生や書き出しのように上から順に生成すると、全体が自然につながります。直前のセリフを再生成すると、後続のセリフも再生成されます（切り替え時にすぐ保存されます）。{{
          blockwiseNote
        }}
      </div>
      <QToggle
        v-model="blockwiseLookahead"
        dense
        class="q-ml-md"
        label="次のセリフも読んで生成（試作・v4 Blockwise のみ）"
        :disable="
          locked ||
          !blockwiseAvailable ||
          !blockwise ||
          !blockwiseLookaheadAvailable
        "
      />
      <div class="text-caption q-mb-sm q-ml-md">
        <template v-if="modelInfo?.v5">
          v5
          モデルでは「前のセリフから続けて生成」のみ対応し、次のセリフの先読みは使われません。
        </template>
        <template v-else>
          次のセリフが同じ話者なら、その文も合わせて生成し、このセリフの話し終わりで切り出します。続きを意識した抑揚になるため、行末が毎回言い切りになりにくくなります。生成時間は約
          2
          倍になります。次のセリフの文を修正すると、このセリフも再生成されます（切り替え時にすぐ保存されます）。
        </template>
      </div>
      <QToggle
        v-model="lowVram"
        dense
        label="省VRAM（NVIDIA のみ・少し遅くなる）"
        :disable="locked"
      />
      <div class="text-caption q-mb-sm">
        ゲームなどと一緒に使うとき向けです。長い音声は 6
        秒ずつに分けてデコードし、テキストエンコーダは CPU
        に配置、参照音声エンコーダや続き生成用モデルは使用時のみ GPU
        に読み込み、不要になった VRAM をすぐ解放します。TensorRT では 30
        秒使わないとエンジンも解放します（次の最初の 1 行だけ約 1
        秒遅れます）。v4.1 Small 系・RTX 3060 では、連続生成時の VRAM が
        TensorRT で 4.4 GB → 約 1.4 GB（解放後は約 0.3 GB）、CUDA で 5.2 GB → 約
        1.6 GB になり、生成は 1 行あたり 0.05〜0.2 秒遅くなります。TensorRT では
        CUDA Graph
        も使用しません。音質への影響はほとんどありません。「設定を適用」でエンジンを読み込み直します。{{
          lowVramNote
        }}
      </div>
      <template v-if="settings?.keep_vram != undefined">
        <QToggle
          v-model="keepVram"
          dense
          label="速度優先（VRAM を返さない・NVIDIA のみ）"
          :disable="locked || lowVram"
        />
        <div class="text-caption q-mb-sm">
          通常は合成から 5 秒たつと、使っていない VRAM
          をほかのアプリに返します。そのため間を空けた次の行は、確保し直しで
          5〜15 ミリ秒ほど遅れます。オンにすると、最後の合成から 10
          分間は返さず、間を空けても続けて合成したときと同じ速さになります。待機中の
          VRAM は、Fast Decoder で約 0.2 GB、通常版のボコーダで約 0.5〜1.2 GB
          増えます（変更時にすぐ保存されます）。省VRAM
          がオンのときは使えません。
        </div>
      </template>
      <QInput
        v-model.number="audioCacheMb"
        outlined
        dense
        type="number"
        :min="0"
        :max="1024"
        label="生成済み音声のキャッシュ上限（MB・0〜1024）"
        hint="再生や書き出しで同じセリフを再生成しないようメモリに保持します。上限を超えると古いものから破棄します。0 でキャッシュを無効にします（変更時にすぐ保存されます。25 MB で約 4 分分）。"
        :disable="locked"
        class="q-mb-md"
        @change="saveAudioCacheMb"
      />
      <template v-if="settings?.asr_threads != undefined">
        <QInput
          v-model.number="asrThreads"
          outlined
          dense
          type="number"
          :min="0"
          :max="64"
          label="文字ごとの表示・口パクの ASR のスレッド数（0〜64・0 で自動）"
          :hint="asrThreadsHint"
          :disable="locked"
          class="q-mb-md"
          @change="saveAsrSetting('asr_threads')"
        />
        <QInput
          v-model.number="asrIdleMinutes"
          outlined
          dense
          type="number"
          :min="0"
          :max="1440"
          label="ASR を使わないときにメモリから外すまで（分・0〜1440）"
          hint="「再生中のセリフを文字ごとに表示」や ASR の口パクで使う音声認識モデル（CPU・RAM 約 1 GB）を、この時間使わなければ外します。次に使うときに読み込み直し、その 1 回だけ約 2 秒遅れます。0 で外しません（変更時にすぐ保存されます）。"
          :disable="locked"
          class="q-mb-md"
          @change="saveAsrSetting('asr_idle_minutes')"
        />
      </template>
      <div v-if="hasUnappliedChanges" class="text-caption text-warning q-mb-sm">
        未適用の変更があります。「設定を適用」を押すと反映されます。
      </div>
      <QBtn
        color="primary"
        label="設定を適用"
        :loading="busy"
        :disable="locked"
        @click="apply"
      />
      <QBtn flat label="一覧を更新" :disable="locked" @click="refresh" />
      <div class="text-caption q-mt-sm">{{ status }}</div>
      <div v-if="progress.active" class="q-mt-sm">
        <QLinearProgress :value="progress.percent / 100" rounded />
        <div class="text-caption">
          {{ progress.percent }}% - {{ progress.stage }}
        </div>
      </div>
      <div class="row q-mt-sm">
        <QBtn
          flat
          dense
          label="モデルフォルダ"
          :disable="locked"
          @click="openFolder('models')"
        />
        <QBtn
          flat
          dense
          label="話者フォルダ"
          :disable="locked"
          @click="openFolder('speakers')"
        />
      </div>
      <QExpansionItem
        v-model="storageOpen"
        label="モデル・キャッシュの容量とコンポーネント管理"
        dense
        class="q-mt-sm"
      >
        <ComponentManager v-if="storageOpen" class="q-pa-sm" />
        <div v-if="!storageAvailable" class="text-caption q-pa-sm">
          モデル・キャッシュの一覧は {{ IRODORI_FEATURE_UNAVAILABLE_REASON }}
        </div>
        <IrodoriStorageManager
          v-else-if="storageOpen"
          class="q-pa-sm"
          :endpoint
          :disable="locked"
          excludeRustPlans
          @deleted="run(false)"
        />
      </QExpansionItem>
      <div class="row items-center q-mt-sm">
        <QBtn
          outline
          dense
          noCaps
          icon="school"
          label="話者学習（音声から話者を作る）を開く"
          :disable="locked || !speakerTrainAvailable"
          @click="openSpeakerTrain"
        >
          <QTooltip v-if="!speakerTrainAvailable">{{
            IRODORI_FEATURE_UNAVAILABLE_REASON
          }}</QTooltip>
        </QBtn>
        <span class="text-caption q-ml-sm">{{
          speakerTrainAvailable
            ? "メニューの「設定」からも開けます。"
            : IRODORI_FEATURE_UNAVAILABLE_REASON
        }}</span>
        <SwitchToPythonButton v-if="!speakerTrainAvailable" class="q-ml-sm" />
      </div>
      <QExpansionItem
        label="モデル・話者の追加 / セットアップ"
        dense
        class="q-mt-sm"
      >
        <div class="text-caption q-pa-sm" style="overflow-wrap: anywhere">
          <p>
            モデルフォルダ: {{ modelFolder }}<br />一覧内の
            .safetensors、または任意の .safetensors 絶対パスを指定できます。
          </p>
          <p>
            話者: {{ speakerFolder }}<br />*.speaker.safetensors
            を置いて一覧を更新します。
          </p>
          <p>
            v5 用の話者は、同じ話者のフォルダに 名前.v5.speaker.safetensors（例:
            tsukuyomi.v5.speaker.safetensors）として置くと、同じ話者・同じ画像のまま
            v5 選択時に自動で切り替わります。未用意の既存 v4.1
            話者もそのまま互換利用できます。
          </p>
          <p>
            v4-Large 用の話者は、同じ話者のフォルダに
            名前.1280.speaker.safetensors（例:
            tsukuyomi.1280.speaker.safetensors）として置くと、同じ話者・同じ画像のまま
            Large 選択時に自動で切り替わります。
          </p>
          <p>
            切り替え後の初回生成時にモデルを読み込みます。前のエンジンは解放します。
          </p>
          <p>
            TensorRTはモデルに対応したGPU用plan、RadeonはDirectML環境が必要です。
          </p>
          <p>
            初回セットアップは kataribe.exe（または setup.bat）から行います。
          </p>
        </div>
      </QExpansionItem>
    </template>
    <div v-if="error" role="alert" class="text-negative text-caption q-mt-sm">
      {{ error }}
    </div>
    <QBtn
      v-if="!settings"
      flat
      label="接続を再試行"
      :disable="locked"
      @click="refresh"
    />
  </section>
</template>
<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from "vue";
import ComponentManager from "./ComponentManager.vue";
import IrodoriStorageManager from "./IrodoriStorageManager.vue";
import SwitchToPythonButton from "@/components/Dialog/EngineFlow/SwitchToPythonButton.vue";
import { useCloseWhenScrolledAway } from "@/composables/useCloseWhenScrolledAway";
import { useStore } from "@/store";
import {
  formatBytes,
  performComponentAction,
} from "@/components/Dialog/EngineFlow/flows";
import { createEngineUrl } from "@/domain/url";
import { clearAudioCache, setAudioCacheLimitMb } from "@/store/audioGenerate";
import {
  IRODORI_BLOCKWISE_BACKENDS,
  IRODORI_DEFAULT_AUDIO_CACHE_MB,
  IRODORI_DEFAULT_CODEC_BACKEND,
  IRODORI_DEFAULT_CODEC_DECODER,
  IRODORI_FEATURE_UNAVAILABLE_REASON,
  irodoriBackendInfo,
  IRODORI_DEFAULT_STEPS,
  IRODORI_DEFAULT_TOKEN_SPLIT_THRESHOLD,
  IRODORI_MAX_STEPS,
  IRODORI_MIN_STEPS,
  irodoriDefaultSteps,
  irodoriBlockwise,
  irodoriBlockwiseLookahead,
  irodoriBlockwiseLookaheadSupported,
  irodoriBlockwiseLookaheadSupportedFromModelInfo,
  irodoriMaxTextChars,
  irodoriMeanflow,
  irodoriStreamPlayback,
  irodoriV5,
} from "@/domain/irodori";
import type {
  IrodoriCodecBackend,
  IrodoriCodecDecoder,
  IrodoriModelInfo as ModelInfo,
  IrodoriRustModelSummary,
  IrodoriSettings as Settings,
  IrodoriStatus as Status,
  IrodoriTokenSplitState,
  IrodoriTokenSplitThreshold,
} from "@/domain/irodori";
import {
  fetchIrodoriStatus,
  forgetIrodoriSession,
  irodoriRequest,
  openIrodoriFolder,
  refreshIrodoriSpeakers,
  saveIrodoriSettings,
} from "@/helpers/irodoriEngine";
import type { EngineId } from "@/type/preload";
const props = defineProps<{ engineId: EngineId }>();
const store = useStore();
const closeWhenScrolledAway = useCloseWhenScrolledAway();
const modelInfo = ref<ModelInfo>();
const defaultSteps = computed(
  () =>
    modelInfo.value?.defaultSteps ??
    irodoriDefaultSteps.value ??
    IRODORI_DEFAULT_STEPS,
);
const settings = ref<Settings>();
// エンジンに保存済みの設定。画面上の選択と比べて未適用の変更を知らせる。
const appliedSettings = ref<Settings>();
const hasUnappliedChanges = computed(
  () =>
    settings.value != undefined &&
    appliedSettings.value != undefined &&
    (settings.value.backend !== appliedSettings.value.backend ||
      settings.value.model !== appliedSettings.value.model ||
      (settings.value.codec_decoder ?? IRODORI_DEFAULT_CODEC_DECODER) !==
        (appliedSettings.value.codec_decoder ??
          IRODORI_DEFAULT_CODEC_DECODER) ||
      (settings.value.codec_backend ?? IRODORI_DEFAULT_CODEC_BACKEND) !==
        (appliedSettings.value.codec_backend ??
          IRODORI_DEFAULT_CODEC_BACKEND) ||
      (settings.value.default_steps ?? IRODORI_DEFAULT_STEPS) !==
        (appliedSettings.value.default_steps ?? IRODORI_DEFAULT_STEPS) ||
      (settings.value.token_split_threshold ??
        IRODORI_DEFAULT_TOKEN_SPLIT_THRESHOLD) !==
        (appliedSettings.value.token_split_threshold ??
          IRODORI_DEFAULT_TOKEN_SPLIT_THRESHOLD) ||
      (settings.value.token_split_bunsetsu ?? false) !==
        (appliedSettings.value.token_split_bunsetsu ?? false) ||
      (settings.value.low_vram ?? false) !==
        (appliedSettings.value.low_vram ?? false)),
);
// 省VRAM。TensorRT のエンジンを作るときに効くので、「設定を適用」で読み込み直す。
const lowVram = computed<boolean>({
  get: () => settings.value?.low_vram === true,
  set: (value) => {
    if (settings.value) settings.value.low_vram = value;
  },
});
// 速度優先。読み込み済みのエンジンにもすぐ効くので、変えたときに保存する（再読み込みは起きない）。
const keepVram = computed<boolean>({
  get: () => settings.value?.keep_vram === true && !lowVram.value,
  set: (value) => {
    if (!settings.value) return;
    settings.value.keep_vram = value;
    if (appliedSettings.value) appliedSettings.value.keep_vram = value;
    irodoriRequest(endpoint.value, "/irodori/settings", {
      method: "POST",
      body: { keep_vram: value },
    })
      .then(async (response) => {
        if (!response.ok) throw new Error(await response.text());
      })
      .catch((cause: unknown) => {
        error.value = cause instanceof Error ? cause.message : String(cause);
      });
  },
});
const lowVramNote = computed(() =>
  lowVram.value &&
  !["trt", "cuda", "triton"].includes(settings.value?.backend ?? "")
    ? "現在選択中のバックエンドは NVIDIA（TensorRT・CUDA・win-triton）ではないため適用されません。"
    : "",
);
watch(defaultSteps, (value) => {
  irodoriDefaultSteps.value = value;
});
watch(modelInfo, (value) => {
  if (!value) return;
  irodoriMeanflow.value = value.meanflow || value.pdd === true;
  irodoriV5.value = value.v5 === true;
  irodoriMaxTextChars.value = value.maxTextChars ?? (value.v5 ? 1024 : 256);
  irodoriBlockwiseLookaheadSupported.value =
    irodoriBlockwiseLookaheadSupportedFromModelInfo(value);
});
// ストリーミング再生。切り替えるとすぐエンジンへ保存する（モデルの再読み込みは起きない）。
const streamPlayback = computed<boolean>({
  get: () => settings.value?.stream_playback === true,
  set: (value) => {
    if (!settings.value) return;
    settings.value.stream_playback = value;
    irodoriStreamPlayback.value = value;
    irodoriRequest(endpoint.value, "/irodori/settings", {
      method: "POST",
      body: { stream_playback: value },
    })
      .then(async (response) => {
        if (!response.ok) throw new Error(await response.text());
      })
      .catch((cause: unknown) => {
        error.value = cause instanceof Error ? cause.message : String(cause);
      });
  },
});
// 自動ウォーミングアップ（CUDA Graph の先回りの記録）。切り替えるとすぐエンジンへ保存する。
// 実際に始めるのはタイトルバーの IrodoriWarmupIndicator（エンジンの状態から設定を読む）。
const autoWarmup = computed<boolean>({
  get: () => settings.value?.auto_warmup !== false,
  set: (value) => {
    if (!settings.value) return;
    settings.value.auto_warmup = value;
    if (appliedSettings.value) appliedSettings.value.auto_warmup = value;
    irodoriRequest(endpoint.value, "/irodori/settings", {
      method: "POST",
      body: { auto_warmup: value },
    })
      .then(async (response) => {
        if (!response.ok) throw new Error(await response.text());
      })
      .catch((cause: unknown) => {
        error.value = cause instanceof Error ? cause.message : String(cause);
      });
  },
});
// 前のセリフから続けて生成（blockwise）。切り替えるとすぐエンジンへ保存する（モデルの再読み込みは起きない）。
// 使えるのは対応モデル（use_latent_prefix）を PyTorch（CPU / CUDA）か TensorRT で動かしているときだけ。
const blockwiseModel = computed(() => modelInfo.value?.blockwise === true);
const blockwiseLookaheadAvailable = computed(() =>
  irodoriBlockwiseLookaheadSupportedFromModelInfo(modelInfo.value),
);
const blockwiseBackend = computed(() =>
  IRODORI_BLOCKWISE_BACKENDS.includes(appliedSettings.value?.backend ?? ""),
);
const blockwiseAvailable = computed(
  () => blockwiseModel.value && blockwiseBackend.value,
);
const blockwiseNote = computed(() => {
  if (!blockwiseModel.value)
    return "いまのモデルは対応していません（Irodori-TTS v5 や v4.1-Small-Blockwise などの対応モデルで使えます）。";
  if (!blockwiseBackend.value)
    return "DirectML では使えません。NVIDIA / TensorRT・CUDA か CPU を選んで「設定を適用」してください。";
  return "";
});
const blockwise = computed<boolean>({
  get: () => settings.value?.blockwise === true,
  set: (value) => {
    if (!settings.value) return;
    settings.value.blockwise = value;
    if (appliedSettings.value) appliedSettings.value.blockwise = value;
    irodoriRequest(endpoint.value, "/irodori/settings", {
      method: "POST",
      body: { blockwise: value },
    })
      .then(async (response) => {
        if (!response.ok) throw new Error(await response.text());
      })
      .catch((cause: unknown) => {
        error.value = cause instanceof Error ? cause.message : String(cause);
      });
  },
});
// 生成側が見るのは「設定がオン」かつ「いまのモデル・エンジンで使える」とき。
watch(
  () => blockwise.value && blockwiseAvailable.value,
  (value) => {
    irodoriBlockwise.value = value;
  },
  { immediate: true },
);
// 次のセリフも読んで生成（前のセリフから続けて生成の中の選択肢）。切り替えるとすぐエンジンへ保存する。
const blockwiseLookahead = computed<boolean>({
  get: () => settings.value?.blockwise_lookahead === true,
  set: (value) => {
    if (!settings.value) return;
    settings.value.blockwise_lookahead = value;
    if (appliedSettings.value)
      appliedSettings.value.blockwise_lookahead = value;
    irodoriRequest(endpoint.value, "/irodori/settings", {
      method: "POST",
      body: { blockwise_lookahead: value },
    })
      .then(async (response) => {
        if (!response.ok) throw new Error(await response.text());
      })
      .catch((cause: unknown) => {
        error.value = cause instanceof Error ? cause.message : String(cause);
      });
  },
});
watch(
  blockwiseLookahead,
  (value) => {
    irodoriBlockwiseLookahead.value = value;
  },
  { immediate: true },
);
// 生成済み音声のキャッシュ量（MB）。変えるとすぐエンジンへ保存する（モデルの再読み込みは起きない）。
const audioCacheMb = ref<number>(IRODORI_DEFAULT_AUDIO_CACHE_MB);
function applyAudioCacheMb(value: number | undefined) {
  const megabytes = value ?? IRODORI_DEFAULT_AUDIO_CACHE_MB;
  audioCacheMb.value = megabytes;
  setAudioCacheLimitMb(megabytes);
}
function saveAudioCacheMb() {
  const value = Number(audioCacheMb.value);
  if (!Number.isInteger(value) || value < 0 || value > 1024) {
    error.value = "キャッシュ上限は 0〜1024 の整数で入力してください";
    applyAudioCacheMb(settings.value?.audio_cache_mb);
    return;
  }
  error.value = "";
  applyAudioCacheMb(value);
  if (settings.value) settings.value.audio_cache_mb = value;
  if (appliedSettings.value) appliedSettings.value.audio_cache_mb = value;
  irodoriRequest(endpoint.value, "/irodori/settings", {
    method: "POST",
    body: { audio_cache_mb: value },
  })
    .then(async (response) => {
      if (!response.ok) throw new Error(await response.text());
    })
    .catch((cause: unknown) => {
      error.value = cause instanceof Error ? cause.message : String(cause);
    });
}
// 文字ごとの表示・口パクの ASR（CPU）の設定。変えるとすぐエンジンへ保存する（合成のモデルは読み込み直さない）。
const asrThreads = ref<number>(0);
const asrIdleMinutes = ref<number>(10);
const asrThreadsHint = computed(() => {
  const auto = Math.max(
    2,
    Math.floor((navigator.hardwareConcurrency || 4) / 4),
  );
  return `音声から文字ごとの発話時刻を測るときに使う CPU のスレッド数です。0 は自動（論理 CPU の 1/4・この PC では ${auto}）。増やすと 1 行あたりの時間が縮み（10 秒の音声で 3 スレッド約 0.7 秒・6 スレッド約 0.5 秒）、ゲームなどへの負荷は増えます。変えると次に使うときに読み込み直します（変更時にすぐ保存されます）。`;
});
function applyAsrSettings(value: Settings | undefined) {
  asrThreads.value = value?.asr_threads ?? 0;
  asrIdleMinutes.value = value?.asr_idle_minutes ?? 10;
}
function saveAsrSetting(key: "asr_threads" | "asr_idle_minutes") {
  const [current, max, label] =
    key === "asr_threads"
      ? [asrThreads, 64, "ASR のスレッド数は 0〜64"]
      : [asrIdleMinutes, 1440, "ASR を外すまでの分は 0〜1440"];
  const value = Number(current.value);
  if (!Number.isInteger(value) || value < 0 || value > max) {
    error.value = `${label} の整数で入力してください`;
    applyAsrSettings(settings.value);
    return;
  }
  error.value = "";
  current.value = value;
  if (settings.value) settings.value[key] = value;
  if (appliedSettings.value) appliedSettings.value[key] = value;
  irodoriRequest(endpoint.value, "/irodori/settings", {
    method: "POST",
    body: { [key]: value },
  })
    .then(async (response) => {
      if (!response.ok) throw new Error(await response.text());
    })
    .catch((cause: unknown) => {
      error.value = cause instanceof Error ? cause.message : String(cause);
    });
}
const codecDecoderOptions: {
  label: string;
  value: IrodoriCodecDecoder;
  description: string;
  note: string;
  url?: string;
}[] = [
  {
    label: "通常版 48kHz フル（既定・1536ch・元 DACVAE）",
    value: "full",
    description: "Aratako/Semantic-DACVAE-Japanese-32dim（65.3M / 48kHz）",
    note: "オリジナルのフルサイズ 48kHz DACVAE ボコーダです。高い声・喘ぎ・吐息まで元の音のまま出ます。デコードは蒸留版の約3倍かかります（1行あたり数十ms）。「設定を適用」で反映されます。",
  },
  {
    label: "蒸留 48kHz 768ch（高速）",
    value: "w768-48k",
    description:
      "dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder（19.1M / 48kHz / MIT）",
    note: "元ボコーダのチャネル数を1/2にした48kHz蒸留版です。デコードが約3倍速くVRAMも減りますが、高い声・喘ぎなどで高域（16kHz以上）が痩せて聞こえることがあります。「設定を適用」で反映されます。",
    url: "https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder",
  },
  {
    label: "蒸留 48kHz 384ch（省VRAM）",
    value: "w384-48k",
    description:
      "dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder（6.2M / 48kHz / MIT）",
    note: "元ボコーダのチャネル数を1/4にした48kHz超軽量蒸留版です。デコードが速く省VRAMですが、768chより高域がわずかに丸くなります。「設定を適用」で反映されます。",
    url: "https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder",
  },
  {
    label: "Fast Decoder 24kHz（読み上げ向け・最速）",
    value: "fast-24k",
    description:
      "Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder（9.2M / 24kHz / MIT）",
    note: "読み上げなど速さを優先するとき向けの小さいボコーダです。デコードは最速で、CPUでも軽く動きます。12kHzより上の音が出ないため、高い声・吐息・演技のセリフはこもって聞こえることがあります。「設定を適用」で反映されます。",
    url: "https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder",
  },
];
const codecDecoder = computed<IrodoriCodecDecoder>({
  get: () => settings.value?.codec_decoder ?? IRODORI_DEFAULT_CODEC_DECODER,
  set: (value) => {
    if (settings.value) settings.value.codec_decoder = value;
  },
});
const selectedCodecDecoderOption = computed(() =>
  codecDecoderOptions.find((opt) => opt.value === codecDecoder.value),
);
const canUseTrtCodec = computed(
  () =>
    availableBackends.value.trt === true &&
    ["trt", "triton", "cuda"].includes(settings.value?.backend ?? ""),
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
      "win-triton の通常 48kHz では Triton、ほかの TensorRT / win-triton では TensorRT（導入済みのとき）、それ以外は PyTorch（FP16 融合）を使います。",
  },
  {
    label: "PyTorch（plan 変換なし）",
    value: "pytorch",
    description:
      "TensorRT codec plan を使わず、PyTorch（NVIDIA では FP16 融合）でデコードします。",
  },
  {
    label: "TensorRT（最速・省VRAM）",
    value: "trt",
    description: canUseTrtCodec.value
      ? "初回のみ codec plan を構築し、中〜長文のデコードを高速化・省VRAM化します。"
      : "TensorRT 未導入、または非 NVIDIA バックエンドのため利用できません。",
    disable: !canUseTrtCodec.value,
  },
]);
const codecBackend = computed<IrodoriCodecBackend>({
  get: () => settings.value?.codec_backend ?? IRODORI_DEFAULT_CODEC_BACKEND,
  set: (value) => {
    if (settings.value) settings.value.codec_backend = value;
  },
});
const resolvedCodecBackendLabel = computed(() => {
  const backend = settings.value?.backend ?? "cpu";
  // エンジンの codec_fp16.auto_uses_triton と同じ決め方
  if (backend === "triton" && codecDecoder.value === "full") {
    return "Triton";
  }
  if (
    availableBackends.value.trt === true &&
    ["trt", "triton"].includes(backend)
  ) {
    return "TensorRT";
  }
  if (["trt", "triton", "cuda"].includes(backend)) {
    return "PyTorch（FP16 融合）";
  }
  return "PyTorch";
});
const codecBackendNote = computed(() => {
  if (codecBackend.value === "auto") {
    return `現在の環境・バックエンドでは「${resolvedCodecBackendLabel.value}」で読み込みます。DiT とボコーダを別々の方式（例: win-triton + TensorRT ボコーダ）で組み合わせられます。「設定を適用」で反映されます。`;
  }
  if (codecBackend.value === "pytorch") {
    return "ボコーダは TensorRT を使わずに読み込みます（codec plan のビルド不要。win-triton の通常 48kHz では Triton）。「設定を適用」で反映されます。";
  }
  return "ボコーダを TensorRT で読み込みます（win-triton や CUDA の DiT と併用可能）。「設定を適用」で反映されます。";
});
watch(
  () => settings.value?.backend,
  (backend) => {
    const current = settings.value;
    if (
      current &&
      current.codec_backend === "trt" &&
      !["trt", "triton", "cuda"].includes(backend ?? "")
    ) {
      current.codec_backend = "auto";
    }
  },
);
// 全行共通の既定ステップ数。範囲外や空欄は 1〜80 に丸める（適用で保存）。
const defaultStepsSetting = computed<number>({
  get: () => settings.value?.default_steps ?? IRODORI_DEFAULT_STEPS,
  set: (value) => {
    if (!settings.value) return;
    const steps = Math.round(Number(value));
    settings.value.default_steps = Number.isFinite(steps)
      ? Math.min(IRODORI_MAX_STEPS, Math.max(IRODORI_MIN_STEPS, steps))
      : IRODORI_DEFAULT_STEPS;
  },
});
const tokenSplit = ref<IrodoriTokenSplitState>();
const tokenSplitThreshold = computed<IrodoriTokenSplitThreshold>({
  get: () =>
    settings.value?.token_split_threshold ??
    IRODORI_DEFAULT_TOKEN_SPLIT_THRESHOLD,
  set: (value) => {
    if (settings.value) settings.value.token_split_threshold = value;
  },
});
const tokenSplitBunsetsu = computed<boolean>({
  get: () => settings.value?.token_split_bunsetsu === true,
  set: (value) => {
    if (settings.value) settings.value.token_split_bunsetsu = value;
  },
});
// 他の TTS の演技タグを絵文字にする（既定オン）。切り替えるとすぐエンジンへ保存する。
const actingTags = computed<boolean>({
  get: () => settings.value?.acting_tags !== false,
  set: (value) => {
    if (!settings.value) return;
    settings.value.acting_tags = value;
    if (appliedSettings.value) appliedSettings.value.acting_tags = value;
    irodoriRequest(endpoint.value, "/irodori/settings", {
      method: "POST",
      body: { acting_tags: value },
    })
      .then(async (response) => {
        if (!response.ok) throw new Error(await response.text());
      })
      .catch((cause: unknown) => {
        error.value = cause instanceof Error ? cause.message : String(cause);
      });
  },
});
const tokenSplitBunsetsuNote = computed(() =>
  tokenSplit.value?.bunsetsuAvailable === false
    ? "MeCab（fugashi・unidic-lite）が入っていないため使えません。"
    : "",
);
const tokenSplitThresholds: {
  label: string;
  value: IrodoriTokenSplitThreshold;
}[] = [
  { label: "-13（既定・頻出語は分割しない）", value: "-13" },
  { label: "-12", value: "-12" },
  { label: "-11", value: "-11" },
  { label: "-10（ほぼすべての長い語を分割する）", value: "-10" },
  { label: "使わない（分割しない）", value: "none" },
];
// 読み込み中（または選択中）のモデルに語彙分割が適用されるか。
const tokenSplitNote = computed(() => {
  const state = tokenSplit.value;
  if (!state) return "";
  if (tokenSplitThreshold.value === "none") return "";
  if (modelInfo.value?.v5 && !state.applies) {
    if (state.listed) {
      return `v5 モデルでは境目を使わず、1 トークンのままでは言えないと確かめた語（v5 の分け方辞書、${state.listedWords ?? 0} 語）だけを分けます（セリフごとの語彙分割が「使う」のとき）。`;
    }
    return "v5 モデルでは使いません（分けなくても読める語が多く、分けると読みが変わる語があるため）。";
  }
  return state.applies
    ? "現在のモデルで有効です（セリフごとの語彙分割が「使う」のとき）。"
    : "現在のモデルはトークナイザーが異なるため適用されません。";
});
const modelFolder = ref("");
// 開いたときだけ一覧を取る（フォルダサイズの集計に数秒かかる）。
const storageOpen = ref(false);
const isRustEngine = computed(
  () => irodoriBackendInfo.value.backend === "rust",
);
const modelSwitchAvailable = computed(
  () => irodoriBackendInfo.value.features.model_switch,
);
const rustEngineModels = ref<IrodoriRustModelSummary[]>([]);
const speakerTrainAvailable = computed(
  () => irodoriBackendInfo.value.features.speaker_train,
);
const storageAvailable = computed(
  () => irodoriBackendInfo.value.features.model_storage,
);
// 話者学習は専用の画面（SpeakerTrainDialog）で行う
function openSpeakerTrain() {
  void store.actions.SET_DIALOG_OPEN({
    isSettingDialogOpen: false,
    isSpeakerTrainDialogOpen: true,
  });
}
const speakerFolder = ref("");
const status = ref("");
const error = ref("");
const busy = ref(false);
const progress = ref<Status["progress"]>({
  active: false,
  percent: 0,
  stage: "idle",
});
// オプション自身が持つロックを除き、生成中や他の処理中は変更を防ぐ。
const locked = computed(
  () =>
    busy.value ||
    store.state.uiLockCount > (store.state.isSettingDialogOpen ? 1 : 0),
);
const backendDefinitions = [
  { label: "CPU / PyTorch", value: "cpu" },
  { label: "NVIDIA / CUDA", value: "cuda" },
  { label: "NVIDIA / CUDA (win-triton)", value: "triton" },
  { label: "NVIDIA / TensorRT", value: "trt" },
  { label: "AMD / DirectML", value: "radeon" },
];
const availableBackends = ref<Record<string, boolean>>({ cpu: true });
const backends = computed(() =>
  backendDefinitions.filter(
    (item) => availableBackends.value[item.value] === true,
  ),
);
type ModelOption = {
  label: string;
  value: string;
  description: string;
  group?: string;
  license?: string;
  note?: string;
  unsupportedBackends?: string[];
};
const modelOptions = ref<ModelOption[]>([
  {
    label:
      "Irodori-TTS v5 Small PDD 2step（既定・超高速2ステップ蒸留・演技タグ・続き生成）",
    value: "dena-ai/Irodori-TTS-v5-Small-PDD-2step",
    group: "v5 系（次世代・Voice/Style 分離・演技タグ）",
    description:
      "DeNA PDD 蒸留モデル（2ステップ固定・CFG蒸留済み）/ 演技タグ・スタイル制御・続き生成 / TensorRT・CUDA・CPU / MIT",
    license: "MIT",
    note: "DeNA による v5 Small の 2 ステップ PDD 蒸留版（既定）です。CFG を重みに蒸留済みのため、TensorRT では超高速に生成できます。声質や息遣いの滑らかさをさらに重視する場合は 4step 版やフルモデルを選んでください。NVIDIA（TensorRT・CUDA）または CPU で動作します（DirectML は不可）。TensorRT では初回だけ plan を構築します。",
    unsupportedBackends: ["radeon"],
  },
  {
    label:
      "Irodori-TTS v5 Small PDD 4step（高音質＆高速4ステップ蒸留・演技タグ・続き生成）",
    value: "dena-ai/Irodori-TTS-v5-Small-PDD-4step",
    group: "v5 系（次世代・Voice/Style 分離・演技タグ）",
    description:
      "DeNA PDD 蒸留モデル（4ステップ固定・CFG蒸留済み）/ 演技タグ・スタイル制御・続き生成 / TensorRT・CUDA・CPU / MIT",
    license: "MIT",
    note: "DeNA による v5 Small の 4 ステップ PDD 蒸留版です。2step 版より声の滑らかさ・自然さが高く、TensorRT では 2step 版との速度差もごくわずかです。NVIDIA（TensorRT・CUDA）または CPU で動作します（DirectML は不可）。TensorRT では初回だけ plan を構築します。",
    unsupportedBackends: ["radeon"],
  },
  {
    label:
      "Irodori-TTS v5 Small（フルモデル・通常 RF・Voice/Style 分離・演技タグ・続き生成）",
    value: "Aratako/Irodori-TTS-v5-Small",
    group: "v5 系（次世代・Voice/Style 分離・演技タグ）",
    description:
      "RFフルモデル / ステップ数・CFG 自由調整・声質/スタイル独立制御・<whisper>等タグ・続き生成 / TensorRT・CUDA・CPU / MIT",
    license: "MIT",
    note: "約4.5GBをダウンロードします。蒸留前のオリジナル v5 Small フルモデルです。ステップ数や CFG スケールを細かく調整したい場合や、最高品質が必要な場合に使います。NVIDIA（TensorRT・CUDA）または CPU で動作します（DirectML は不可）。TensorRT では初回だけ v5 用 plan を構築します（数分）。既存の v4.1 Small 話者も互換フォールバックで利用でき、名前.v5.speaker.safetensors を置くと自動で切り替わります。",
    unsupportedBackends: ["radeon"],
  },
  {
    label: "Irodori-TTS v5 Small MF（4ステップ・高速 MeanFlow）",
    value: "Aratako/Irodori-TTS-v5-Small-MF",
    group: "v5 系（次世代・Voice/Style 分離・演技タグ）",
    description:
      "MeanFlowモデル（4ステップ・CFGなし）/ 演技タグ・スタイル制御・続き生成（声質キャプション非対応）/ TensorRT・CUDA・CPU / MIT",
    license: "MIT",
    note: "v5 Small の MeanFlow 蒸留版です。4ステップ・CFG なしで高速に生成できます。スタイル指示・インライン演技タグ・続き生成に対応しますが、声質キャプション（Voice Design）には対応していません（話者または参照音声を使います）。NVIDIA（TensorRT・CUDA）または CPU で動作します（DirectML は不可）。TensorRT では初回だけ MeanFlow 用 plan を構築します（数分）。",
    unsupportedBackends: ["radeon"],
  },
  {
    label: "Irodori-TTS v5 Small W8A8（フルモデルを NVIDIA で速く）",
    value: "Aratako/Irodori-TTS-v5-Small-Quantized/int8-dynamic",
    group: "v5 系（次世代・Voice/Style 分離・演技タグ）",
    description:
      "RFモデル・INT8 量子化（重み・活性とも）/ win-triton・TensorRT・CUDA / MIT",
    license: "MIT",
    note: "約1.4GBをダウンロードします。v5 Small フルモデルの音声を作る本体を、重みも計算途中の値も INT8 にした公式の量子化版です。win-triton と TensorRT では、フルモデルより長文で約1〜2割速くなります。音はごくわずかに変わります。CUDA でも使えますが、速さはフルモデルと同じくらいです。TensorRT では初回だけ INT8 用の plan を作ります（数分）。",
    unsupportedBackends: ["radeon"],
  },
  {
    label: "Irodori-TTS v5 Small INT8（省メモリ・CUDA 向け）",
    value: "Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only",
    group: "v5 系（次世代・Voice/Style 分離・演技タグ）",
    description: "RFモデル・INT8 量子化 / CUDA・CPU / MIT",
    license: "MIT",
    note: "約2.4GBをダウンロードします。v5 Small の INT8 量子化版です。NVIDIA / CUDA または CPU 専用（TensorRT 不可）。",
    unsupportedBackends: ["trt", "radeon"],
  },
  {
    label: "Irodori-TTS v5 Small INT4（TensorRT 対応・さらに省メモリ）",
    value: "Aratako/Irodori-TTS-v5-Small-Quantized/int4-weight-only",
    group: "v5 系（次世代・Voice/Style 分離・演技タグ）",
    description: "RFモデル・INT4 量子化 / TensorRT・CUDA / MIT",
    license: "MIT",
    note: "約1.5GBをダウンロードします。v5 Small の INT4 量子化版です。NVIDIA（TensorRT・CUDA）で動作します（TensorRT では初回だけ INT4 用 plan を構築します）。",
    unsupportedBackends: ["radeon"],
  },
  {
    label: "Irodori-TTS v4.1 Small Blockwise bf16（前のセリフから続けて生成）",
    value: "rose3/Irodori-TTS-v4.1-Small-Blockwise/bf16",
    group: "Small 系（軽量・おすすめ）",
    description:
      "RFモデル・前のセリフの続きとして生成 / TensorRT・CUDA・CPU / MIT",
    license: "MIT",
    note: "約1.7GBをダウンロードします。v4.1 Small に、前のセリフの音声の最後（最大10秒）を聞かせてから次のセリフを作る仕組み（blockwise）を学習させた試作モデルです。下の「前のセリフから続けて生成」をオンにすると、同じ話者のセリフの間や調子が自然につながります。オフなら v4.1 Small とほぼ同じ1行生成です。NVIDIA（TensorRT・CUDA）か CPU で使えます（DirectML は不可）。TensorRT では初回だけ plan を作ります（数分）。話者ファイルは v4.1 Small 用がそのまま使えます。",
    unsupportedBackends: ["radeon"],
  },
  {
    label: "Irodori-TTS v4.1 Small Blockwise W8A8（TensorRT で速い）",
    value: "rose3/Irodori-TTS-v4.1-Small-Blockwise/w8a8",
    group: "Small 系（軽量・おすすめ）",
    description:
      "Blockwise の DiT を INT8 量子化（重み・活性とも）/ TensorRT 向け / MIT",
    license: "MIT",
    note: "約1.4GBをダウンロードします。既定の Blockwise bf16 の DiT（音声を作る本体）を、重みも計算途中の値も INT8 にしたものです。TensorRT では 1 行が短文で約5%、長文で約2割速くなり、plan も約3分の2の大きさになります。読みの正確さはほぼ同じですが、音はごくわずかに変わります。TensorRT 向けです。CUDA・CPU でも動きますが、Windows では INT8 の計算が遅く、CUDA では bf16 版の約5倍の時間がかかります。TensorRT では初回だけ INT8 用の plan を作ります（約2〜3分）。",
    unsupportedBackends: ["radeon"],
  },
  {
    label: "Irodori-TTS v4.1 Small（8ステップ）",
    value: "Aratako/Irodori-TTS-v4.1-Small",
    group: "Small 系（軽量・おすすめ）",
    description: "RFモデル / MIT",
    license: "MIT",
  },
  {
    label: "Irodori-TTS v4.1 Small MF（4ステップ）",
    value: "Aratako/Irodori-TTS-v4.1-Small-MF",
    group: "Small 系（軽量・おすすめ）",
    description: "MeanFlowモデル / MIT",
    license: "MIT",
  },
  {
    label: "Irodori-TTS v4.1 Small Yomi Tech（難読漢字・技術用語の読み改善）",
    value: "j-llm/Irodori-TTS-v4.1-Small-Yomi-Tech-tuned",
    group: "Small 系（軽量・おすすめ）",
    description: "RFモデル / 重み・コード MIT、読み辞書 CC BY-SA 4.0",
    license: "MIT（重み・コード）/ CC BY-SA 4.0（読み辞書: JMdict © EDRDG）",
    note: "v4.1 Small に、難読漢字の読み（Yomi）と英語・技術用語の読み（Tech）の改善を加えたモデルです。埋め込みの読み辞書は JMdict（© EDRDG, CC BY-SA 4.0）を含みます。読み間違いが減るだけで、声質は v4.1 Small と同じです。技術用語の読み替えは作者の推論スクリプト側の処理のため、このアプリでは Yomi の改善が中心です。",
  },
  {
    label: "Irodori-TTS v4.1 Anime（8ステップ）",
    value: "phasefield-audio/Irodori-TTS-v4.1-Anime",
    group: "Small 系（軽量・おすすめ）",
    description: "Anime fine-tune / MIT",
    license: "MIT",
  },
  {
    label: "Irodori-TTS v4 Large INT4（TensorRT 対応・省VRAM）",
    value: "Aratako/Irodori-TTS-v4-Large-Quantized/int4-weight-only",
    group: "Large 系（高品質・VRAM多め）",
    description:
      "RFモデル 3.3B・INT4量子化 / CUDA・TensorRT / Gemma Terms of Use",
    license: "Gemma Terms of Use",
    note: "約2.8GBをダウンロードします。VRAMは約3.5〜5GBで、生成は PyTorch の INT4 より速くなります。NVIDIA Ampere 以降（RTX 30 シリーズ以降）が必要です。TensorRT では、初回だけ INT4 用の plan を作ります（数分、作業用に約4GBの空きが必要）。既存の話者ファイル（v4.1 Small 用）は使えないため、「話者なし」か参照音声、または 名前.1280.speaker.safetensors を使います。Gemma の利用規約と禁止用途ポリシーにも従ってください。",
  },
  {
    label: "Irodori-TTS v4 Large INT8（Large の推奨）",
    value: "Aratako/Irodori-TTS-v4-Large-Quantized/int8-weight-only",
    group: "Large 系（高品質・VRAM多め）",
    description: "RFモデル 3.3B・INT8量子化 / CUDA専用 / Gemma Terms of Use",
    license: "Gemma Terms of Use",
    note: "約3.6GBをダウンロードします。VRAMは6GB以上を推奨。音質は元の Large とほぼ同じで、生成は bf16 版より1〜2割遅くなります。NVIDIA / CUDA 専用（TensorRT は不可）。既存の話者ファイル（v4.1 Small 用）は使えないため、「話者なし」か参照音声で生成します。Gemma の利用規約と禁止用途ポリシーにも従ってください。",
    unsupportedBackends: ["trt"],
  },
  {
    label: "Irodori-TTS v4 Large（bf16・TensorRT向け）",
    value: "Aratako/Irodori-TTS-v4-Large",
    group: "Large 系（高品質・VRAM多め）",
    description: "RFモデル 3.3B / Gemma Terms of Use",
    license: "Gemma Terms of Use",
    note: "約13GBをダウンロードします。VRAMは8GB以上、初回の TensorRT 変換には RAM 16GB 以上を推奨。既存の話者ファイル（v4.1 Small 用）は使えないため、「話者なし」か参照音声で生成します。Gemma の利用規約と禁止用途ポリシーにも従ってください。",
  },
  {
    label: "Irodori-TTS 500M v3（旧版・読み比べ用）",
    value: "Aratako/Irodori-TTS-500M-v3",
    group: "旧版（v3）",
    description:
      "RFモデル 500M・スタイル指示（絵文字・キャプション）なし / MIT",
    license: "MIT",
    note: "約 1 GB をダウンロードします。トークナイザーが llm-jp-3 で、v4 系（modernbert-ja）とは語句の分割方式が異なります。語彙分割は modernbert-ja の出現度で判定するため、このモデルには適用されません。既存の話者ファイル（768 次元）はそのまま使えます。",
  },
]);
// Rust 版エンジンでは plan 作成済みのモデル一覧を優先表示し、未対応モデルの誤選択を防ぐ。
const displayedModelOptions = computed<ModelOption[]>(() => {
  if (!isRustEngine.value || rustEngineModels.value.length === 0) {
    return modelOptions.value;
  }
  const items: ModelOption[] = rustEngineModels.value.map((m) => {
    const value = m.sources[0] ?? m.id;
    const preset = modelOptions.value.find(
      (opt) => opt.value === value || m.sources.includes(opt.value),
    );
    const flags = [
      m.precision.toUpperCase(),
      m.blockwise ? "Blockwise" : undefined,
    ]
      .filter((x): x is string => x != undefined)
      .join(" · ");
    return {
      label: preset?.label ?? m.label,
      value,
      group: "Rust 版で利用可能なモデル（plan 作成済み）",
      description: preset?.description ?? flags,
      license: preset?.license,
      note: preset?.note,
    };
  });
  const current = settings.value?.model;
  if (current && !items.some((opt) => opt.value === current)) {
    const preset = modelOptions.value.find((opt) => opt.value === current);
    items.push(
      preset ?? {
        label: current,
        value: current,
        group: "選択中",
        description: current,
      },
    );
  }
  return items;
});
// 量子化モデルは TensorRT に変換できないので、選んだときは CUDA（無ければ CPU）へ切り替える。
watch(
  () => settings.value?.model,
  (model) => {
    const option = modelOptions.value.find((item) => item.value === model);
    const current = settings.value;
    if (!current || !option?.unsupportedBackends?.includes(current.backend))
      return;
    current.backend = availableBackends.value.cuda === true ? "cuda" : "cpu";
  },
);
function ensureModelOption(source: string) {
  const value = source.trim();
  if (!value || modelOptions.value.some((option) => option.value === value)) {
    return;
  }
  modelOptions.value.push({
    label: value,
    value,
    group: "カスタム",
    description: "カスタムモデル",
  });
}
// models フォルダにある .safetensors を一覧に足す。model.safetensors はフォルダ名で表示する。
function addLocalModels(models: string[] | undefined) {
  for (const path of models ?? []) {
    if (modelOptions.value.some((option) => option.value === path)) continue;
    const parts = path.split(/[\\/]/);
    const name = parts[parts.length - 1];
    const folder = parts.length > 1 ? parts[parts.length - 2] : "";
    modelOptions.value.push({
      label: name === "model.safetensors" && folder ? folder : path,
      value: path,
      group: "ローカル（models フォルダ）",
      description: path,
    });
  }
}
const selectedModelOption = computed(() =>
  modelOptions.value.find((option) => option.value === settings.value?.model),
);
const licenseName = computed(
  () => modelInfo.value?.license ?? selectedModelOption.value?.license,
);
const licenseUrl = computed(
  () =>
    modelInfo.value?.licenseUrl ??
    (settings.value?.model.includes("/")
      ? `https://huggingface.co/${settings.value.model}`
      : undefined),
);
function setCustomModel(value: string, done: () => void) {
  const trimmed = value.trim();
  if (!trimmed || !settings.value) return done();
  // QSelect の emit-value と new-value-mode の組み合わせでは、プリセット外の
  // 文字列が次の描画で失われることがある。選択肢と v-model を明示的に更新する。
  ensureModelOption(trimmed);
  settings.value.model = trimmed;
  done();
}
const endpoint = computed(() => {
  const info = store.state.engineInfos[props.engineId];
  return createEngineUrl({
    ...info,
    port: store.state.altPortInfos[props.engineId] ?? info.defaultPort,
  });
});
/** 設定の保存（save=true）または状態の取得。 */
async function loadSettings(save: boolean): Promise<Status> {
  const current = settings.value;
  return save && current != undefined
    ? await saveIrodoriSettings(endpoint.value, current)
    : await fetchIrodoriStatus(endpoint.value);
}

async function openFolder(folder: "models" | "speakers") {
  try {
    await openIrodoriFolder(endpoint.value, folder);
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : String(cause);
  }
}

// Python 版の win-triton（NVIDIA RTX 30 系以降・plan 不要で高速化）。
const canInstallTriton = computed(
  () =>
    availableBackends.value.cuda === true &&
    availableBackends.value.triton !== true,
);
async function installTriton() {
  const list = await window.backend.listComponents();
  const triton = list.components.find((c) => c.id === "triton-windows");
  const done = await performComponentAction(store, {
    title: "win-triton をインストール",
    message: `NVIDIA RTX 30 系以降で TensorRT の plan 変換なしに v5 モデル（特に W8A8）を高速推論するための triton-windows をインストールします（約 ${formatBytes(triton?.approxInstallBytes ?? 180e6)}、MIT ライセンス）。`,
    confirmText: "インストール",
    request: { action: "install", component: "triton-windows" },
    busyText: "win-triton をインストールしています",
    doneText: () =>
      "win-triton をインストールしました。「Python 版の実行バックエンド」で NVIDIA / CUDA (win-triton) を選べます。",
  });
  if (done) await run(false);
}

// Python 版の TensorRT（NVIDIA 専用の高速化）。CUDA は使えるのに TensorRT が選べないときに、ここから入れる。
// 入れるときは NVIDIA の使用許諾への同意を取り、この GPU 用の plan を作り、エンジンを再起動する。
const canInstallTensorrt = computed(
  () =>
    availableBackends.value.cuda === true &&
    availableBackends.value.trt !== true,
);
async function installTensorrt() {
  const list = await window.backend.listComponents();
  const trt = list.components.find((c) => c.id === "trt-python");
  const done = await performComponentAction(store, {
    title: "TensorRT をインストール",
    message: `Python 版を NVIDIA の TensorRT で高速に推論するためのランタイムをインストールします（約 ${formatBytes(trt?.approxInstallBytes ?? 2.4e9)}）。インストール後にこの GPU 用の plan を生成するため数分かかり、エンジンを再起動します。`,
    confirmText: "インストール",
    request: { action: "install", component: "trt-python" },
    busyText: "TensorRT をインストールしています",
    doneText: () =>
      "TensorRT をインストールしました。「Python 版の実行バックエンド」で NVIDIA / TensorRT を選べます。",
  });
  if (done) await run(false);
}

async function run(save: boolean, refreshSpeakers = false) {
  if (busy.value) return;
  busy.value = true;
  store.mutations.LOCK_UI();
  error.value = "";
  try {
    const result = await loadSettings(save);
    settings.value = result.settings;
    appliedSettings.value = { ...result.settings };
    irodoriStreamPlayback.value = result.settings.stream_playback === true;
    applyAudioCacheMb(result.settings.audio_cache_mb);
    applyAsrSettings(result.settings);
    addLocalModels(result.models);
    rustEngineModels.value = result.engineModels ?? [];
    ensureModelOption(result.settings.model);
    progress.value = result.progress;
    modelInfo.value = result.modelInfo ?? modelInfo.value;
    tokenSplit.value = result.tokenSplit ?? tokenSplit.value;
    availableBackends.value = result.availableBackends ?? { cpu: true };
    modelFolder.value = result.modelFolder;
    speakerFolder.value = result.speakerFolder;
    if (refreshSpeakers) {
      // モデル変更の保存時点でエンジンは話者一覧を作り直している。再スキャンが
      // 失敗しても、話者一覧の読み直しは必ず行い、古いモデル用の話者を残さない。
      try {
        await refreshIrodoriSpeakers(endpoint.value);
      } finally {
        await store.actions.LOAD_CHARACTER({ engineId: props.engineId });
      }
    }
    if (save || refreshSpeakers) clearAudioCache();
    status.value = result.loaded
      ? "モデル読込済み"
      : "準備OK · 初回生成時にモデルを読み込みます";
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : String(cause);
  } finally {
    busy.value = false;
    store.mutations.UNLOCK_UI();
  }
}
async function pollStatus() {
  if (busy.value) return;
  try {
    const result = await fetchIrodoriStatus(endpoint.value, 10000);
    progress.value = result.progress;
    if (result.modelInfo) modelInfo.value = result.modelInfo;
    if (result.tokenSplit) tokenSplit.value = result.tokenSplit;
  } catch {
    // The engine can be restarting while the editor remains open.
  }
}
// モデルが変わると使える話者（埋め込み次元）も変わるので、話者一覧も読み直す。
const apply = () =>
  run(true, settings.value?.model !== appliedSettings.value?.model);
const refresh = () => run(false, true);
let pollTimer: ReturnType<typeof setInterval> | undefined;
onMounted(() => {
  pollTimer = setInterval(() => void pollStatus(), 1500);
});
onUnmounted(() => {
  if (pollTimer) clearInterval(pollTimer);
});
watch(
  () => props.engineId,
  () => {
    forgetIrodoriSession();
    settings.value = undefined;
    appliedSettings.value = undefined;
    void run(false);
  },
  { immediate: true },
);
</script>
