import { ref } from "vue";

/**
 * チュートリアルの版。内容を大きく更新して既存ユーザーにも再案内したいときだけ上げる。
 */
export const IRODORI_TUTORIAL_VERSION = "2026-12-29";

export type IrodoriTutorialStepId =
  | "welcome"
  | "backend"
  | "model"
  | "vocoder_steps"
  | "expression"
  | "reading_tips"
  | "speaker_training";

export type IrodoriTutorialStep = {
  id: IrodoriTutorialStepId;
  title: string;
  shortTitle: string;
  icon: string;
  summary: string;
};

export const IRODORI_TUTORIAL_STEPS: readonly IrodoriTutorialStep[] = [
  {
    id: "welcome",
    title: "kataribe の基本の流れ",
    shortTitle: "基本の流れ",
    icon: "rocket_launch",
    summary: "セリフ入力から再生・書き出しまでの基本操作を確認します。",
  },
  {
    id: "backend",
    title: "実行バックエンドの選択",
    shortTitle: "バックエンド",
    icon: "memory",
    summary: "PC 環境に合わせて CPU / CUDA / TensorRT / DirectML を選びます。",
  },
  {
    id: "model",
    title: "モデルの選択とダウンロード",
    shortTitle: "モデル選択",
    icon: "download",
    summary: "速度・品質・容量の違いを比べて、使うモデルを準備します。",
  },
  {
    id: "vocoder_steps",
    title: "ボコーダとステップ数の設定",
    shortTitle: "ボコーダ・ステップ",
    icon: "tune",
    summary: "音声のきめ細かさと生成速度のバランスを調整します。",
  },
  {
    id: "expression",
    title: "話者・話し方・演技表現",
    shortTitle: "話者・演技",
    icon: "record_voice_over",
    summary:
      "話者ミックスや音声参照、v5 の演技タグ・キャプションを使い分けます。",
  },
  {
    id: "reading_tips",
    title: "読み方改善と便利機能",
    shortTitle: "読み方・便利機能",
    icon: "tips_and_updates",
    summary: "手動分割（|）や辞書、続き生成、自動リテイクなどを紹介します。",
  },
  {
    id: "speaker_training",
    title: "話者埋め込みの学習（自分の話者を作る）",
    shortTitle: "話者学習",
    icon: "school",
    summary:
      "AI の知識ゼロからわかる、音声データでオリジナル話者を作る手順とグラフの見方です。",
  },
] as const;

export type IrodoriTutorialModelBadge = {
  label: string;
  color: string;
};

export type IrodoriTutorialRecommendedModel = {
  label: string;
  value: string;
  approxSize: string;
  description: string;
  badges: readonly IrodoriTutorialModelBadge[];
  unsupportedBackends?: readonly string[];
};

/**
 * チュートリアルで案内するおすすめモデル一覧。
 * value は IrodoriGlobalSettings.vue のプリセットと一致させる。
 */
export const IRODORI_TUTORIAL_RECOMMENDED_MODELS: readonly IrodoriTutorialRecommendedModel[] =
  [
    {
      label: "Irodori-TTS v5 Small PDD 2step",
      value: "dena-ai/Irodori-TTS-v5-Small-PDD-2step",
      approxSize: "約 4.5 GB",
      description:
        "既定の超高速 2 ステップ蒸留版（CFG 蒸留済み）。演技タグ・スタイル制御・続き生成に対応し、素早く試せます。",
      badges: [
        { label: "既定", color: "primary" },
        { label: "最速", color: "positive" },
      ],
      unsupportedBackends: ["radeon"],
    },
    {
      label: "Irodori-TTS v5 Small PDD 4step",
      value: "dena-ai/Irodori-TTS-v5-Small-PDD-4step",
      approxSize: "約 4.5 GB",
      description:
        "4 ステップ蒸留版。2step より声や息遣いが滑らかになり、TensorRT では速度差もごくわずかです。",
      badges: [
        { label: "バランス", color: "teal" },
        { label: "高速", color: "positive" },
      ],
      unsupportedBackends: ["radeon"],
    },
    {
      label: "Irodori-TTS v5 Small（フルモデル）",
      value: "Aratako/Irodori-TTS-v5-Small",
      approxSize: "約 4.5 GB",
      description:
        "蒸留前のオリジナル v5 Small。ステップ数や CFG スケールを細かく調整したいときや、最高品質を追求するときに向いています。",
      badges: [
        { label: "高品質", color: "deep-purple" },
        { label: "詳細調整可", color: "blue-grey" },
      ],
      unsupportedBackends: ["radeon"],
    },
    {
      label: "Irodori-TTS v5 Small MF（MeanFlow）",
      value: "Aratako/Irodori-TTS-v5-Small-MF",
      approxSize: "約 4.5 GB",
      description:
        "4 ステップ・CFG なしの MeanFlow 蒸留版。話者や参照音声を使った高速生成に向いています（声質キャプションは非対応）。",
      badges: [
        { label: "高速", color: "positive" },
        { label: "4 step", color: "blue-grey" },
      ],
      unsupportedBackends: ["radeon"],
    },
    {
      label: "Irodori-TTS v5 Small INT4（省メモリ）",
      value: "Aratako/Irodori-TTS-v5-Small-Quantized/int4-weight-only",
      approxSize: "約 1.5 GB",
      description:
        "v5 Small の INT4 量子化版。ダウンロード容量と VRAM を抑えたい NVIDIA 環境向け（TensorRT・CUDA 対応）。",
      badges: [
        { label: "省VRAM", color: "orange-8" },
        { label: "軽量DL", color: "amber-9" },
      ],
      unsupportedBackends: ["radeon"],
    },
    {
      label: "Irodori-TTS v4.1 Small Blockwise bf16",
      value: "rose3/Irodori-TTS-v4.1-Small-Blockwise/bf16",
      approxSize: "約 1.7 GB",
      description:
        "軽量な v4.1 Small 系（前のセリフから続けて生成対応）。ダウンロードが小さく、既存 v4 話者や先読みも使えます。",
      badges: [
        { label: "軽量DL", color: "amber-9" },
        { label: "v4.1", color: "grey-7" },
      ],
      unsupportedBackends: ["radeon"],
    },
  ] as const;

/**
 * 次にチュートリアルダイアログを開いたときに開始する章。
 * 「チュートリアルのおさらい」メニューやヘルプから任意の章を指定する。
 */
export const irodoriTutorialStartStep = ref<IrodoriTutorialStepId>("welcome");

export function setIrodoriTutorialStartStep(
  stepId: IrodoriTutorialStepId,
): void {
  irodoriTutorialStartStep.value = stepId;
}

export type IrodoriSpotlightStepId =
  | "input_text"
  | "select_speaker"
  | "play_line"
  | "export_wav";

export type IrodoriSpotlightStep = {
  id: IrodoriSpotlightStepId;
  target: string;
  fallbackTarget?: string;
  title: string;
  description: string;
  interactionHint: string;
  completedHint: string;
};

/**
 * 画面を軽く暗くして基本操作の UI 要素を順に案内するスポットライトツアー。
 * 強制ロックはせず、実際に操作するとチェックが付き、そのまま「次へ」でも進める。
 */
export const IRODORI_SPOTLIGHT_STEPS: readonly IrodoriSpotlightStep[] = [
  {
    id: "input_text",
    target: "audio-cell-input",
    title: "1. セリフを入力",
    description:
      "ここをクリックして読ませたいセリフを入力します。Shift+Enter や右下の「＋」ボタンで行を追加できます。",
    interactionHint:
      "実際に文字を入力してみましょう（スキップして「次へ」も可）",
    completedHint: "セリフを入力できました！",
  },
  {
    id: "select_speaker",
    target: "speaker-selector",
    title: "2. 話者を選ぶ",
    description:
      "ここからキャラクターやスタイルを選べます。行の左側アイコンからも切り替えられます。",
    interactionHint: "クリックして話者一覧を開いてみましょう",
    completedHint: "話者を確認できました！",
  },
  {
    id: "play_line",
    target: "play-active-line",
    fallbackTarget: "play-continuously",
    title: "3. 生成して再生",
    description:
      "このボタン（または Ctrl+Enter）で選択中のセリフを生成・再生します。初回はモデル準備に時間がかかるため、押さずに「次へ」でも進めます。",
    interactionHint: "準備済みならクリックして再生できます",
    completedHint: "再生操作を確認しました！",
  },
  {
    id: "export_wav",
    target: "export-audio-selected",
    title: "4. WAV で書き出す",
    description:
      "音声ができたらここから選択中のセリフを WAV ファイルとして書き出せます。全行まとめ書き出しはメニューの「ファイル」から行えます。",
    interactionHint: "書き出し場所を確認できたら次へ進みましょう",
    completedHint: "書き出しボタンを確認しました！",
  },
] as const;

export const isIrodoriSpotlightActive = ref(false);
export const irodoriSpotlightStepIndex = ref(0);

export function startIrodoriSpotlightTour(): void {
  irodoriSpotlightStepIndex.value = 0;
  isIrodoriSpotlightActive.value = true;
}

export function stopIrodoriSpotlightTour(): void {
  isIrodoriSpotlightActive.value = false;
}
