import { ref } from "vue";

export const IRODORI_DEFAULT_SEED = 4763674;
/** 自動リテイクの既定・最小・最大回数（1 で自動リテイク無効＝既定、最大 5 テイクまで）。 */
export const IRODORI_DEFAULT_AUTO_RETAKE_COUNT = 1;
export const IRODORI_MIN_AUTO_RETAKE_COUNT = 1;
export const IRODORI_MAX_AUTO_RETAKE_COUNT = 5;

export function clampAutoRetakeCount(value: number | undefined): number {
  if (value == undefined || !Number.isFinite(value)) {
    return IRODORI_DEFAULT_AUTO_RETAKE_COUNT;
  }
  return Math.min(
    IRODORI_MAX_AUTO_RETAKE_COUNT,
    Math.max(IRODORI_MIN_AUTO_RETAKE_COUNT, Math.trunc(value)),
  );
}
export const IRODORI_DEFAULT_STEPS = 8;
/** MeanFlow（蒸留）モデルの既定ステップ数。 */
export const IRODORI_MEANFLOW_DEFAULT_STEPS = 4;
export const IRODORI_DEFAULT_SCHEDULE = "sway" as const;
/** 英単語・英文の読み。off なら変換せず、katakana / hiragana はその表記にする。 */
export type IrodoriEnglishReading = "off" | "katakana" | "hiragana";
/** 合成前のカナ表記。hiragana ならカタカナ語もひらがなにして読ませる。 */
export type IrodoriKanaStyle = "katakana" | "hiragana";
/** 変換した英語の前後の空白。keep は語ごとに区切り、join は詰めてつなげて読む。 */
export type IrodoriEnglishSpacing = "keep" | "join";
/** 語彙分割。on なら学習の少ないまとまりトークン（浦和レッズ など）を分けて読ませる。 */
export type IrodoriTokenSplit = "on" | "off";
/**
 * 長さの測り直し。on なら、時間予測が長すぎたとき（末尾の余計な発話・ループの原因）に、
 * 読み終えた位置を測って短く作り直す（遅い話速で効く。v4.1 Small 系を PyTorch か TensorRT の adaLN 版の plan で動かすときのみ）。
 */
export type IrodoriLengthCheck = "on" | "off";
/**
 * 語彙分割で避けるトークンの出現度の境目（全体の設定）。4文字以上で出現度がこれ以下の
 * トークンを使わない。0 に近い（-10）ほど分ける語が増える。none ならどのセリフにも当てない。
 * 出現度の尺度は modernbert-ja のものなので、v4 Small 系のモデルにだけ当たる。
 */
export type IrodoriTokenSplitThreshold = "-10" | "-11" | "-12" | "-13" | "none";
export const IRODORI_DEFAULT_TOKEN_SPLIT_THRESHOLD: IrodoriTokenSplitThreshold =
  "-13";
/** ボコーダ（48kHz 音声デコーダ）。full（既定・通常1536ch）/ w768-48k（蒸留768ch）/ w384-48k（蒸留384ch）/ fast-24k（24kHz・最速）。 */
export type IrodoriCodecDecoder = "w768-48k" | "w384-48k" | "full" | "fast-24k";
export const IRODORI_DEFAULT_CODEC_DECODER: IrodoriCodecDecoder = "full";
/** ボコーダの実行方式（読み込み方法）。auto（既定・自動）/ pytorch（PyTorch）/ trt（TensorRT）。 */
export type IrodoriCodecBackend = "auto" | "pytorch" | "trt";
export const IRODORI_DEFAULT_CODEC_BACKEND: IrodoriCodecBackend = "auto";
export const IRODORI_DEFAULT_ENGLISH_READING: IrodoriEnglishReading =
  "katakana";
/** v5 モデルでは英語をそのまま読めるため、英語のカタカナ置換は既定でオフ。 */
export const IRODORI_V5_DEFAULT_ENGLISH_READING: IrodoriEnglishReading = "off";
export const IRODORI_DEFAULT_KANA_STYLE: IrodoriKanaStyle = "katakana";
export const IRODORI_DEFAULT_ENGLISH_SPACING: IrodoriEnglishSpacing = "keep";
export const IRODORI_DEFAULT_TOKEN_SPLIT: IrodoriTokenSplit = "on";
export const IRODORI_DEFAULT_LENGTH_CHECK: IrodoriLengthCheck = "on";
export const IRODORI_DEFAULT_CFG_TEXT = 3;
export const IRODORI_DEFAULT_CFG_CAPTION = 3;
export const IRODORI_DEFAULT_CFG_SPEAKER = 3;
/** Irodori-TTS v5 の本家既定値（text=3, speaker=5, voice=3, style=5, tag=5, cfg_min_t=0.5 相当 cfgRange=1）。 */
export const IRODORI_V5_DEFAULT_CFG_SPEAKER = 5;
export const IRODORI_DEFAULT_CFG_VOICE = 3;
export const IRODORI_DEFAULT_CFG_STYLE = 5;
export const IRODORI_DEFAULT_CFG_TAG = 5;
// CFG をかけるステップの範囲。1 で本家既定（cfg_min_t=0.5）、0 で CFG なし（エンジンが cfg_min_t に換算する）。
// v4 では 0.75（cfg_min_t 0.625）でも聞いて問題なく速いので既定にし、v5 では本家既定の 1（cfg_min_t 0.5）に合わせる。
export const IRODORI_DEFAULT_CFG_RANGE = 0.75;
export const IRODORI_V5_DEFAULT_CFG_RANGE = 1;
export const IRODORI_DEFAULT_CAPTION_STRENGTH = 1;
export const IRODORI_DEFAULT_REFERENCE_STRENGTH = 1;
export const IRODORI_DEFAULT_SPEAKER_STRENGTH = 1;

/**
 * 選択中モデルに応じた既定ステップ数。
 *
 * エンジンが返す modelInfo.defaultSteps（MeanFlow なら4、RF なら8）を
 * IrodoriSettings.vue が反映し、生成側もここを参照する。
 */
export const irodoriDefaultSteps = ref(IRODORI_DEFAULT_STEPS);
export const IRODORI_MIN_STEPS = 1;
export const IRODORI_MAX_STEPS = 80;

/**
 * 選択中モデルが MeanFlow か。MeanFlow では Schedule と CFG が使われないため、
 * 行設定の画面でそれらの入力を無効にする。
 */
export const irodoriMeanflow = ref(false);

/**
 * 選択中モデルが Irodori-TTS v5 系か。
 * Voice / Style キャプション分離、インラインタグ補助、v5 専用 CFG 欄の出し分けに使う。
 */
export const irodoriV5 = ref(false);

/** 選択中モデルに応じたスピーカーCFG の既定値（v5: 5、v4: 3）。 */
export function irodoriDefaultCfgSpeaker(isV5 = irodoriV5.value): number {
  return isV5 ? IRODORI_V5_DEFAULT_CFG_SPEAKER : IRODORI_DEFAULT_CFG_SPEAKER;
}

/** 選択中モデルに応じた CFG 範囲の既定値（v5: 1 [cfg_min_t=0.5]、v4: 0.75 [cfg_min_t=0.625]）。 */
export function irodoriDefaultCfgRange(isV5 = irodoriV5.value): number {
  return isV5 ? IRODORI_V5_DEFAULT_CFG_RANGE : IRODORI_DEFAULT_CFG_RANGE;
}

/** 選択中モデルに応じた英単語・英文の読みの既定値（v5: off、v4: katakana）。 */
export function irodoriDefaultEnglishReading(
  isV5 = irodoriV5.value,
): IrodoriEnglishReading {
  return isV5
    ? IRODORI_V5_DEFAULT_ENGLISH_READING
    : IRODORI_DEFAULT_ENGLISH_READING;
}

/** 選択中モデルの 1 セリフあたりの最大文字数（v4 は 256、v5 は 1024）。 */
export const irodoriMaxTextChars = ref(256);

/**
 * ストリーミング再生が有効か（設定の stream_playback）。
 * IrodoriGlobalSettings.vue が反映し、再生側（PLAY_AUDIO）が参照する。
 */
export const irodoriStreamPlayback = ref(false);

/**
 * 前のセリフから続けて生成するか（設定の blockwise が有効で、対応モデルを PyTorch か TensorRT で動かしているとき）。
 * IrodoriGlobalSettings.vue が反映し、生成側（FETCH_AUDIO・ストリーミング再生）が参照する。
 */
export const irodoriBlockwise = ref(false);

/**
 * 次のセリフも読んで生成するか（設定の blockwise_lookahead。前のセリフから続けて生成が有効で、モデルが先読み対応のときだけ）。
 * IrodoriGlobalSettings.vue が反映し、生成側（FETCH_AUDIO・ストリーミング再生）が参照する。
 */
export const irodoriBlockwiseLookahead = ref(false);

/** 選択中モデルが「次のセリフも読んで生成（lookahead）」に対応するか（v4 Blockwise のみ。v5 は非対応）。 */
export const irodoriBlockwiseLookaheadSupported = ref(true);

/** 前のセリフから続けて生成できるエンジン。TensorRT は prefix を caption 枠に足して渡す。DirectML の DiT は prefix の入力を持たない。 */
export const IRODORI_BLOCKWISE_BACKENDS = ["cpu", "cuda", "triton", "trt"];

/** エンジンの状態から、前のセリフから続けて生成するか（irodoriBlockwise）を決める。 */
export function irodoriBlockwiseFromStatus(status: IrodoriStatus): boolean {
  return (
    status.settings.blockwise === true &&
    status.modelInfo?.blockwise === true &&
    IRODORI_BLOCKWISE_BACKENDS.includes(status.settings.backend)
  );
}

/** 選択中モデルが先読み（blockwise_lookahead）に対応するか。古いエンジンでは blockwise と同じ扱い。 */
export function irodoriBlockwiseLookaheadSupportedFromModelInfo(
  modelInfo:
    | Pick<IrodoriModelInfo, "blockwise" | "blockwiseLookahead" | "v5">
    | undefined,
): boolean {
  if (!modelInfo) return false;
  if (modelInfo.blockwiseLookahead !== undefined) {
    return modelInfo.blockwiseLookahead === true;
  }
  return modelInfo.blockwise === true && modelInfo.v5 !== true;
}

/** エンジンが持つ機能（/irodori/backend の features）。 */
export type IrodoriEngineFeatures = {
  speaker_train: boolean;
  timeline: boolean;
  model_storage: boolean;
  model_switch: boolean;
};

/**
 * このエディタが求めるエンジンの互換番号（/irodori/backend の compat）。読みや機能の約束が変わるたびに上げる。
 * 0.2.0 で互換番号を 2 に引き上げたため、0.1.3 以前の Rust 版（compat 1 以下・未設定）はバージョン不一致として拒否する。
 * Python 版は同じフォルダの一式なので、値が無くても互換として扱う。
 */
export const REQUIRED_ENGINE_COMPAT = 2;

export type IrodoriBackendInfo = {
  backend: "python" | "rust";
  version: string;
  /** エンジンの互換番号。無い（古い Rust 版）ときは undefined。 */
  compat?: number;
  features: IrodoriEngineFeatures;
};

/** Rust 版エンジンが、このエディタより古い互換番号か。Python 版は常に false。 */
export function isEngineOutdated(info: {
  backend: "python" | "rust";
  compat?: number;
}): boolean {
  return info.backend === "rust" && (info.compat ?? 0) < REQUIRED_ENGINE_COMPAT;
}

/** /irodori/backend が無い古いエンジンは、全部使えるものとして扱う。 */
export const IRODORI_ALL_FEATURES: IrodoriEngineFeatures = {
  speaker_train: true,
  timeline: true,
  model_storage: true,
  model_switch: true,
};

/**
 * 接続中のエンジンの種類と機能。エンジンが READY になるたびに更新する（refreshIrodoriBackend）。
 * UI はこれを見て、使えない機能を無効にする。
 */
export const irodoriBackendInfo = ref<IrodoriBackendInfo>({
  backend: "python",
  version: "",
  features: { ...IRODORI_ALL_FEATURES },
});

/** Rust 版で使えない機能に表示する案内。 */
export const IRODORI_FEATURE_UNAVAILABLE_REASON =
  "Rust 版エンジンでは利用できません。Python 版に切り替えてください。";

/** 生成済み音声をメモリに持っておく量の既定（MB）。エンジンの DEFAULT_AUDIO_CACHE_MB と同じ。 */
export const IRODORI_DEFAULT_AUDIO_CACHE_MB = 25;

/** 声づくりで保存した声のフォルダ（エンジンの voice_design.VOICE_FOLDER と同じ）。 */
export const IRODORI_VOICE_DESIGN_FOLDER = "声づくり";

/**
 * ここから下はエンジン（ローカルの HTTP サーバ）とのやり取りの型。
 *
 * `/irodori/*` の契約はこのファイルだけに書き、呼び出し側
 * （helpers/irodoriEngine.ts と各コンポーネント）はこれを共有する。
 */

/** GET /irodori/session の応答。 */
export type IrodoriSession = {
  token: string;
};

/** 口パク用ASRの、1文字ぶんの発話時刻（秒）。 */
export type AsrAnchor = {
  char: string;
  start: number;
  end: number;
};

/** POST /irodori/timeline の応答。 */
export type AsrTimelineResponse = {
  available: boolean;
  text?: string;
  asrText?: string;
  anchors?: AsrAnchor[];
  resolution?: number;
  audioSeconds?: number;
  asrSeconds?: number;
  /** available が false のときの理由。 */
  reason?: string;
  /** モデル取得中なら true。エンジン側では取得が続いている。 */
  downloading?: boolean;
  modelFolder?: string;
};

/** /irodori/settings に送る設定。 */
export type IrodoriSettings = {
  backend: string;
  model: string;
  /** ボコーダ（48kHz 音声デコーダ）。古いエンジンは返さない（full として扱う）。 */
  codec_decoder?: IrodoriCodecDecoder;
  /** ボコーダの実行方式（auto / pytorch / trt）。古いエンジンは返さない（auto として扱う）。 */
  codec_backend?: IrodoriCodecBackend;
  seed: number;
  sway_coeff: number;
  /** 語彙分割の境目。古いエンジンは返さない（-13 として扱う）。 */
  token_split_threshold?: IrodoriTokenSplitThreshold;
  /** 文節の頭（助詞・助動詞のあとに自立語が来る位置）でも分ける。古いエンジンは返さない。 */
  token_split_bunsetsu?: boolean;
  /** 生成の完了を待たずに鳴らし始める（ストリーミング再生）。古いエンジンは返さない。 */
  stream_playback?: boolean;
  /**
   * 前のセリフから続けて生成する（blockwise 対応モデルだけ）。直前のセリフが同じ話者で生成済みなら、
   * その音声の末尾を聞かせてから作る。古いエンジンは返さない。
   */
  blockwise?: boolean;
  /**
   * 次のセリフも読んで生成する（blockwise が有効なときだけ）。次のセリフが同じ話者なら、その文も一緒に
   * 読ませて作り、このセリフの話し終わりで切る。古いエンジンは返さない。
   */
  blockwise_lookahead?: boolean;
  /** 全行共通の既定ステップ数（1〜80）。MeanFlow も含めて既定は8。古いエンジンは返さない。 */
  default_steps?: number;
  /** 生成済み音声をメモリに持っておく量（0〜1024MB、0 で持たない）。古いエンジンは返さない。 */
  audio_cache_mb?: number;
  /** 口パク・文字ごとの表示の時刻を測る ASR（CPU）のスレッド数（0〜64、0 で論理 CPU の 1/4）。古いエンジンは返さない。 */
  asr_threads?: number;
  /** その ASR を使わない時間がこれ（分）を超えたらモデルを手放す（RAM 約 1GB。0〜1440、0 で手放さない）。古いエンジンは返さない。 */
  asr_idle_minutes?: number;
  /** 省VRAM（TensorRT・CUDA。codec の窓デコード・テキストエンコーダや参照音声用の部品を CPU に置く・待機中の VRAM をすぐ返す。TensorRT では CUDA Graph も使わず、30 秒の待機でエンジンも解放する）。古いエンジンは返さない。 */
  low_vram?: boolean;
  /** 速度優先。最後の合成から 10 分は使っていない VRAM を返さず、間を空けた行の確保し直しをなくす（TensorRT・CUDA、省VRAM が優先）。Rust 版・古いエンジンは返さない。 */
  keep_vram?: boolean;
  /** 他の TTS の演技タグ（[laughing]・<sigh>・(laughs) など）を絵文字にする。既定オン。古いエンジンは返さない。 */
  acting_tags?: boolean;
  /** 操作が 1 分間ないときに CUDA Graph のウォーミングアップを自動でする。既定オン。Rust 版・古いエンジンは返さない。 */
  auto_warmup?: boolean;
};

/** 選択中モデルの情報。 */
export type IrodoriModelInfo = {
  source: string;
  kind: "hf" | "local";
  resolved: string | null;
  downloaded: boolean;
  /** モデル世代（"v5" / "v4"）。古いエンジンは返さない。 */
  generation?: "v4" | "v5";
  /** v5 モデルか。 */
  v5?: boolean;
  /** Voice / Style キャプション分離に対応するか（v5）。 */
  separateCaptions?: boolean;
  /** インライン演技タグ（[...] / <...>）に対応するか（v5）。 */
  inlineTags?: boolean;
  /** v5 Continuation に対応するか。 */
  continuation?: boolean;
  flowParameterization: string;
  meanflow: boolean;
  /** DeNA PDD 蒸留モデル（2step / 4step 固定、CFG 蒸留済み）か。 */
  pdd?: boolean;
  /** PDD 蒸留モデルの固定ステップ数（2 または 4）。PDD 以外は null。 */
  pddSteps?: number | null;
  /** 全行共通の既定ステップ数（設定の default_steps）。 */
  defaultSteps: number;
  /** モデル自身の既定（MeanFlow なら4、RF なら8）。古いエンジンは返さない。 */
  modelDefaultSteps?: number;
  metadataAvailable: boolean;
  /** 量子化モデルの種類（int4_weight_only など）。量子化でなければ null。 */
  quantization?: string | null;
  /** モデルが使うテキストのトークナイザ。語彙分割を当てるかの判定に使う。 */
  textTokenizerRepo?: string | null;
  /** 前のセリフから続けて生成できるモデルか（use_latent_prefix または v5）。古いエンジンは返さない。 */
  blockwise?: boolean;
  /** 次のセリフも読んで生成（先読み）できるモデルか（v4 Blockwise のみ）。 */
  blockwiseLookahead?: boolean;
  /** 1 セリフの最大文字数（v4 は 256、v5 は 1024）。 */
  maxTextChars?: number;
  license?: string;
  licenseUrl?: string;
};

/** 語彙分割がいま選択中のモデルに効くか（GET /irodori/settings の tokenSplit）。 */
export type IrodoriTokenSplitState = {
  threshold: IrodoriTokenSplitThreshold;
  /** true なら、v4 Small 系（modernbert-ja）のモデルで、境目が none でなければ当てる。 */
  applies: boolean;
  /** true なら、v5 のモデルで、境目の代わりに v5 の分け方辞書の語だけを分ける。古いエンジンは返さない。 */
  listed?: boolean;
  /** v5 の分け方辞書の語数（listed のとき）。古いエンジンは返さない。 */
  listedWords?: number;
  modelTokenizer: string | null;
  /** 文節の頭でも分ける設定か。古いエンジンは返さない。 */
  bunsetsu?: boolean;
  /** 文節の区切りに使う MeCab（fugashi・unidic-lite）が入っているか。古いエンジンは返さない。 */
  bunsetsuAvailable?: boolean;
};

/** エンジンが持つ進捗（生成だけでなくモデル取得でも動く）。 */
export type IrodoriProgress = {
  active: boolean;
  percent: number;
  stage: string;
};

/** Rust 版エンジンが plan を持つモデルの概要（GET /irodori/settings の engineModels）。 */
export type IrodoriRustModelSummary = {
  id: string;
  label: string;
  sources: string[];
  precision: string;
  quantization?: string | null;
  blockwise: boolean;
  prefixSeconds?: number;
  flowParameterization?: string;
  planFolder?: string;
};

/** GET /irodori/settings の応答。 */
export type IrodoriStatus = {
  settings: IrodoriSettings;
  loaded: boolean;
  /** models フォルダ内のローカルモデル（フォルダからの相対パス） */
  models?: string[];
  /** Rust 版エンジンが読み込み可能な plan 済みモデル一覧 */
  engineModels?: IrodoriRustModelSummary[];
  modelFolder: string;
  speakerFolder: string;
  availableBackends: Record<string, boolean>;
  progress: IrodoriProgress;
  modelInfo?: IrodoriModelInfo;
  tokenSplit?: IrodoriTokenSplitState;
};

/** ストレージ一覧の1項目（モデル・TensorRT キャッシュなど）。 */
export type IrodoriStorageEntry = {
  id: string;
  kind:
    | "hf"
    | "local"
    | "asr"
    | "trt"
    | "trt-build"
    | "codec"
    | "codec-build"
    | "legacy";
  path: string;
  label: string;
  detail: string;
  /** in_use: 使用中 / unused: 未使用だが有効 / stale: もう使われない / required: 必須 */
  status: "in_use" | "unused" | "stale" | "required";
  deletable: boolean;
  note: string;
  bytes: number;
  modified: number | null;
};

/** GET /irodori/storage と POST /irodori/storage/delete の応答。 */
export type IrodoriStorageStatus = {
  entries: IrodoriStorageEntry[];
  totalBytes: number;
  /** TensorRT plan とモデルの照合（ハッシュ計算）を裏で実行中。 */
  identifying: boolean;
  scannedAt: number;
  freedBytes?: number;
};

/** 話者学習でベースに選べるモデル（v4.1 Small / v5 Small で手元にあるもの）。 */
export type IrodoriSpeakerTrainBaseModel = {
  path: string;
  label: string;
  source: "local" | "huggingface";
  generation?: "v4" | "v5";
  /** まだ手元に無く、学習を始めるときに取得する。 */
  download?: boolean;
};

/** 学習の設定（数・選択）。エンジンの既定値と同じ形。 */
export type IrodoriSpeakerTrainSettings = {
  /** 話者埋め込みのトークン数（1〜64、既定 64）。 */
  tokens: number;
  /** 初期値の作り方: kmeans = ノルム保存 K-Means（既定） / avg = 従来の区間平均。 */
  initMode: "kmeans" | "avg";
  steps: number;
  lr: number;
  /** constant = 一定 / cosine = 最後に向けて 0 近くまで下げる。 */
  lrSchedule: "constant" | "cosine";
  warmup: number;
  /** 0 = 自動（GPU 16 / CPU 4）。 */
  batch: number;
  durWeight: number;
  /** 検証に回す音声の割合（0 で検証しない）。 */
  valFrac: number;
  /** 検証の間隔（ステップ）。0 = 自動。 */
  valEvery: number;
  /** 保存する話者: last = 最後 / best = 検証 loss が一番低かったとき。 */
  keep: "last" | "best";
  seed: number;
};

export type IrodoriSpeakerTrainNumberKey = Exclude<
  keyof IrodoriSpeakerTrainSettings,
  "lrSchedule" | "keep" | "initMode"
>;

/** 過去の学習（speakers/学習した話者/<名前>/<名前>.train.json）の一覧の 1 件。 */
export type IrodoriSpeakerTrainRun = {
  name: string;
  generation?: "v4" | "v5";
  created: string | null;
  steps: number | null;
  lr: number | null;
  /** loss の履歴があるか（グラフで比べられるか）。 */
  hasHistory: boolean;
  metrics: Partial<IrodoriSpeakerTrainMetrics>;
};

/** GET /irodori/speaker-train/options の応答。 */
export type IrodoriSpeakerTrainOptions = {
  baseModels: IrodoriSpeakerTrainBaseModel[];
  /** 最初に選んでおくモデルの path（v5 Small）。古いエンジンは返さない。 */
  defaultBaseModel?: string;
  cudaAvailable: boolean;
  defaults: IrodoriSpeakerTrainSettings & {
    speed: "learn" | "keep";
    device: "cuda" | "cpu";
  };
  /** 数の設定で選べる範囲 [下限, 上限]。 */
  limits: Record<IrodoriSpeakerTrainNumberKey, [number, number]>;
  /** これより少ない本数では検証に取り分けない。 */
  valMinTotal: number;
  speakerFolder: string;
  /** すでにある学習した話者の名前。 */
  existing: string[];
  /** 世代ごとの既存の学習話者名（v4 / v5 で同名共存できる）。 */
  existingByGeneration?: { v4: string[]; v5: string[] };
  runs: IrodoriSpeakerTrainRun[];
};

/** POST /irodori/speaker-train/start の要求。 */
export type IrodoriSpeakerTrainRequest = IrodoriSpeakerTrainSettings & {
  name: string;
  dataDir: string;
  baseModel: string;
  speed: "learn" | "keep";
  device: "auto" | "cuda" | "cpu";
  verifyText: boolean;
  overwrite: boolean;
};

/** 学習中の記録（学習: report_every ステップごとの平均）。 */
export type IrodoriSpeakerTrainPoint = {
  step: number;
  /** RF（速度場）の loss。 */
  loss: number;
  /** 時間予測の loss（Huber、log フレーム）。 */
  dur: number;
  /** 時間予測の誤差（秒）。 */
  dur_mae_sec: number;
  lr: number;
  /** 話者埋め込みの勾配ノルム。 */
  grad: number;
  /** 初期値（ゼロショット）からの変化（‖今 − 初期値‖ ÷ ‖初期値‖）。 */
  drift: number;
  steps_per_sec: number;
  elapsed_sec: number;
};

/** 検証の記録（決まった t・雑音で測った loss）。step 0 は学習前（ゼロショット）。 */
export type IrodoriSpeakerTrainValPoint = {
  step: number;
  loss: number;
  dur_mae_sec: number;
  /** その時点で一番低かった。 */
  best?: boolean;
};

export type IrodoriSpeakerTrainHistory = {
  train: IrodoriSpeakerTrainPoint[];
  val: IrodoriSpeakerTrainValPoint[];
};

/** 学習で実際に使った設定（自動の値を決めた後）。 */
export type IrodoriSpeakerTrainConfig = {
  batch: number;
  grad_ckpt: number;
  dtype: string;
  tokens?: number;
  init_mode?: "kmeans" | "avg";
  train_clips: number;
  val_clips: number;
  val_points: number;
  val_every: number;
  report_every: number;
  lr: number;
  lr_schedule: string;
  warmup: number;
  steps: number;
  dur_weight: number;
  params: number;
  keep: string;
  seed: number;
};

export type IrodoriSpeakerTrainMetrics = {
  actual_over_predicted: number;
  pace_vs_base: number;
  train_seconds: number;
  peak_vram_gb?: number;
  steps_done?: number;
  saved_step?: number;
  stopped_at?: number;
  final_train_loss?: number | null;
  drift?: number;
  val_loss_init?: number;
  val_loss_final?: number;
  val_loss_best?: number;
  best_step?: number;
  val_loss_saved?: number;
  val_dur_mae_sec_init?: number;
  val_dur_mae_sec_saved?: number;
};

/** 学習した結果（speaker_train.py の run の戻り値）。 */
export type IrodoriSpeakerTrainResult = {
  name: string;
  speaker_file: string;
  record: string;
  data: {
    files: number;
    unreadable: number;
    too_short: number;
    transcribed: number;
    text_replaced_by_asr: number;
    no_text: number;
    too_long: number;
    used: number;
    used_minutes: number;
    val?: number;
  };
  metrics: IrodoriSpeakerTrainMetrics;
};

/** GET /irodori/speaker-train/record?name= の応答（.train.json の中身）。古い記録には history・settings が無い。 */
export type IrodoriSpeakerTrainRecord = {
  version: number;
  name: string;
  created: string;
  steps: number;
  lr: number;
  speed: "learn" | "keep";
  dur_weight: number;
  batch?: number;
  settings?: {
    tokens?: number;
    init_mode?: "kmeans" | "avg";
    steps: number;
    lr: number;
    lr_schedule: "constant" | "cosine";
    warmup: number;
    batch: number;
    dur_weight: number;
    speed: "learn" | "keep";
    val_frac: number;
    val_every: number;
    keep: "last" | "best";
    seed: number;
  };
  metrics: Partial<IrodoriSpeakerTrainMetrics>;
  history?: IrodoriSpeakerTrainHistory;
};

/** GET /irodori/speaker-train の応答。 */
export type IrodoriSpeakerTrainStatus = {
  state: "idle" | "running" | "done" | "error" | "cancelled";
  percent: number;
  stage: string;
  message: string;
  log: string[];
  result: IrodoriSpeakerTrainResult | null;
  error: string | null;
  params: IrodoriSpeakerTrainRequest | null;
  startedAt: number | null;
  finishedAt: number | null;
  detail: {
    step?: number;
    steps?: number;
    eta_sec?: number;
    vram_gb?: number;
  };
  config: IrodoriSpeakerTrainConfig | null;
  history: IrodoriSpeakerTrainHistory;
  /** 「保存して終える」を押した。 */
  stopRequested: boolean;
};

/** 最後に使った話者を localStorage に保存し、次回起動時の初期話者として復元する。 */
const LAST_VOICE_STORAGE_KEY = "kataribe:last-voice";

export type IrodoriLastVoice = {
  speakerId: string;
  styleId: number;
  speakerName?: string;
};

export function saveLastUsedVoice(voice: IrodoriLastVoice): void {
  try {
    if (typeof localStorage === "undefined") return;
    localStorage.setItem(LAST_VOICE_STORAGE_KEY, JSON.stringify(voice));
  } catch {
    /* localStorage が使えない環境では記憶を省略する */
  }
}

export function loadLastUsedVoice(): IrodoriLastVoice | null {
  try {
    if (typeof localStorage === "undefined") return null;
    const raw = localStorage.getItem(LAST_VOICE_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<IrodoriLastVoice>;
    if (
      typeof parsed.speakerId === "string" &&
      parsed.speakerId !== "" &&
      typeof parsed.styleId === "number" &&
      Number.isFinite(parsed.styleId)
    ) {
      return {
        speakerId: parsed.speakerId,
        styleId: parsed.styleId,
        speakerName:
          typeof parsed.speakerName === "string" && parsed.speakerName !== ""
            ? parsed.speakerName
            : undefined,
      };
    }
    return null;
  } catch {
    return null;
  }
}

export function resolveLastUsedVoice<
  T extends { engineId: string; speakerId: string; styleId: number },
>(
  voices: readonly T[],
  getSpeakerName: (voice: T) => string | undefined,
): T | undefined {
  const saved = loadLastUsedVoice();
  if (!saved) return undefined;
  const exact = voices.find(
    (v) => v.speakerId === saved.speakerId && v.styleId === saved.styleId,
  );
  if (exact) return exact;
  const bySpeakerId = voices.find((v) => v.speakerId === saved.speakerId);
  if (bySpeakerId) return bySpeakerId;
  if (saved.speakerName) {
    return voices.find((v) => getSpeakerName(v) === saved.speakerName);
  }
  return undefined;
}

/** 速度検証・語彙確認ダイアログの対象 AudioKey（null で非表示）。 */
export const irodoriInspectAudioKey = ref<string | null>(null);

export function openIrodoriInspectDialog(audioKey: string): void {
  irodoriInspectAudioKey.value = audioKey;
}

export function closeIrodoriInspectDialog(): void {
  irodoriInspectAudioKey.value = null;
}

export type IrodoriTimingPhaseDetail = {
  name: string;
  ms: number;
};

export type IrodoriTimingGroup = {
  key: "preprocess" | "duration" | "generate" | "decode";
  label: string;
  ms: number;
  details: IrodoriTimingPhaseDetail[];
};

export type IrodoriTimingVram = {
  usedMb: number;
  totalMb: number;
  reservedMb: number;
  peakMb: number;
  allocMb: number;
};

/** CUDA Graph でリプレイする処理 1 つ分の、その行での回数。 */
export type IrodoriTimingCudaGraphPart = {
  name: string;
  label: string;
  /** 記録済みのグラフを流した回数 */
  replays: number;
  /** 初めての形なので記録した回数（記録した回は速くならない） */
  captures: number;
  /** 記録できない・対象外で普通に実行した回数 */
  eager: number;
};

export type IrodoriTimingCudaGraph = {
  enabled: boolean;
  /** 使わないときの理由（省VRAM・Rust 版 v5 など） */
  reason?: string | null;
  parts: IrodoriTimingCudaGraphPart[];
};

export type IrodoriCudaGraphSummary = {
  state: "replay" | "capture" | "partial" | "eager" | "none" | "off";
  /** 上のバッジの文言 */
  label: string;
  /** 下の欄の見出し（「4 か所すべてリプレイ」など） */
  headline: string;
  color: string;
  icon: string;
  tooltip: string;
  /** リプレイが 1 回でもあった処理の数 */
  replayedParts: number;
  totalParts: number;
};

/** 速度検証の言葉の説明（下の欄に添える） */
export const IRODORI_CUDA_GRAPH_LEGEND =
  "リプレイ＝前に記録した GPU の手順をまとめて流す（速い）。初回記録＝初めての長さなので手順を記録した回（この回は速くならず、次から速い）。通常実行＝記録せずに普通に計算。";

/** 速度検証パネルのバッジ用に、その行で CUDA Graph をどう使ったかをまとめる（古いエンジンは undefined）。 */
export function irodoriCudaGraphSummary(
  graph: IrodoriTimingCudaGraph | null | undefined,
): IrodoriCudaGraphSummary | undefined {
  if (!graph) return undefined;
  const parts = graph.enabled ? graph.parts : [];
  const totalParts = parts.length;
  const replayedParts = parts.filter((p) => p.replays > 0).length;
  const base = { replayedParts, totalParts };
  if (!graph.enabled) {
    const reason = graph.reason ?? "CUDA Graph を使っていません";
    return {
      ...base,
      state: "off",
      label: "CUDA Graph なし",
      headline: `使っていない（${reason}）`,
      color: "grey",
      icon: "block",
      tooltip: reason,
    };
  }
  if (totalParts === 0) {
    return {
      ...base,
      state: "none",
      label: "CUDA Graph 対象なし",
      headline: "この行では対象の処理なし",
      color: "grey",
      icon: "remove",
      tooltip: "この行ではリプレイの対象になる処理が呼ばれませんでした",
    };
  }
  const capturedParts = parts.filter((p) => p.captures > 0).length;
  const eagerParts = parts.filter((p) => p.eager > 0).length;
  if (capturedParts > 0) {
    return {
      ...base,
      state: "capture",
      label: `CUDA Graph 初回記録あり（リプレイ ${replayedParts}/${totalParts} か所）`,
      headline: `${totalParts} か所中 ${capturedParts} か所は初回記録（次からリプレイ）`,
      color: "orange",
      icon: "radio_button_checked",
      tooltip:
        "初めての長さの処理を記録しました。記録した回は速くなりません。同じ長さなら次からリプレイで速くなります。",
    };
  }
  if (eagerParts === 0) {
    return {
      ...base,
      state: "replay",
      label: `CUDA Graph リプレイ ${replayedParts}/${totalParts} か所`,
      headline: `${totalParts} か所すべてリプレイ`,
      color: "positive",
      icon: "bolt",
      tooltip: "対象の処理はすべて記録済みの手順をリプレイしました",
    };
  }
  if (replayedParts === 0) {
    return {
      ...base,
      state: "eager",
      label: "CUDA Graph 通常実行（リプレイなし）",
      headline: `${totalParts} か所とも通常実行`,
      color: "grey",
      icon: "remove",
      tooltip: "対象の処理はリプレイできず、普通に計算しました",
    };
  }
  return {
    ...base,
    state: "partial",
    label: `CUDA Graph 一部リプレイ ${replayedParts}/${totalParts} か所`,
    headline: `${totalParts} か所中 ${replayedParts} か所リプレイ・残りは通常実行`,
    color: "amber-8",
    icon: "bolt",
    tooltip: "一部の処理はリプレイ、残りは普通に計算しました",
  };
}

/** 処理の名前 → 速度検証のどの段階で動くか（v4・v5・Rust の DiT）。 */
const CUDA_GRAPH_PART_PHASE: Record<string, IrodoriTimingGroup["key"]> = {
  text_encoder: "duration",
  caption_encoder: "duration",
  duration_predictor: "duration",
  duration_tail: "duration",
  context_kv: "generate",
  prefix_kv: "generate",
  prefix_encoder: "generate",
  dit: "generate",
};

export type IrodoriCudaGraphPartView = {
  name: string;
  label: string;
  /** 動く段階。知らない名前は undefined（下の欄にまとめて出す） */
  phase: IrodoriTimingGroup["key"] | undefined;
  state: "replay" | "capture" | "mixed" | "eager";
  /** 「リプレイ」「初回記録」「通常実行」など */
  statusText: string;
  icon: string;
  tooltip: string;
};

const times = (n: number) => (n > 1 ? `×${n}` : "");

/** 処理 1 つ分を、段階のカードに出す形にする。 */
export function irodoriCudaGraphPartView(
  part: IrodoriTimingCudaGraphPart,
): IrodoriCudaGraphPartView {
  const base = {
    name: part.name,
    label: part.label,
    phase: CUDA_GRAPH_PART_PHASE[part.name],
  };
  const counts = [
    part.replays > 0 ? `リプレイ ${part.replays} 回` : "",
    part.captures > 0 ? `初回記録 ${part.captures} 回` : "",
    part.eager > 0 ? `通常実行 ${part.eager} 回` : "",
  ]
    .filter((s) => s !== "")
    .join("・");
  if (part.captures > 0) {
    return {
      ...base,
      state: "capture",
      statusText:
        part.replays > 0
          ? `初回記録${times(part.captures)}＋リプレイ${times(part.replays)}`
          : `初回記録${times(part.captures)}`,
      icon: "radio_button_checked",
      tooltip: `${counts}（記録した回は速くならず、次から速い）`,
    };
  }
  if (part.replays > 0 && part.eager === 0) {
    return {
      ...base,
      state: "replay",
      statusText: `リプレイ${times(part.replays)}`,
      icon: "bolt",
      tooltip: counts,
    };
  }
  if (part.replays > 0) {
    return {
      ...base,
      state: "mixed",
      statusText: `リプレイ${times(part.replays)}・通常${times(part.eager)}`,
      icon: "bolt",
      tooltip: counts,
    };
  }
  return {
    ...base,
    state: "eager",
    statusText: `通常実行${times(part.eager)}`,
    icon: "remove",
    tooltip: `${counts}（リプレイできる形でなかった）`,
  };
}

/** CUDA Graph のウォーミングアップの状態（/irodori/warmup）。Rust 版・古いエンジンには無い。 */
export type IrodoriWarmupStatus = {
  /** いま始められるか（TensorRT 版で CUDA Graph を使っていて、モデルを読み込み済み） */
  supported: boolean;
  /** 始められない理由 */
  reason: string | null;
  /** 待てば始められる理由（モデルの読み込み前・話者学習中）か */
  waiting?: boolean;
  /** 設定「操作が 1 分間ないときに自動でウォーミングアップ」 */
  autoEnabled: boolean;
  running: boolean;
  /** 済んだ段の数 / 全部の段の数 */
  done: number;
  total: number;
  /** いま動いている段（「話者名・中くらいの文」など） */
  current: string | null;
  /** 自動で始めた回か */
  auto: boolean;
  result: "done" | "nothing" | "cancelled" | "preempted" | "error" | null;
  message: string | null;
  /** エンジンが確保している VRAM（MB）の、ウォーミングアップの前と後。差が記録したグラフの分 */
  vramBeforeMb?: number | null;
  vramAfterMb?: number | null;
  /** 開始の要求に答えたとき: 始めたか・始めなかった理由 */
  started?: boolean;
  skipped?: string;
  /** 読み込んだモデルの番号（モデルを入れ替えるたびに増える） */
  loadId?: number;
};

/** 何も操作しない時間がこれだけ続いたら、自動でウォーミングアップする。 */
export const IRODORI_WARMUP_IDLE_MS = 60_000;

/**
 * ウォーミングアップする話者（スタイル ID）。プロジェクトのセリフで、そのエンジンの話者を上から順に重複なしで。
 */
export function irodoriWarmupSpeakers(
  audioKeys: readonly string[],
  audioItems: Record<
    string,
    { voice: { engineId: string; styleId: number } } | undefined
  >,
  engineId: string,
  limit = 8,
): number[] {
  const speakers: number[] = [];
  for (const key of audioKeys) {
    const voice = audioItems[key]?.voice;
    if (voice == undefined || voice.engineId !== engineId) continue;
    if (speakers.includes(voice.styleId)) continue;
    speakers.push(voice.styleId);
    if (speakers.length >= limit) break;
  }
  return speakers;
}

/** 自動でウォーミングアップを始めてよいか（設定オン・始められる・動いていない・放置が続いた・生成や再生をしていない）。 */
/**
 * モデルを読み込んだ直後か。始められない状態から始められる状態になったときと、
 * モデルの番号が変わったとき（設定での入れ替えは「読み込み前」が見えないことがある）。
 */
export function isNewIrodoriWarmupLoad(
  prev: IrodoriWarmupStatus | undefined,
  next: IrodoriWarmupStatus,
): boolean {
  if (!next.supported) return false;
  if (prev?.supported !== true) return true;
  return (
    next.loadId != undefined &&
    prev.loadId != undefined &&
    next.loadId !== prev.loadId
  );
}

export function shouldAutoWarmup(params: {
  status: IrodoriWarmupStatus | undefined;
  idleMs: number;
  busy: boolean;
  /** 最後の操作のあと、もう自動で頼んだか */
  triedSinceActivity: boolean;
  idleThresholdMs?: number;
}): boolean {
  const { status, idleMs, busy, triedSinceActivity } = params;
  if (status == undefined || busy || triedSinceActivity) return false;
  if (!status.autoEnabled || !status.supported || status.running) return false;
  return idleMs >= (params.idleThresholdMs ?? IRODORI_WARMUP_IDLE_MS);
}

export type IrodoriTimingRecord = {
  id: number;
  timestamp: number;
  text: string;
  speaker: string;
  backend: string | null;
  model: string | null;
  codecDecoder?: string | null;
  steps?: number | null;
  continuation?: boolean;
  totalMs: number;
  audioSec: number | null;
  rtf: number | null;
  groups: IrodoriTimingGroup[];
  rawPhases: IrodoriTimingPhaseDetail[];
  vram: IrodoriTimingVram | null;
  /** 古いエンジンは返さない */
  cudaGraph?: IrodoriTimingCudaGraph | null;
};

export type IrodoriTimingsResponse = {
  items: IrodoriTimingRecord[];
  backend: string | null;
  model: string | null;
  codecDecoder?: string | null;
  vram: IrodoriTimingVram | null;
};

export type IrodoriTokenItem =
  | { split: true }
  | {
      split?: false;
      text: string;
      id: number;
      score: number;
      low: boolean;
      tag?: boolean;
      changed?: boolean;
      from?: string;
    };

export type IrodoriTokenizeResultItem = {
  text: string;
  original: IrodoriTokenItem[];
  tokens: IrodoriTokenItem[];
};

export type IrodoriTokenizeResponse = {
  available: boolean;
  source: string;
  threshold: number | null;
  applies: boolean;
  listed: boolean;
  bunsetsu: boolean;
  results: IrodoriTokenizeResultItem[];
  preparedTexts?: string[];
};

export type IrodoriTokenizeRequest = {
  texts: string[];
  apply_reading?: boolean;
  english_reading?: IrodoriEnglishReading;
  english_spacing?: IrodoriEnglishSpacing;
  kana_style?: IrodoriKanaStyle;
  token_split?: IrodoriTokenSplit;
  acting_tags?: boolean;
};
