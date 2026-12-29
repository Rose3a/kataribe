import { z } from "zod";
import type { AltPortInfos } from "@/store/type";
import type { Result } from "@/type/result";
import {
  type HotkeySettingType,
  hotkeySettingSchema,
  getDefaultHotkeySettings,
} from "@/domain/hotkeyAction";

const urlStringSchema = z.url().brand("URL");
export type UrlString = z.infer<typeof urlStringSchema>;
export const UrlString = (url: string): UrlString => urlStringSchema.parse(url);

export const engineIdSchema = z.string().brand<"EngineId">();
export type EngineId = z.infer<typeof engineIdSchema>;

/** 使うエンジンの種類。Python は安定版、Rust は Nightly 版。 */
export type EngineBackend = "python" | "rust";

export type EngineBackendInfo = {
  /** 保存されている選択。 */
  backend: EngineBackend;
  /** Rust 版（exe と plans）が導入済みか。 */
  rustAvailable: boolean;
  /** Python 版の部品（PyTorch）が残っているか。消してあれば Python 版は動かせない。 */
  pytorchPresent: boolean;
  /** 設定の「デバッグコンソールを表示」（エンジンのログと速度・VRAM を別の窓に出す）。 */
  debugConsole: boolean;
  /** Rust 版が起動に失敗して自動で戻した（または戻せなかった）ときの知らせ。見たら ackEngineFallback で消す。 */
  fallbackNotice?: EngineFallbackNotice;
};

export type EngineFallbackNotice = {
  /** 失敗の理由（エンジンのエラーメッセージ）。 */
  reason: string;
  /** true なら Python 版へ自動で戻した。false は PyTorch が無くて戻せなかった。 */
  switchedToPython: boolean;
  at: string;
};

/** エディタから入れる／消せる部品。 */
export type ComponentId = "pytorch" | "trt-python" | "triton-windows" | "rust";
export type ComponentActionTarget = ComponentId | "rust-plan" | "uv-cache";

export type ComponentRow = {
  id: ComponentId;
  installed: boolean;
  /** 今ディスクで使っている量（バイト）。 */
  bytes: number;
  /** 入れるときのおおよその量（バイト）。分からなければ 0。 */
  approxInstallBytes: number;
  canInstall: boolean;
  /** pytorch: setup が選んだ CPU/CUDA。rust: no-distribution（配布物なし）/ release。 */
  note: string;
  removedOnPurpose?: boolean;
};

export type ComponentsList = {
  box: string;
  backend: string;
  venvPresent: boolean;
  components: ComponentRow[];
  /** Rust 版の plan（shared は共通分）。 */
  rustPlans: { id: string; label: string; bytes: number }[];
  rustPlansBytes: number;
  rustVersion: {
    version?: string;
    trt?: string | null;
    compat?: number;
  } | null;
  uvCacheBytes: number;
  /** Rust 版が、TensorRT の DLL をこれからダウンロードする必要があるか（Python 側の TensorRT も無いとき）。 */
  rustNeedsTrtDownload: boolean;
  /** コピー元の exe が、導入済みのものと plan の形式などが違い、plan の作り直しが要るか。 */
  rustPlansStale: boolean;
  /** コピー元の exe の `version`（plan_format・compat ほか）。 */
  rustSourceVersion: {
    version?: string;
    plan_format?: number;
    compat?: number;
  } | null;
  /** Rust 版が自分用の TensorRT の DLL を持っていないか。 */
  rustOwnTrtMissing: boolean;
  /** NVIDIA TensorRT の使用許諾（同意した版かどうか）。 */
  trtLicense: { version: string; url: string; accepted: boolean };
  nvidiaGpu: boolean;
};

export type ComponentActionRequest = {
  /** accept-trt-license は NVIDIA TensorRT の使用許諾への同意を記録するだけ（component は見ない）。 */
  action: "install" | "remove" | "accept-trt-license";
  component: ComponentActionTarget;
  /** rust-plan の plan id。 */
  name?: string;
  /** pytorch を消すとき uv のキャッシュに残った wheel も消す。 */
  purgeCache?: boolean;
  /** NVIDIA TensorRT の使用許諾に同意したうえでの呼び出し（同意した版と日時が記録される）。 */
  acceptTrtLicense?: boolean;
};

export type ComponentJobResult = {
  ok: boolean;
  /** components.ps1 のエラーコード（rust-source-missing など）。 */
  errorCode?: string;
  errorMessage?: string;
  bytes?: number;
  /** 処理のためにエンジンを止めたか（呼び出し側が再起動する）。 */
  engineStopped: boolean;
};

export type ComponentJobState = {
  running: boolean;
  percent: number;
  text: string;
  log: string;
};
export const EngineId = (id: string): EngineId => engineIdSchema.parse(id);

export const speakerIdSchema = z.string().brand<"SpeakerId">();
export type SpeakerId = z.infer<typeof speakerIdSchema>;
export const SpeakerId = (id: string): SpeakerId => speakerIdSchema.parse(id);

export const styleIdSchema = z.number().brand<"StyleId">();
export type StyleId = z.infer<typeof styleIdSchema>;
export const StyleId = (id: number): StyleId => styleIdSchema.parse(id);

export const audioKeySchema = z.string().brand<"AudioKey">();
export type AudioKey = z.infer<typeof audioKeySchema>;
export const AudioKey = (id: string): AudioKey => audioKeySchema.parse(id);

export const presetKeySchema = z.string().brand<"PresetKey">();
export type PresetKey = z.infer<typeof presetKeySchema>;
export const PresetKey = (id: string): PresetKey => presetKeySchema.parse(id);

export const voiceIdSchema = z.string().brand<"VoiceId">();
export type VoiceId = z.infer<typeof voiceIdSchema>;
export const VoiceId = (voice: Voice): VoiceId =>
  voiceIdSchema.parse(`${voice.engineId}:${voice.speakerId}:${voice.styleId}`);

export const noteIdSchema = z.string().brand<"NoteId">();
export type NoteId = z.infer<typeof noteIdSchema>;
export const NoteId = (id: string): NoteId => noteIdSchema.parse(id);

export const commandIdSchema = z.string().brand<"CommandId">();
export type CommandId = z.infer<typeof commandIdSchema>;
export const CommandId = (id: string): CommandId => commandIdSchema.parse(id);

export const trackIdSchema = z.string().brand<"TrackId">();
export type TrackId = z.infer<typeof trackIdSchema>;
export const TrackId = (id: string): TrackId => trackIdSchema.parse(id);

export const defaultToolbarButtonSetting: ToolbarSettingType = [
  "PLAY_CONTINUOUSLY",
  "STOP",
  "EXPORT_AUDIO_SELECTED",
  "EMPTY",
  "UNDO",
  "REDO",
];

export interface Sandbox {
  getAltPortInfos(): Promise<AltPortInfos>;
  getInitialProjectFilePath(): Promise<string | undefined>;
  showSaveDirectoryDialog(obj: { title: string }): Promise<string | undefined>;
  showOpenDirectoryDialog(obj: { title: string }): Promise<string | undefined>;
  showOpenFileDialog(obj: {
    title: string;
    name: string;
    mimeType: string;
    extensions: string[];
    defaultPath?: string;
  }): Promise<string | undefined>;
  showSaveFileDialog(obj: {
    title: string;
    name: string;
    extensions: string[];
    defaultPath?: string;
  }): Promise<string | undefined>;
  writeFile(obj: {
    filePath: string;
    buffer: ArrayBuffer | Uint8Array;
  }): Promise<Result<undefined>>;
  readFile(obj: { filePath: string }): Promise<Result<Uint8Array>>;
  isAvailableGPUMode(): Promise<boolean>;
  isMaximizedWindow(): Promise<boolean>;
  registerIpcHandler(listeners: {
    loadProjectFile: (obj: { filePath: string }) => void;
    detectMaximized: () => void;
    detectUnmaximized: () => void;
    detectedEngineError: (obj: { engineId: EngineId }) => void;
    detectPinned: () => void;
    detectUnpinned: () => void;
    detectEnterFullscreen: () => void;
    detectLeaveFullscreen: () => void;
    checkEditedAndNotSave: (obj: {
      nextAction: "close" | "reload" | "switchToWelcome";
      isMultiEngineOffMode?: boolean;
    }) => void;
    detectResized: (obj: { width: number; height: number }) => void;
  }): void;
  closeWindow(): void;
  launchWelcomeWindow(): void;
  minimizeWindow(): void;
  toggleMaximizeWindow(): void;
  toggleFullScreen(): void;
  zoomIn(): void;
  zoomOut(): void;
  zoomReset(): void;
  logError(...params: unknown[]): void;
  logWarn(...params: unknown[]): void;
  logInfo(...params: unknown[]): void;
  openLogDirectory(): void;
  engineInfos(): Promise<EngineInfo[]>;
  restartEngine(engineId: EngineId): Promise<void>;
  openEngineDirectory(engineId: EngineId): void;
  hotkeySettings(newData?: HotkeySettingType): Promise<HotkeySettingType[]>;
  /** 使うエンジン（Python 版 / Rust 版）の選択と、Rust 版が置かれているか。 */
  getEngineBackend(): Promise<EngineBackendInfo>;
  /** 選択を保存する（反映にはエンジンの再起動が要る）。 */
  setEngineBackend(backend: EngineBackend): Promise<void>;
  /** デバッグコンソールの表示の切り替えを保存する（反映にはエンジンの再起動が要る）。 */
  setDebugConsole(enabled: boolean): Promise<void>;
  /** 「Rust 版が起動できなかった」知らせを見たことにする。 */
  ackEngineFallback(): Promise<void>;
  /** 部品（PyTorch・TensorRT・Rust 版）の有無と容量。 */
  listComponents(): Promise<ComponentsList>;
  /** 部品を入れる／消す。終わるまで返らない（進み具合は getComponentJob で読む）。使うエンジンは先に止める。 */
  runComponentAction(
    request: ComponentActionRequest,
  ): Promise<ComponentJobResult>;
  getComponentJob(): Promise<ComponentJobState>;
  checkFileExists(file: string): Promise<boolean>;
  changePinWindow(): void;
  getDefaultToolbarSetting(): Promise<ToolbarSettingType>;
  setNativeTheme(source: NativeThemeType): void;
  vuexReady(): void;
  getSetting<Key extends keyof ConfigType>(key: Key): Promise<ConfigType[Key]>;
  setSetting<Key extends keyof ConfigType>(
    key: Key,
    newValue: ConfigType[Key],
  ): Promise<ConfigType[Key]>;
  setEngineSetting(
    engineId: EngineId,
    engineSetting: EngineSettingType,
  ): Promise<void>;
  installVvppEngine(path: string): Promise<void>;
  uninstallVvppEngine(engineId: EngineId): Promise<void>;
  validateEngineDir(engineDir: string): Promise<EngineDirValidationResult>;
  reloadApp(obj: { isMultiEngineOffMode?: boolean }): Promise<void>;
  getPathForFile(file: File): Promise<string>;
  hasDownloadableDefaultEngine(): Promise<boolean>;
  getDownloadableDefaultEnginePackageIds(): Promise<EngineId[]>;
}

export type AppInfos = {
  name: string;
  version: string;
};

export type StyleType = "talk" | "singing_teacher" | "frame_decode" | "sing";

export type StyleInfo = {
  styleName?: string;
  styleId: StyleId;
  styleType?: StyleType;
  iconPath: string;
  portraitPath: string | undefined;
  mouthOpenPath?: string;
  blinkPath?: string;
  /** 母音ごとの口パーツ（あいうえお）。無ければ mouthOpenPath を使う。 */
  mouthPaths?: Partial<Record<"n" | "a" | "i" | "u" | "e" | "o", string>>;
  engineId: EngineId;
  voiceSamplePaths: string[];
};

export type MetasJson = {
  speakerName: string;
  speakerUuid: SpeakerId;
  /** Irodori-specific path below the configured speakers directory. */
  irodoriFolder?: string;
  /** Irodori speaker embedding generation ("v5" | "v4" | "voice" | null). */
  irodoriSpeakerGeneration?: "v5" | "v4" | "voice" | null;
  /** Compatibility against the active model ("exact" | "fallback" | "universal" | null). */
  irodoriGenerationMatch?: "exact" | "fallback" | "universal" | null;
  /** Speaker embedding token count (e.g. 64 or 16), or null for voice designs / no-speaker. */
  irodoriSpeakerTokens?: number | null;
  styles: Pick<StyleInfo, "styleName" | "styleId">[];
};

export type CharacterInfo = {
  portraitPath: string;
  credit?: string;
  metas: {
    speakerUuid: SpeakerId;
    speakerName: string;
    /** Irodori-specific path below the configured speakers directory. */
    irodoriFolder?: string;
    /** Irodori speaker embedding generation ("v5" | "v4" | "voice" | null). */
    irodoriSpeakerGeneration?: "v5" | "v4" | "voice" | null;
    /** Compatibility against the active model ("exact" | "fallback" | "universal" | null). */
    irodoriGenerationMatch?: "exact" | "fallback" | "universal" | null;
    /** Speaker embedding token count (e.g. 64 or 16), or null for voice designs / no-speaker. */
    irodoriSpeakerTokens?: number | null;
    styles: StyleInfo[];
    policy: string;
  };
};

export const updateInfoSchema = z.object({
  version: z.string(),
  descriptions: z.array(z.string()),
  contributors: z.array(z.string()),
});
export type UpdateInfo = z.infer<typeof updateInfoSchema>;

export type Voice = {
  engineId: EngineId;
  speakerId: SpeakerId;
  styleId: StyleId;
};

export type Encoding = "UTF-8" | "Shift_JIS";

export type AcceptRetrieveTelemetryStatus =
  | "Unconfirmed"
  | "Accepted"
  | "Refused";

export type AcceptTermsStatus = "Unconfirmed" | "Accepted" | "Rejected";

export type ActivePointScrollMode = "CONTINUOUSLY" | "PAGE" | "OFF";

export type SplitTextWhenPasteType = "PERIOD_AND_NEW_LINE" | "NEW_LINE" | "OFF";

export type EditorFontType = "default" | "os";

export const engineSettingSchema = z.object({
  useGpu: z.boolean().default(false),
  outputSamplingRate: z
    .union([z.number(), z.literal("engineDefault")])
    .default("engineDefault"),
});
export type EngineSettingType = z.infer<typeof engineSettingSchema>;

export const savingSettingSchema = z
  .object({
    fileEncoding: z.enum(["UTF-8", "Shift_JIS"]).default("UTF-8"),
    fileNamePattern: z.string().default(""), // NOTE: ファイル名パターンは拡張子を含まない
    fixedExportEnabled: z.boolean().default(false),
    avoidOverwrite: z.boolean().default(false),
    fixedExportDir: z.string().default(""),
    exportLab: z.boolean().default(false),
    exportText: z.boolean().default(false),
    outputStereo: z.boolean().default(false),
    audioOutputDevice: z.string().default(""),
    songTrackFileNamePattern: z.string().default(""),
  })
  .prefault({});

export type SavingSetting = z.infer<typeof savingSettingSchema>;

export type EngineSettings = Record<EngineId, EngineSettingType>;

export type DefaultStyleId = {
  engineId: EngineId;
  speakerUuid: SpeakerId;
  defaultStyleId: StyleId;
};

export const supportedFeaturesItemSchema = z.object({
  type: z.string(),
  value: z.boolean(),
  name: z.string(),
});

export const minimumEngineManifestSchema = z.object({
  name: z.string(),
  uuid: engineIdSchema,
  command: z.string(),
  port: z.number(),
  version: z.string(),
  supported_features: z.record(z.string(), supportedFeaturesItemSchema), // FIXME:JSON側はsnake_caseなので合わせているが、camelCaseに修正する
});

export type MinimumEngineManifestType = z.infer<
  typeof minimumEngineManifestSchema
>;

export type EngineInfo = {
  uuid: EngineId;
  protocol: string; // `http:`など
  hostname: string; // `example.com`など
  defaultPort: string; // `50021`など。空文字列もありえる。
  pathname: string; // `/engine`など。空文字列もありえる。
  name: string;
  path?: string; // エンジンディレクトリのパス
  version: string;
  executionEnabled: boolean;
  executionFilePath: string;
  executionArgs: string[];
  // エンジンの種類。
  // vvpp: vvppファイルから読み込んだエンジン
  // path: パスを指定して追加したエンジン
  type: "vvpp" | "path";
  isDefault: boolean; // デフォルトエンジンかどうか
};

export type Preset = {
  name: string;
  speedScale: number;
  pitchScale: number;
  intonationScale: number;
  volumeScale: number;
  pauseLengthScale: number;
  prePhonemeLength: number;
  postPhonemeLength: number;
  morphingInfo?: MorphingInfo;
};
export type PresetSliderKey =
  | keyof Omit<Preset, "name" | "morphingInfo">
  | "morphingRate";

export type MorphingInfo = {
  rate: number;
  targetEngineId: EngineId;
  targetSpeakerId: SpeakerId;
  targetStyleId: StyleId;
};

export type PresetConfig = {
  items: Record<string, Preset>;
  keys: string[];
};

export type MorphableTargetInfoTable = Record<
  StyleId,
  | undefined
  | Record<
      StyleId,
      {
        isMorphable: boolean;
      }
    >
>;

export type HotkeyReturnType =
  | void
  | boolean
  | Promise<void>
  | Promise<boolean>;

export const toolbarButtonTagSchema = z.enum([
  "PLAY_CONTINUOUSLY",
  "STOP",
  "EXPORT_AUDIO_SELECTED",
  "EXPORT_AUDIO_ALL",
  "EXPORT_AUDIO_CONNECT_ALL",
  "SAVE_PROJECT",
  "UNDO",
  "REDO",
  "IMPORT_TEXT",
  "EMPTY",
]);
export type ToolbarButtonTagType = z.infer<typeof toolbarButtonTagSchema>;

export const toolbarSettingSchema = toolbarButtonTagSchema;
export type ToolbarSettingType = z.infer<typeof toolbarSettingSchema>[];

// base: typeof electron.nativeTheme["themeSource"];
export type NativeThemeType = "system" | "light" | "dark";

export type MoraDataType =
  | "consonant"
  | "vowel"
  | "pitch"
  | "pause"
  | "voicing";

export type ThemeColorType =
  | "primary"
  | "display"
  | "display-on-primary"
  | "display-hyperlink"
  | "background"
  | "surface"
  | "warning"
  | "text-splitter-hover"
  | "active-point-focus"
  | "active-point-hover";

export type ThemeConf = {
  name: string;
  displayName: string;
  order: number;
  isDark: boolean;
  colors: {
    [K in ThemeColorType]: string;
  };
};

export const experimentalSettingSchema = z.object({
  enableInterrogativeUpspeak: z.boolean().default(false),
  enableMorphing: z.boolean().default(false),
  shouldKeepTuningOnTextChange: z.boolean().default(false),
  showSongParameterPanel: z.boolean().default(false),
});

export type ExperimentalSettingType = z.infer<typeof experimentalSettingSchema>;

export const splitterPositionSchema = z.object({
  portraitPaneWidth: z.number().optional(),
  audioInfoPaneWidth: z.number().optional(),
  audioDetailPaneHeight: z.number().optional(),
  parameterPanelHeight: z.number().optional(),
});
export type SplitterPositionType = z.infer<typeof splitterPositionSchema>;

export type ConfirmedTips = {
  tweakableSliderByScroll: boolean;
  engineStartedOnAltPort: boolean; // エンジンのポート変更の通知
  notifyOnGenerate: boolean; // 音声書き出し時の通知
};

// ルート直下にある雑多な設定値
export const rootMiscSettingSchema = z.object({
  openedEditor: z.enum(["talk", "song"]).default("talk"),
  editorFont: z.enum(["default", "os"]).default("default"),
  showTextLineNumber: z.boolean().default(false),
  showAddAudioItemButton: z.boolean().default(true),
  splitTextWhenPaste: z
    .enum(["PERIOD_AND_NEW_LINE", "NEW_LINE", "OFF"])
    .default("PERIOD_AND_NEW_LINE"),
  splitterPosition: splitterPositionSchema.default({}),
  enablePreset: z.boolean().default(false), // プリセット機能
  shouldApplyDefaultPresetOnVoiceChanged: z.boolean().default(false), // スタイル変更時にデフォルトプリセットを適用するか
  enableMultiEngine: z.boolean().default(false),
  enableMemoNotation: z.boolean().default(false), // メモ記法を有効にするか
  enableRubyNotation: z.boolean().default(false), // ルビ記法を有効にするか
  skipUpdateVersion: z.string().optional(), // アップデートをスキップしたバージョン
  undoableTrackOperations: z // ソングエディタでどのトラック操作をUndo可能にするか
    .object({
      soloAndMute: z.boolean().default(true),
      panAndGain: z.boolean().default(true),
    })
    .prefault({}),
  showSingCharacterPortrait: z.boolean().default(true), // ソングエディタで立ち絵を表示するか
  defaultLyricMode: z.enum(["doremi", "la"]).default("doremi"), // デフォルト歌詞の動作モード
  playheadPositionDisplayFormat: z
    .enum(["MINUTES_SECONDS", "MEASURES_BEATS"])
    .default("MINUTES_SECONDS"), // 再生ヘッド位置の表示モード
  enableKatakanaEnglish: z.boolean().default(true), // 未知の英単語をカタカナ読みに変換するかどうか
  enableMultiSelect: z.boolean().default(true), // 複数選択を有効にするかどうか
  showAudioLength: z.boolean().default(false), // 音声の長さを表示するかどうか
  // 再生中のセリフを、発話に合わせて文字ごとに表示するかどうか（時刻は ASR で測る）
  showPlaybackTextFollow: z.boolean().default(false),
  // 立ち絵の口パク。simple=開閉のみ、vowel=母音パーツがある場合の詳細切り替え
  lipSyncMode: z.enum(["off", "simple", "vowel"]).default("simple"),
  lipSyncSpeed: z.enum(["slow", "normal", "fast", "max"]).default("normal"),
  lipSyncBlink: z.enum(["off", "normal", "often"]).default("normal"),
  // 口パクのタイムライン。mora=セリフの文字数から推定、asr=生成音声の発話時刻から
  lipSyncTimeline: z.enum(["mora", "asr"]).default("mora"),
  // Irodori-TTS モデルの利用上の注意を確認したバージョン
  irodoriEthicsNoticeVersion: z.string().default(""),
  // 初回チュートリアルを表示・完了（またはスキップ）したバージョン
  irodoriTutorialVersion: z.string().default(""),
  // 話者IDごとに、確認済みの利用条件本文を識別する値
  reviewedIrodoriSpeakerPolicies: z.record(z.string(), z.string()).default({}),
  // セリフ生成後に裏で別シードのテイクを自動生成する合計テイク数（1 でオフ、既定 2、最大 5）
  irodoriAutoRetakeCount: z.number().int().min(1).max(5).default(1),
});
export type RootMiscSettingType = z.infer<typeof rootMiscSettingSchema>;

export function getConfigSchema({ isMac }: { isMac: boolean }) {
  return z.object({
    inheritAudioInfo: z.boolean().default(true),
    activePointScrollMode: z
      .enum(["CONTINUOUSLY", "PAGE", "OFF"])
      .default("OFF"),
    savingSetting: savingSettingSchema,
    hotkeySettings: hotkeySettingSchema
      .array()
      .default(getDefaultHotkeySettings({ isMac })),
    toolbarSetting: toolbarSettingSchema
      .array()
      .default(defaultToolbarButtonSetting),
    engineSettings: z.record(engineIdSchema, engineSettingSchema).default({}),
    userCharacterOrder: speakerIdSchema.array().default([]),
    defaultStyleIds: z
      .object({
        engineId: engineIdSchema
          .or(z.literal(EngineId("00000000-0000-0000-0000-000000000000")))
          .default(EngineId("00000000-0000-0000-0000-000000000000")),
        speakerUuid: speakerIdSchema,
        defaultStyleId: styleIdSchema,
      })
      .array()
      .default([]),
    presets: z
      .object({
        items: z
          .record(
            presetKeySchema,
            z.object({
              name: z.string(),
              speedScale: z.number(),
              pitchScale: z.number(),
              intonationScale: z.number(),
              volumeScale: z.number(),
              pauseLengthScale: z.number(),
              prePhonemeLength: z.number(),
              postPhonemeLength: z.number(),
              morphingInfo: z
                .object({
                  rate: z.number(),
                  targetEngineId: engineIdSchema,
                  targetSpeakerId: speakerIdSchema,
                  targetStyleId: styleIdSchema,
                })
                .optional(),
            }),
          )
          .default({}),
        keys: presetKeySchema.array().default([]),
      })
      .prefault({}),
    defaultPresetKeys: z.record(voiceIdSchema, presetKeySchema).default({}),
    currentTheme: z.string().default("Default"),
    experimentalSetting: experimentalSettingSchema.prefault({}),
    acceptRetrieveTelemetry: z
      .enum(["Unconfirmed", "Accepted", "Refused"])
      .default("Unconfirmed"),
    acceptTerms: z
      .enum(["Unconfirmed", "Accepted", "Rejected"])
      .default("Unconfirmed"),
    confirmedTips: z
      .object({
        tweakableSliderByScroll: z.boolean().default(false),
        engineStartedOnAltPort: z.boolean().default(false),
        notifyOnGenerate: z.boolean().default(false),
      })
      .prefault({}),
    registeredEngineDirs: z.string().array().default([]),
    recentlyUsedProjects: z.string().array().default([]),
    ...rootMiscSettingSchema.shape,
  });
}
export type ConfigType = z.infer<ReturnType<typeof getConfigSchema>>;

// workaround. SystemError(https://nodejs.org/api/errors.html#class-systemerror)が2022/05/19時点ではNodeJSの型定義に記述されていないためこれを追加しています。
export class SystemError extends Error {
  code?: string | undefined;
  constructor(message: string, code?: string) {
    super(message);

    this.name = new.target.name;
    this.code = code;

    if (Error.captureStackTrace) {
      Error.captureStackTrace(this, SystemError);
    }
  }
}

export type EngineDirValidationResult =
  | "ok"
  | "directoryNotFound"
  | "manifestNotFound"
  | "invalidManifest"
  | "notADirectory"
  | "alreadyExists";

export type VvppFilePathValidationResult = "ok" | "fileNotFound";

// base: Electron.MessageBoxReturnValue
// FIXME: MessageBoxUIの戻り値として使用したい値が決まったら書き換える
export interface MessageBoxReturnValue {
  response: number;
  checkboxChecked: boolean;
}

export const SandboxKey = "backend";

export type EditorType = "talk" | "song";
