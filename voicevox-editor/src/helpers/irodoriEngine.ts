/**
 * Irodori エンジン（ローカルの HTTP サーバ）との通信をまとめる。
 *
 * Irodori 固有の口はすべてこのファイルを通す。エンジンは起動ごとに作られる
 * セッショントークンを要求するので、取得・保持・エンジン再起動時の取り直し・
 * タイムアウトをここに集めてある。
 */
import { IRODORI_ALL_FEATURES, irodoriBackendInfo } from "@/domain/irodori";
import type {
  AsrTimelineResponse,
  IrodoriBackendInfo,
  IrodoriSession,
  IrodoriSettings,
  IrodoriSpeakerTrainOptions,
  IrodoriSpeakerTrainRecord,
  IrodoriSpeakerTrainRequest,
  IrodoriSpeakerTrainStatus,
  IrodoriStatus,
  IrodoriStorageStatus,
  IrodoriTimingsResponse,
  IrodoriTokenizeRequest,
  IrodoriTokenizeResponse,
  IrodoriWarmupStatus,
} from "@/domain/irodori";

const SESSION_TIMEOUT_MS = 5000;
const DEFAULT_TIMEOUT_MS = 30000;
/** 口パクのタイムラインは、初回だけASRモデルの取得を待つことがある。 */
const TIMELINE_TIMEOUT_MS = 60000;

const sessionTokens = new Map<string, string>();

/** 保持しているトークンを忘れる（エンジンの再起動や 403 のとき）。 */
export function forgetIrodoriSession(endpoint?: string): void {
  if (endpoint == undefined) sessionTokens.clear();
  else sessionTokens.delete(endpoint);
}

/** セッショントークンを取る。force で取り直す。 */
export async function irodoriSessionToken(
  endpoint: string,
  force = false,
): Promise<string> {
  if (force) sessionTokens.delete(endpoint);
  const cached = sessionTokens.get(endpoint);
  if (cached != undefined) return cached;
  const response = await fetch(`${endpoint}/irodori/session`, {
    signal: AbortSignal.timeout(SESSION_TIMEOUT_MS),
  });
  if (!response.ok)
    throw new Error(`engine session unavailable (${response.status})`);
  const { token } = (await response.json()) as IrodoriSession;
  sessionTokens.set(endpoint, token);
  return token;
}

export type IrodoriRequestInit = {
  method?: "GET" | "POST";
  /** JSON にして送る。Blob は中身をそのまま送る。 */
  body?: unknown;
  timeoutMs?: number;
  /** 呼び出し側から中断するためのシグナル（ストリーミング再生の停止用）。 */
  signal?: AbortSignal;
};

/**
 * Irodori 固有APIを叩く。
 *
 * トークンを付けて送り、403（エンジンが再起動してトークンが変わった場合）は
 * 新しいトークンで一度だけやり直す。
 */
export async function irodoriRequest(
  endpoint: string,
  path: string,
  init: IrodoriRequestInit = {},
): Promise<Response> {
  const { method = "GET", body, timeoutMs = DEFAULT_TIMEOUT_MS, signal } = init;
  const send = async (token: string) =>
    await fetch(`${endpoint}${path}`, {
      method,
      headers: {
        ...(body != undefined
          ? {
              "Content-Type":
                body instanceof Blob
                  ? "application/octet-stream"
                  : "application/json",
            }
          : {}),
        "X-Irodori-Session": token,
      },
      body:
        body == undefined || body instanceof Blob ? body : JSON.stringify(body),
      signal:
        signal == undefined
          ? AbortSignal.timeout(timeoutMs)
          : AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]),
    });
  let response = await send(await irodoriSessionToken(endpoint));
  if (response.status === 403) {
    response = await send(await irodoriSessionToken(endpoint, true));
  }
  return response;
}

async function readStatus(response: Response): Promise<IrodoriStatus> {
  if (!response.ok) {
    throw new Error(
      `設定の通信に失敗しました (${response.status}): ${await response.text()}`,
    );
  }
  return (await response.json()) as IrodoriStatus;
}

/**
 * /irodori/backend からエンジンの種類と機能を取って irodoriBackendInfo に反映する。
 * 古いエンジン（API なし・404）や通信失敗は、全部の機能が使えるものとして扱う。
 */
export async function refreshIrodoriBackend(endpoint: string): Promise<void> {
  let info: IrodoriBackendInfo = {
    backend: "python",
    version: "",
    features: { ...IRODORI_ALL_FEATURES },
  };
  try {
    const response = await irodoriRequest(endpoint, "/irodori/backend", {
      timeoutMs: SESSION_TIMEOUT_MS,
    });
    if (response.ok) {
      const body = (await response.json()) as Partial<IrodoriBackendInfo>;
      info = {
        backend: body.backend === "rust" ? "rust" : "python",
        version: typeof body.version === "string" ? body.version : "",
        compat: typeof body.compat === "number" ? body.compat : undefined,
        // 書かれていない機能は使えるものとして扱う
        features: { ...IRODORI_ALL_FEATURES, ...body.features },
      };
    }
  } catch {
    // 通信できないときも全部使えるまま
  }
  irodoriBackendInfo.value = info;
}

/** /irodori/settings から現在の状態を取る。 */
export async function fetchIrodoriStatus(
  endpoint: string,
  timeoutMs = DEFAULT_TIMEOUT_MS,
): Promise<IrodoriStatus> {
  return await readStatus(
    await irodoriRequest(endpoint, "/irodori/settings", { timeoutMs }),
  );
}

/** /irodori/settings に設定を保存する。 */
export async function saveIrodoriSettings(
  endpoint: string,
  settings: IrodoriSettings,
  timeoutMs = DEFAULT_TIMEOUT_MS,
): Promise<IrodoriStatus> {
  return await readStatus(
    await irodoriRequest(endpoint, "/irodori/settings", {
      method: "POST",
      body: settings,
      timeoutMs,
    }),
  );
}

/** モデル／話者フォルダをエクスプローラで開く。 */
export async function openIrodoriFolder(
  endpoint: string,
  folder: "models" | "speakers",
): Promise<void> {
  const response = await irodoriRequest(endpoint, `/irodori/open-${folder}`, {
    method: "POST",
  });
  if (!response.ok) throw new Error("フォルダを開けませんでした");
}

async function readStorage(response: Response): Promise<IrodoriStorageStatus> {
  if (!response.ok) {
    let detail = await response.text();
    try {
      detail = (JSON.parse(detail) as { detail?: string }).detail ?? detail;
    } catch {
      // 本文が JSON でなければそのまま表示する。
    }
    throw new Error(detail);
  }
  return (await response.json()) as IrodoriStorageStatus;
}

/** ダウンロード済みモデルと TensorRT キャッシュの一覧を取る。 */
export async function fetchIrodoriStorage(
  endpoint: string,
): Promise<IrodoriStorageStatus> {
  return await readStorage(
    await irodoriRequest(endpoint, "/irodori/storage", { timeoutMs: 60000 }),
  );
}

/** 一覧の項目を削除する。削除後の一覧と空いた容量を返す。 */
export async function deleteIrodoriStorage(
  endpoint: string,
  ids: string[],
): Promise<IrodoriStorageStatus> {
  return await readStorage(
    await irodoriRequest(endpoint, "/irodori/storage/delete", {
      method: "POST",
      body: { ids },
      timeoutMs: 120000,
    }),
  );
}

/** 話者一覧の再スキャンは話者数が多いと数十秒かかる。 */
const REFRESH_TIMEOUT_MS = 120000;

/** 話者一覧を作り直す。 */
export async function refreshIrodoriSpeakers(
  endpoint: string,
  timeoutMs = REFRESH_TIMEOUT_MS,
): Promise<void> {
  const response = await irodoriRequest(endpoint, "/refresh", { timeoutMs });
  if (!response.ok) throw new Error("話者一覧の更新に失敗しました");
}

/**
 * セリフの文字ごとの発話時刻をエンジンから取る。
 *
 * 再生対象の音声そのものを送信し、別の生成結果との取り違えを防ぐ。
 * 口パクが付かないだけなので、失敗は null で返す。
 */
export async function fetchAsrTimeline(
  endpoint: string,
  text: string,
  audio: Blob,
  timeoutMs = TIMELINE_TIMEOUT_MS,
): Promise<AsrTimelineResponse | null> {
  try {
    const wav = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === "string")
          resolve(reader.result.split(",")[1]);
        else reject(new Error("音声を読み込めませんでした"));
      };
      reader.onerror = () =>
        reject(reader.error ?? new Error("音声を読み込めませんでした"));
      reader.readAsDataURL(audio);
    });
    const response = await irodoriRequest(endpoint, "/irodori/timeline", {
      method: "POST",
      body: { text, wav },
      timeoutMs,
    });
    if (!response.ok) return null;
    const result = (await response.json()) as AsrTimelineResponse;
    if (!result.available || !result.anchors || result.anchors.length === 0)
      return null;
    return result;
  } catch {
    return null;
  }
}

/**
 * 行設定の既定値（ステップ数・MeanFlowか）や、前のセリフから続けて生成するかを、
 * 現在選ばれているモデルに合わせるための状態。取れなければ undefined。
 */
export async function fetchIrodoriStatusQuietly(
  endpoint: string,
): Promise<IrodoriStatus | undefined> {
  try {
    return await fetchIrodoriStatus(endpoint, SESSION_TIMEOUT_MS);
  } catch {
    return undefined;
  }
}

async function readSpeakerTrain<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = await response.text();
    try {
      detail = (JSON.parse(detail) as { detail?: string }).detail ?? detail;
    } catch {
      // JSON でなければ本文のまま
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

/** 話者学習で選べるベースモデルや、設定の既定値・範囲を取る。 */
export async function fetchSpeakerTrainOptions(
  endpoint: string,
): Promise<IrodoriSpeakerTrainOptions> {
  return await readSpeakerTrain<IrodoriSpeakerTrainOptions>(
    await irodoriRequest(endpoint, "/irodori/speaker-train/options", {
      timeoutMs: 60000,
    }),
  );
}

/** 話者学習の進み具合を取る。 */
export async function fetchSpeakerTrainStatus(
  endpoint: string,
): Promise<IrodoriSpeakerTrainStatus> {
  return await readSpeakerTrain<IrodoriSpeakerTrainStatus>(
    await irodoriRequest(endpoint, "/irodori/speaker-train", {
      timeoutMs: 10000,
    }),
  );
}

/** 話者学習を始める（エンジンが子プロセスで動かす。GPU なら合成用のモデルを一度下ろす）。 */
export async function startSpeakerTrain(
  endpoint: string,
  request: IrodoriSpeakerTrainRequest,
): Promise<IrodoriSpeakerTrainStatus> {
  return await readSpeakerTrain<IrodoriSpeakerTrainStatus>(
    await irodoriRequest(endpoint, "/irodori/speaker-train/start", {
      method: "POST",
      body: request,
      timeoutMs: 60000,
    }),
  );
}

/**
 * エンジンを動かしている PC で、フォルダを選ぶ画面（エクスプローラー形式）を開く。
 * 選んだフォルダのパスを返す。やめたときは undefined。選ぶまで待つので時間制限は長め。
 */
export async function pickIrodoriFolder(
  endpoint: string,
  initial = "",
): Promise<string | undefined> {
  const result = await readSpeakerTrain<{ path: string | null }>(
    await irodoriRequest(endpoint, "/irodori/pick-folder", {
      method: "POST",
      body: { initial },
      timeoutMs: 30 * 60 * 1000,
    }),
  );
  return result.path ?? undefined;
}

/** 動いている話者学習をその時点で終え、話者を保存させる（中止と違って結果が残る）。 */
export async function stopSpeakerTrain(
  endpoint: string,
): Promise<IrodoriSpeakerTrainStatus> {
  return await readSpeakerTrain<IrodoriSpeakerTrainStatus>(
    await irodoriRequest(endpoint, "/irodori/speaker-train/stop", {
      method: "POST",
      body: {},
    }),
  );
}

/** 過去の学習の記録（設定・結果・loss の履歴）を取る。 */
export async function fetchSpeakerTrainRecord(
  endpoint: string,
  name: string,
): Promise<IrodoriSpeakerTrainRecord> {
  return await readSpeakerTrain<IrodoriSpeakerTrainRecord>(
    await irodoriRequest(
      endpoint,
      `/irodori/speaker-train/record?name=${encodeURIComponent(name)}`,
      { timeoutMs: 10000 },
    ),
  );
}

/** 動いている話者学習を止める。 */
export async function cancelSpeakerTrain(
  endpoint: string,
): Promise<IrodoriSpeakerTrainStatus> {
  return await readSpeakerTrain<IrodoriSpeakerTrainStatus>(
    await irodoriRequest(endpoint, "/irodori/speaker-train/cancel", {
      method: "POST",
      body: {},
    }),
  );
}

/** 直近の生成速度計測（フェーズ別タイムライン・VRAM）を取る。 */
export async function fetchIrodoriTimings(
  endpoint: string,
): Promise<IrodoriTimingsResponse> {
  const response = await irodoriRequest(endpoint, "/irodori/timings", {
    timeoutMs: 10000,
  });
  if (!response.ok) {
    throw new Error(`計測履歴の取得に失敗しました (${response.status})`);
  }
  return (await response.json()) as IrodoriTimingsResponse;
}

/**
 * CUDA Graph のウォーミングアップの状態。この口が無いエンジン（Rust 版・古い版）は undefined。
 */
export async function fetchIrodoriWarmup(
  endpoint: string,
): Promise<IrodoriWarmupStatus | undefined> {
  const response = await irodoriRequest(endpoint, "/irodori/warmup", {
    timeoutMs: 5000,
  });
  if (!response.ok) return undefined;
  return (await response.json()) as IrodoriWarmupStatus;
}

/** ウォーミングアップを始める（済んでいる段は飛ばす）。auto は放置・読み込み直後に自動で始めるとき。 */
export async function startIrodoriWarmup(
  endpoint: string,
  speakers: number[],
  auto: boolean,
): Promise<IrodoriWarmupStatus> {
  const response = await irodoriRequest(endpoint, "/irodori/warmup", {
    method: "POST",
    body: { speakers, auto },
    timeoutMs: 10000,
  });
  if (!response.ok) {
    throw new Error(
      `ウォーミングアップを始められませんでした (${response.status})`,
    );
  }
  return (await response.json()) as IrodoriWarmupStatus;
}

/** ウォーミングアップを止める（いまの段が終わったところで止まる）。 */
export async function cancelIrodoriWarmup(
  endpoint: string,
): Promise<IrodoriWarmupStatus> {
  const response = await irodoriRequest(endpoint, "/irodori/warmup/cancel", {
    method: "POST",
    body: {},
    timeoutMs: 10000,
  });
  if (!response.ok) {
    throw new Error(
      `ウォーミングアップを止められませんでした (${response.status})`,
    );
  }
  return (await response.json()) as IrodoriWarmupStatus;
}

/** セリフのトークン分割・語彙分割結果を取る。 */
export async function fetchIrodoriTokens(
  endpoint: string,
  request: IrodoriTokenizeRequest,
): Promise<IrodoriTokenizeResponse> {
  const response = await irodoriRequest(endpoint, "/irodori/tokenize", {
    method: "POST",
    body: request,
    timeoutMs: 15000,
  });
  if (!response.ok) {
    let detail = await response.text();
    try {
      detail = (JSON.parse(detail) as { detail?: string }).detail ?? detail;
    } catch {
      /* keep raw text */
    }
    throw new Error(detail || `語彙確認に失敗しました (${response.status})`);
  }
  return (await response.json()) as IrodoriTokenizeResponse;
}
