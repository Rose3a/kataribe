/**
 * 生成に失敗した理由を、利用者が次に何をすればよいか分かる日本語にする。
 * 右パネル・Ctrl+Enter・連続再生のどこで失敗しても同じ言葉を出すため、ここにまとめる。
 */

const KNOWN_ERRORS: [RegExp, string][] = [
  [
    /Format not recognised|Error opening .*(audio|\.(wav|mp3|flac|ogg|m4a|aac|opus))/i,
    "参照音声を読み込めませんでした。壊れているか、対応していない形式です。WAV・MP3・FLAC などの別のファイルを選び直してください",
  ],
  [
    /out of memory|OutOfMemory|CUDA_ERROR_OUT_OF_MEMORY/i,
    "GPU のメモリが足りません。ゲームなどほかのアプリを閉じるか、「設定 → オプション」で「省VRAM」をオンにしてください",
  ],
  [
    /worker|NoneType|stdin|UnicodeDecodeError|pipe/i,
    "エンジンの生成ワーカーが停止しました。セリフを短く分けて試すか、エンジンを再起動してください",
  ],
  [
    /deserializing header|safetensor/i,
    "モデルか話者のファイルが壊れています。「設定 → オプション」で別のモデルを選ぶか、ダウンロードし直してください",
  ],
  [
    /synthesis queue is full/i,
    "生成の順番待ちがいっぱいです。少し待ってからもう一度お試しください",
  ],
];

/** パソコンの中の場所（ユーザー名を含む）は出さず、ファイル名だけ残す。 */
function hideFolders(text: string): string {
  return text
    .replace(/\b[A-Za-z]:\\+(?:[^\\/'":*?<>|\n]+\\+)*/g, "")
    .replace(
      /(?:\b[A-Za-z]:|(?<![\w/]))\/(?:home|Users|tmp|var|root|mnt)\/(?:[^\\/'":*?<>|\s]+\/)*/g,
      "",
    );
}

/** エンジンが返した detail（なければ通信のエラー）を、画面に出す文にする。 */
export function summarizeEngineError(cause: unknown, detail: string): string {
  const known = KNOWN_ERRORS.find(([pattern]) => pattern.test(detail));
  if (known) return known[1];
  const head =
    detail
      .split("\n")
      .map((line) => line.trim())
      .find((line) => line !== "" && !/^Traceback/.test(line)) ?? "";
  if (head) return hideFolders(head);
  const message = cause instanceof Error ? cause.message : "";
  if (/failed to fetch|NetworkError|request failed/i.test(message)) {
    return "エンジンとつながりませんでした。エンジンを再起動してください";
  }
  return message || "生成に失敗しました。エンジンの再起動をお試しください。";
}

/**
 * 失敗時にエンジンが返したJSONの detail を取り出す。
 * 422 は VOICEVOX と同じく [{ loc, msg }] の配列で返る。
 */
async function engineErrorDetail(cause: unknown): Promise<string> {
  const response = (cause as { response?: Response } | undefined)?.response;
  if (response == undefined || typeof response.clone !== "function") return "";
  try {
    const body = await response.clone().text();
    const detail = (JSON.parse(body) as { detail?: unknown }).detail;
    if (Array.isArray(detail)) {
      return detail
        .map((item: { loc?: (string | number)[]; msg?: string }) =>
          `${item.loc?.at(-1) ?? ""}: ${item.msg ?? ""}`.trim(),
        )
        .join(" / ");
    }
    return typeof detail === "string" ? detail : "";
  } catch {
    return "";
  }
}

export async function describeEngineError(cause: unknown): Promise<string> {
  return summarizeEngineError(cause, await engineErrorDetail(cause));
}
