/**
 * ブラウザ版から、セッションの制御サーバー（tools/session_control.py。open_browser.bat の
 * browser_session.py が 127.0.0.1 だけで待ち受ける）に頼む。エンジン（Python 版 / Rust 版）の切り替え、
 * 部品（PyTorch・TensorRT・Rust 版）の導入と削除は、Electron 版では main プロセスがやることを、ここではこの
 * サーバーがやる。つながらないとき（別の起動のしかた）は ControlUnavailableError を投げる。
 * 守り方はエンジンと同じ：エディタの Origin だけが通り、/session で配るトークンが要る。
 */
const PORT =
  (import.meta.env as Record<string, string | undefined>)
    .VITE_KATARIBE_CONTROL_PORT ?? "50126";
const BASE = `http://127.0.0.1:${PORT}`;

export class ControlUnavailableError extends Error {
  constructor() {
    super(
      "ブラウザ版の制御サーバーに接続できません。open_browser.bat から起動してください。",
    );
  }
}

let tokenPromise: Promise<string> | undefined;

async function fetchToken(): Promise<string> {
  let response: Response;
  try {
    response = await fetch(`${BASE}/session`);
  } catch {
    throw new ControlUnavailableError();
  }
  if (!response.ok) throw new ControlUnavailableError();
  return ((await response.json()) as { token: string }).token;
}

async function token(): Promise<string> {
  tokenPromise ??= fetchToken().catch((e: unknown) => {
    tokenPromise = undefined;
    throw e;
  });
  return await tokenPromise;
}

export async function controlRequest<T>(
  path: string,
  body?: unknown,
): Promise<T> {
  for (let attempt = 0; attempt < 2; attempt++) {
    const headers: Record<string, string> = {
      "X-Control-Session": await token(),
    };
    if (body != undefined) headers["Content-Type"] = "application/json";
    let response: Response;
    try {
      response = await fetch(`${BASE}${path}`, {
        method: body == undefined ? "GET" : "POST",
        headers,
        body: body == undefined ? undefined : JSON.stringify(body),
      });
    } catch {
      tokenPromise = undefined;
      throw new ControlUnavailableError();
    }
    if (response.status === 403 && attempt === 0) {
      tokenPromise = undefined; // セッションが作り直された
      continue;
    }
    if (!response.ok) {
      let detail = response.statusText;
      try {
        detail =
          ((await response.json()) as { detail?: string }).detail ?? detail;
      } catch {
        // 本文が JSON でなければそのまま
      }
      throw new Error(detail);
    }
    return (await response.json()) as T;
  }
  throw new ControlUnavailableError();
}
