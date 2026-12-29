/**
 * 部品（PyTorch・Python 用 TensorRT・Rust 版エンジン）の導入と削除。
 *
 * 実際の処理は `<kataribeフォルダ>\tools\components.ps1`。出力は 1 行ずつ
 *   PROGRESS <0-100> <説明> / LOG <文> / DONE <bytes> / ERROR <コード>: <理由>
 * なので、ここでは読んで進み具合として覚えるだけにする（レンダラーは getComponentJob で読む）。
 */
import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

import type {
  ComponentActionRequest,
  ComponentJobResult,
  ComponentJobState,
  ComponentsList,
} from "@/type/preload";
import { createLogger } from "@/helpers/log";

const log = createLogger("components");

function powershellExe(): string {
  const root = process.env.SystemRoot ?? "C:\\Windows";
  return path.join(
    root,
    "System32",
    "WindowsPowerShell",
    "v1.0",
    "powershell.exe",
  );
}

/** components.ps1 に渡す引数に変える。許可した値だけ通す。 */
export function buildComponentsArgs(request: ComponentActionRequest): string[] {
  const components = [
    "pytorch",
    "trt-python",
    "triton-windows",
    "rust",
    "rust-plan",
    "uv-cache",
  ];
  if (request.action === "accept-trt-license")
    return ["-Action", "accept-trt-license"];
  if (request.action !== "install" && request.action !== "remove")
    throw new Error(`unknown action: ${String(request.action)}`);
  if (!components.includes(request.component))
    throw new Error(`unknown component: ${String(request.component)}`);
  const args = ["-Action", request.action, "-Component", request.component];
  if (request.name != undefined) {
    if (!/^[A-Za-z0-9._-]+$/.test(request.name))
      throw new Error(`invalid name: ${request.name}`);
    args.push("-Name", request.name);
  }
  if (request.purgeCache === true) args.push("-PurgeCache");
  if (request.acceptTrtLicense === true) args.push("-AcceptTrtLicense");
  return args;
}

function scriptPath(home: string): string {
  const file = path.join(home, "tools", "components.ps1");
  if (!fs.existsSync(file))
    throw new Error(`tools\\components.ps1 が見つかりません: ${file}`);
  return file;
}

function runScript(
  home: string,
  args: string[],
  onLine: (line: string) => void,
): Promise<{ code: number; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(
      powershellExe(),
      [
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        scriptPath(home),
        ...args,
      ],
      { cwd: home, windowsHide: true },
    );
    let buffer = "";
    let stderr = "";
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => {
      buffer += chunk;
      let index: number;
      while ((index = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, index).replace(/\r$/, "");
        buffer = buffer.slice(index + 1);
        if (line) onLine(line);
      }
    });
    child.stderr.on("data", (chunk: string) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => {
      if (buffer.trim()) onLine(buffer.trim());
      resolve({ code: code ?? 1, stderr });
    });
  });
}

export async function listComponents(home: string): Promise<ComponentsList> {
  let json = "";
  const result = await runScript(home, ["-Action", "list"], (line) => {
    if (line.startsWith("{")) json = line;
  });
  if (!json)
    throw new Error(
      `コンポーネント一覧の取得に失敗しました（終了コード ${result.code}）: ${result.stderr.slice(0, 300)}`,
    );
  return JSON.parse(json) as ComponentsList;
}

/** 部品の導入・削除を 1 つずつ走らせ、進み具合を覚える。 */
export class ComponentJob {
  private state: ComponentJobState = {
    running: false,
    percent: 0,
    text: "",
    log: "",
  };

  get current(): ComponentJobState {
    return { ...this.state };
  }

  async run(
    home: string,
    request: ComponentActionRequest,
  ): Promise<Omit<ComponentJobResult, "engineStopped">> {
    if (this.state.running)
      throw new Error("別のコンポーネント処理が実行中です");
    const args = buildComponentsArgs(request);
    this.state = { running: true, percent: 0, text: "", log: "" };
    let bytes: number | undefined;
    let errorCode: string | undefined;
    let errorMessage: string | undefined;
    try {
      const result = await runScript(home, args, (line) => {
        log.info(`components: ${line}`);
        let m: RegExpExecArray | null;
        if ((m = /^PROGRESS (\d+) (.*)$/.exec(line))) {
          this.state = {
            ...this.state,
            percent: Number(m[1]),
            text: m[2],
          };
        } else if (line.startsWith("LOG ")) {
          this.state = { ...this.state, log: line.slice(4) };
        } else if ((m = /^DONE (\d+)/.exec(line))) {
          bytes = Number(m[1]);
        } else if ((m = /^ERROR ([a-z-]+): (.*)$/.exec(line))) {
          errorCode = m[1];
          errorMessage = m[2];
        } else if (line.startsWith("ERROR ")) {
          errorCode = "install-failed";
          errorMessage = line.slice(6);
        }
      });
      if (errorCode == undefined && result.code !== 0) {
        errorCode = "install-failed";
        errorMessage =
          result.stderr.slice(0, 500) || `終了コード ${result.code}`;
      }
      if (errorCode == undefined && bytes == undefined) {
        errorCode = "install-failed";
        errorMessage = "処理の完了が確認できませんでした";
      }
    } catch (e) {
      errorCode = "install-failed";
      errorMessage = e instanceof Error ? e.message : String(e);
    } finally {
      this.state = { ...this.state, running: false };
    }
    return errorCode == undefined
      ? { ok: true, bytes }
      : { ok: false, errorCode, errorMessage, bytes };
  }
}
