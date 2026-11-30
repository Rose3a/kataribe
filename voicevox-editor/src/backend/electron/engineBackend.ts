/**
 * 使うエンジン（Python 版 / Rust 版）の選択。
 *
 * 選択は `<kataribeフォルダ>\.local\engine-backend.json` に保存する。エンジンを起動する
 * irodori-engine.exe（IrodoriEngineBootstrap.cs）が同じファイルを読んで起動を切り替える。
 * Rust 版が導入されていない（exe か plans が無い、導入の途中）ときは選べない。
 * 導入・削除は components.ts（tools\components.ps1）が行う。
 */
import fs from "node:fs";
import path from "node:path";

import type {
  EngineBackend,
  EngineBackendInfo,
  EngineFallbackNotice,
} from "@/type/preload";

/**
 * kataribe のフォルダ。配布版はエディタのフォルダ（editor\）の 1 つ上、手元でビルドした版は
 * voicevox-editor\dist_electron\win-unpacked\ の 3 つ上なので、irodori-tts\ と
 * tools\components.ps1 があるところまで上にたどる。見つからなければ 1 つ上。
 */
export function kataribeHome(appDirPath: string): string {
  let dir = path.resolve(appDirPath);
  for (let i = 0; i < 6; i++) {
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
    if (
      fs.existsSync(path.join(dir, "irodori-tts")) &&
      fs.existsSync(path.join(dir, "tools", "components.ps1"))
    )
      return dir;
  }
  return path.resolve(appDirPath, "..");
}

function selectionFile(home: string): string {
  return path.join(home, ".local", "engine-backend.json");
}

/** Rust 版 exe と plans の場所。環境変数 KATARIBE_RS_EXE / KATARIBE_RS_PLANS で上書きできる。 */
export function rustEnginePaths(home: string): { exe: string; plans: string } {
  const dir = path.join(home, ".local", "rust-engine");
  return {
    exe: process.env.KATARIBE_RS_EXE || path.join(dir, "kataribe-rs.exe"),
    plans: process.env.KATARIBE_RS_PLANS || path.join(dir, "plans"),
  };
}

/** engine-backend.json の中身（backend と debugConsole）。壊れていれば空。 */
function readSelectionFile(home: string): {
  backend?: unknown;
  debugConsole?: unknown;
} {
  try {
    return JSON.parse(fs.readFileSync(selectionFile(home), "utf8")) as {
      backend?: unknown;
      debugConsole?: unknown;
    };
  } catch {
    return {};
  }
}

/** 設定の「デバッグコンソールを表示」。ブートストラップがエンジンを起動するときに読む。 */
export function readDebugConsole(home: string): boolean {
  return readSelectionFile(home).debugConsole === true;
}

export function writeDebugConsole(home: string, enabled: boolean) {
  const file = selectionFile(home);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const current = readSelectionFile(home);
  fs.writeFileSync(
    file,
    JSON.stringify({
      backend: current.backend === "rust" ? "rust" : "python",
      debugConsole: enabled,
    }),
    "utf8",
  );
}

export function readEngineBackend(home: string): EngineBackend {
  try {
    const value = JSON.parse(fs.readFileSync(selectionFile(home), "utf8")) as {
      backend?: unknown;
    };
    return value.backend === "rust" ? "rust" : "python";
  } catch {
    return "python";
  }
}

/** PyTorch が入っているか（消してあれば Python 版エンジンは動かない）。 */
export function pytorchPresent(home: string): boolean {
  return fs.existsSync(
    path.join(
      home,
      ".local",
      "venv",
      "Lib",
      "site-packages",
      "torch",
      "__init__.py",
    ),
  );
}

function fallbackFile(home: string): string {
  return path.join(home, ".local", "engine-fallback.json");
}

export function readFallbackNotice(
  home: string,
): EngineFallbackNotice | undefined {
  try {
    const value = JSON.parse(
      fs.readFileSync(fallbackFile(home), "utf8"),
    ) as Partial<EngineFallbackNotice>;
    if (typeof value.reason !== "string") return undefined;
    return {
      reason: value.reason,
      switchedToPython: value.switchedToPython === true,
      at: typeof value.at === "string" ? value.at : "",
    };
  } catch {
    return undefined;
  }
}

export function writeFallbackNotice(
  home: string,
  notice: EngineFallbackNotice,
) {
  const file = fallbackFile(home);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(notice), "utf8");
}

export function clearFallbackNotice(home: string) {
  fs.rmSync(fallbackFile(home), { force: true });
}

/** Rust 版が導入済みか。導入の途中（install.partial がある）は未導入として扱う。 */
export function rustInstalled(home: string): boolean {
  const { exe, plans } = rustEnginePaths(home);
  return (
    fs.existsSync(exe) &&
    fs.existsSync(plans) &&
    !fs.existsSync(path.join(path.dirname(exe), "install.partial"))
  );
}

export function getEngineBackendInfo(home: string): EngineBackendInfo {
  return {
    backend: readEngineBackend(home),
    rustAvailable: rustInstalled(home),
    pytorchPresent: pytorchPresent(home),
    fallbackNotice: readFallbackNotice(home),
    debugConsole: readDebugConsole(home),
  };
}

export function writeEngineBackend(home: string, backend: EngineBackend) {
  if (backend !== "python" && backend !== "rust")
    throw new Error(`unknown engine backend: ${String(backend)}`);
  if (backend === "rust" && !rustInstalled(home))
    throw new Error("Rust 版エンジンがインストールされていません");
  const file = selectionFile(home);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  // debugConsole など、ほかの項目は残す
  const keep = readDebugConsole(home) ? { debugConsole: true } : {};
  fs.writeFileSync(file, JSON.stringify({ backend, ...keep }), "utf8");
}

/**
 * Rust 版エンジンが落ちたときの後始末。PyTorch が残っていれば選択を Python に戻して知らせを残す。
 * 戻したら true（呼び出し側がエンジンを起動し直す）。PyTorch が無ければ選択はそのまま（false）。
 */
export function handleRustEngineFailure(home: string, reason: string): boolean {
  const switchedToPython = pytorchPresent(home);
  if (switchedToPython) writeEngineBackend(home, "python");
  writeFallbackNotice(home, {
    reason,
    switchedToPython,
    at: new Date().toISOString(),
  });
  return switchedToPython;
}
