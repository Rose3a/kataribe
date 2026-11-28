/**
 * 使うエンジン（Python 版 / Rust 版）の選択。
 *
 * 選択は `<kataribeフォルダ>\.local\engine-backend.json` に保存する。エンジンを起動する
 * irodori-engine.exe（IrodoriEngineBootstrap.cs）が同じファイルを読んで起動を切り替える。
 * Rust 版が置かれていない（exe か plans が無い）ときは選べない。
 */
import fs from "node:fs";
import path from "node:path";

import type { EngineBackend, EngineBackendInfo } from "@/type/preload";

/** kataribe のフォルダ（エディタのフォルダの 1 つ上）。 */
export function kataribeHome(appDirPath: string): string {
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

export function getEngineBackendInfo(home: string): EngineBackendInfo {
  const { exe, plans } = rustEnginePaths(home);
  return {
    backend: readEngineBackend(home),
    rustAvailable: fs.existsSync(exe) && fs.existsSync(plans),
  };
}

export function writeEngineBackend(home: string, backend: EngineBackend) {
  if (backend !== "python" && backend !== "rust")
    throw new Error(`unknown engine backend: ${String(backend)}`);
  if (backend === "rust" && !getEngineBackendInfo(home).rustAvailable)
    throw new Error("Rust 版エンジンが見つかりません");
  const file = selectionFile(home);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify({ backend }), "utf8");
}
