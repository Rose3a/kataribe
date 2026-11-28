import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, expect, test } from "vitest";
import { buildComponentsArgs } from "@/backend/electron/components";
import {
  getEngineBackendInfo,
  handleRustEngineFailure,
  needsEngineChoice,
  readEngineBackend,
  writeEngineBackend,
} from "@/backend/electron/engineBackend";

let home: string;
beforeEach(() => {
  home = fs.mkdtempSync(path.join(os.tmpdir(), "kataribe-home-"));
});
afterEach(() => {
  fs.rmSync(home, { recursive: true, force: true });
});

function touch(file: string) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, "x");
}
function installRust() {
  touch(path.join(home, ".local", "rust-engine", "kataribe-rs.exe"));
  fs.mkdirSync(path.join(home, ".local", "rust-engine", "plans"), {
    recursive: true,
  });
}
function installTorch() {
  touch(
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

test("既定は Python で、Rust 版が未導入なら Rust は選べない", () => {
  expect(readEngineBackend(home)).toBe("python");
  expect(getEngineBackendInfo(home).rustAvailable).toBe(false);
  expect(() => writeEngineBackend(home, "rust")).toThrow();
});

test("導入の途中（install.partial）は未導入として扱う", () => {
  installRust();
  touch(path.join(home, ".local", "rust-engine", "install.partial"));
  expect(getEngineBackendInfo(home).rustAvailable).toBe(false);
});

test("Rust 版が落ちたとき、PyTorch があれば Python に戻して知らせを残す", () => {
  installRust();
  installTorch();
  writeEngineBackend(home, "rust");
  expect(handleRustEngineFailure(home, "crashed")).toBe(true);
  const info = getEngineBackendInfo(home);
  expect(info.backend).toBe("python");
  expect(info.fallbackNotice).toMatchObject({
    reason: "crashed",
    switchedToPython: true,
  });
});

test("Rust 版が落ちたとき、PyTorch が無ければ選択はそのまま", () => {
  installRust();
  writeEngineBackend(home, "rust");
  expect(handleRustEngineFailure(home, "crashed")).toBe(false);
  const info = getEngineBackendInfo(home);
  expect(info.backend).toBe("rust");
  expect(info.pytorchPresent).toBe(false);
  expect(info.fallbackNotice?.switchedToPython).toBe(false);
});

test("components.ps1 の引数は許可した値だけ通す", () => {
  expect(
    buildComponentsArgs({
      action: "remove",
      component: "pytorch",
      purgeCache: true,
    }),
  ).toEqual(["-Action", "remove", "-Component", "pytorch", "-PurgeCache"]);
  expect(() =>
    buildComponentsArgs({
      action: "remove",
      component: "rust-plan",
      name: "a b; calc",
    }),
  ).toThrow();
  expect(() =>
    buildComponentsArgs({ action: "remove", component: "x" as never }),
  ).toThrow();
});

test("どちらのエンジンも未導入なら初回の選択が要り、PyTorch か Rust 版があれば要らない", () => {
  expect(needsEngineChoice(home)).toBe(true);
  expect(getEngineBackendInfo(home).needsChoice).toBe(true);
  installTorch();
  expect(needsEngineChoice(home)).toBe(false);
  fs.rmSync(path.join(home, ".local"), { recursive: true, force: true });
  installRust();
  expect(needsEngineChoice(home)).toBe(false);
});

test("TensorRT の使用許諾への同意は引数にだけ渡る", () => {
  expect(
    buildComponentsArgs({
      action: "install",
      component: "rust",
      acceptTrtLicense: true,
    }),
  ).toEqual(["-Action", "install", "-Component", "rust", "-AcceptTrtLicense"]);
  expect(
    buildComponentsArgs({ action: "install", component: "rust" }),
  ).not.toContain("-AcceptTrtLicense");
});
