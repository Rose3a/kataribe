import { expect, test } from "vitest";
import { isEngineOutdated, REQUIRED_ENGINE_COMPAT } from "@/domain/irodori";

test("Rust 版は互換番号が無いか小さければ古いエンジンとして扱う", () => {
  expect(isEngineOutdated({ backend: "rust" })).toBe(true);
  expect(
    isEngineOutdated({ backend: "rust", compat: REQUIRED_ENGINE_COMPAT - 1 }),
  ).toBe(true);
  expect(
    isEngineOutdated({ backend: "rust", compat: REQUIRED_ENGINE_COMPAT }),
  ).toBe(false);
  expect(
    isEngineOutdated({ backend: "rust", compat: REQUIRED_ENGINE_COMPAT + 1 }),
  ).toBe(false);
});

test("Python 版は互換番号が無くても警告しない", () => {
  expect(isEngineOutdated({ backend: "python" })).toBe(false);
  expect(isEngineOutdated({ backend: "python", compat: 0 })).toBe(false);
});
