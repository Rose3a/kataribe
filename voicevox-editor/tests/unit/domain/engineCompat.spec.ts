import { expect, test } from "vitest";
import { isEngineOutdated, REQUIRED_ENGINE_COMPAT } from "@/domain/irodori";

test("0.2.0 の要求互換番号は 2 で、0.1.3 の Rust 版（compat: 1）は非互換として扱う", () => {
  expect(REQUIRED_ENGINE_COMPAT).toBe(2);
  expect(isEngineOutdated({ backend: "rust" })).toBe(true);
  expect(isEngineOutdated({ backend: "rust", compat: 1 })).toBe(true);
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
