import { expect, test } from "vitest";
import {
  describeEngineError,
  summarizeEngineError,
} from "@/helpers/irodoriError";

const failure = (detail: unknown) =>
  Object.assign(new Error("Response returned an error code"), {
    response: new Response(JSON.stringify({ detail }), { status: 500 }),
  });

test("GPU のメモリ不足は、次にすることが分かる日本語にする", async () => {
  const message = await describeEngineError(
    failure("CUDA out of memory. Tried to allocate 2.00 GiB."),
  );
  expect(message).toContain("GPU のメモリが足りません");
  expect(message).not.toContain("CUDA");
});

test("エンジンの日本語の理由は、そのまま出す", async () => {
  expect(await describeEngineError(failure("セリフが長すぎます"))).toBe(
    "セリフが長すぎます",
  );
});

test("422 の配列の理由も読める形にする", async () => {
  expect(
    await describeEngineError(
      failure([{ loc: ["query", "speaker"], msg: "必要です" }]),
    ),
  ).toBe("speaker: 必要です");
});

test("つながらなかったときは再起動を案内する", () => {
  expect(summarizeEngineError(new TypeError("Failed to fetch"), "")).toContain(
    "エンジンとつながりませんでした",
  );
});

test("読めない参照音声は、選び直しを案内し、内部の場所を出さない", async () => {
  const message = await describeEngineError(
    failure(
      "Error opening 'C:\\\\Users\\\\someone\\\\wrapper\\\\irodori-vv-1\\\\reference-audio.wav': Format not recognised.",
    ),
  );
  expect(message).toContain("参照音声を読み込めませんでした");
  expect(message).not.toContain("someone");
});

test("知らない失敗でも、フォルダの場所は出さずファイル名だけ残す", () => {
  expect(
    summarizeEngineError(
      undefined,
      "cannot read C:\\Users\\someone\\box\\a.bin and /home/someone/box/b.bin (1/2)",
    ),
  ).toBe("cannot read a.bin and b.bin (1/2)");
});
