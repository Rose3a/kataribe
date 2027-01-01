import { describe, expect, it } from "vitest";
import { tachieFileProblem } from "@/helpers/tachie/library";

describe("大きすぎるファイル", () => {
  const MB = 1024 * 1024;
  it("送る前に、上限と次にすることを伝える", () => {
    expect(
      tachieFileProblem({ name: "a.psd", size: 512 * MB }),
    ).toBeUndefined();
    const zip = tachieFileProblem({ name: "a.ZIP", size: 750 * MB });
    expect(zip).toContain("750MB");
    expect(zip).toContain("512MB まで");
    expect(zip).toContain("中の PSD");
    expect(tachieFileProblem({ name: "a.psd", size: 513 * MB })).toContain(
      "小さくした PSD",
    );
  });
});
