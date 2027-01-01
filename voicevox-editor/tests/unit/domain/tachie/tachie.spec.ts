import { describe, expect, it } from "vitest";
import {
  parsePfv,
  putExpression,
  removeExpression,
  stringifyPfv,
  emptyPfv,
} from "@/domain/tachie/pfv";
import {
  detectEyes,
  detectMouth,
  partCandidates,
  resolveParts,
  shownPart,
  type SizeOf,
} from "@/domain/tachie/parts";
import {
  applyPartialState,
  applyState,
  buildTachieTree,
  followBase,
  initialChecked,
  isShown,
  serializeChecked,
  toggleNode,
  type RawLayer,
  type TachieTree,
} from "@/domain/tachie/tree";
import { ensureNotNullish } from "@/type/utility";

/** 上から順に書いた名前を、PSD と同じ下から上の並びにする。shown に無い名前は隠す。 */
function folder(name: string, children: RawLayer[], hidden = false): RawLayer {
  return { name, hidden, children: [...children].reverse() };
}
const layer = (name: string, hidden = true): RawLayer => ({ name, hidden });
const layers = (names: string[], shown: string[]) =>
  names.map((name) => layer(name, !shown.includes(name)));
const make = (...top: RawLayer[]) => buildTachieTree([...top].reverse());

/** 配布されている立ち絵でよくある構成。 */
const mouthNames = [
  ...[1, 2, 3, 4, 5, 6, 7].map((n) => `*口_開き${n}`),
  "*口閉じ_1",
  "*口閉じ_2",
  ...[1, 2, 3, 4, 5, 6, 7].map((n) => `*口_笑顔_口開き${n}`),
  ...[1, 2, 3].map((n) => `*口_笑顔_口閉じ${n}`),
  "*口_ω_開き",
  "*口_ω_閉じ",
  "*口_歯1",
];
const eyeNames = [
  "*目_通常",
  "*目_半目",
  "*目_細目",
  "*目_通常_ハート",
  "*目_半目_ハート",
  "*目_目閉じ_↑",
  "*目_目閉じ_↓",
  "*はわわ",
  "*＞＜",
];
const typical = (mouth: string, eye: string) =>
  make(
    folder("!表情差分まとめ", [
      folder("!口", layers(mouthNames, [mouth])),
      folder("!目", layers(eyeNames, [eye])),
    ]),
    layer("!体", false),
  );
const last = (path: string | undefined) => path?.split("/").at(-1);
/** 開きの番号が大きいほど小さく描かれている素材。 */
const reversedSizes = (path: string) => 100 - Number(/\d+$/.exec(path)?.[0]);
const sizes = (path: string) =>
  /通常/.test(path) ? 50 : /半目/.test(path) ? 30 : /細目/.test(path) ? 15 : 5;

describe("レイヤーの木", () => {
  it("記号・同じ名前・特殊文字を PSDTool と同じに扱う", () => {
    const tree = buildTachieTree([
      layer("a"),
      layer("a"),
      layer("*b/c"),
      layer("!"),
      layer("!?"),
      layer("*d:flipx"),
    ]);
    expect([...tree.byPath.keys()]).toEqual([
      "a",
      "a\\1",
      "*b%2fc",
      "!",
      "!?",
      "*d:flipx",
    ]);
    expect(tree.roots.map((n) => n.kind)).toEqual([
      "check",
      "check",
      "radio",
      "check",
      "check",
      "radio",
    ]);
    expect(tree.roots[5].isFlipVariant).toBe(true);
  });

  it("1 つだけ選ぶ所は必ず 1 つ、! は必ず表示", () => {
    const tree = make(folder("!服", layers(["*A", "*B"], [])), layer("!体"));
    const checked = initialChecked(tree);
    expect(checked).toEqual(new Set(["!服", "!服/*A", "!体"]));
    expect(toggleNode(tree, checked, "!服/*B")).toEqual(
      new Set(["!服", "!服/*B", "!体"]),
    );
    expect(toggleNode(tree, checked, "!服/*A")).toEqual(checked);
    expect(toggleNode(tree, checked, "!体")).toEqual(checked);
  });

  it("隠れたフォルダの中を選ぶと、フォルダも表示する", () => {
    const tree = make(folder("帽子", layers(["*赤", "*青"], ["*赤"]), true));
    const next = toggleNode(tree, initialChecked(tree), "帽子/*青");
    expect(isShown(ensureNotNullish(tree.byPath.get("帽子/*青")), next)).toBe(
      true,
    );
    expect(next.has("帽子/*赤")).toBe(false);
  });

  it("状態を文字列にして戻せる", () => {
    const tree = typical("*口閉じ_1", "*目_通常");
    const checked = toggleNode(
      tree,
      initialChecked(tree),
      "!表情差分まとめ/!口/*口_笑顔_口閉じ2",
    );
    const state = serializeChecked(tree, checked);
    expect(state).toBe(
      "!表情差分まとめ/!口/*口_笑顔_口閉じ2\n!表情差分まとめ/!目/*目_通常\n!体",
    );
    expect(applyState(tree, initialChecked(tree), state)).toEqual(checked);
  });

  it("普段の服を替えると、同じ服だった表情も替わる", () => {
    const tree = make(
      folder("!服", layers(["*制服", "*私服", "*水着"], ["*制服"])),
      folder("!目", layers(["*開き", "*笑い"], ["*開き"])),
      layer("帽子"),
    );
    const before = initialChecked(tree);
    const smile = toggleNode(tree, before, "!目/*笑い");
    const swim = toggleNode(tree, before, "!服/*水着");
    const after = toggleNode(
      tree,
      toggleNode(tree, before, "!服/*私服"),
      "帽子",
    );
    expect(serializeChecked(tree, followBase(tree, before, after, smile))).toBe(
      "!服/*私服\n!目/*笑い\n帽子",
    );
    expect(serializeChecked(tree, followBase(tree, before, after, swim))).toBe(
      "!服/*水着\n!目/*開き\n帽子",
    );
  });

  it("範囲の決まった表情は、範囲の外を変えない", () => {
    const tree = typical("*口閉じ_1", "*目_通常");
    const next = applyPartialState(
      tree,
      initialChecked(tree),
      "!表情差分まとめ/!口/*口_歯1\n!表情差分まとめ/!目/*はわわ",
      ["!表情差分まとめ/!目/*はわわ\n!表情差分まとめ/!目/*目_通常"],
    );
    expect(serializeChecked(tree, next)).toBe(
      "!表情差分まとめ/!口/*口閉じ_1\n!表情差分まとめ/!目/*はわわ\n!体",
    );
  });
});

describe("表情ファイル", () => {
  const text = `[PSDToolFavorites-v1]
root-name/絵.psd
faview-mode/2

//顔~folder

//顔/目だけ~filter
!表情差分まとめ/!目/*はわわ

//顔/目だけ/はわわ
!表情差分まとめ/!目/*はわわ

//%2f笑顔
!体
!表情差分まとめ/!口/*口_歯1
`;
  it("読んで同じ内容に書き戻せる", () => {
    const pfv = parsePfv(text.replaceAll("\n", "\r\n"));
    expect(pfv.expressions).toEqual([
      {
        name: "顔/目だけ/はわわ",
        state: "!表情差分まとめ/!目/*はわわ",
        filters: ["!表情差分まとめ/!目/*はわわ"],
      },
      { name: "/笑顔", state: "!体\n!表情差分まとめ/!口/*口_歯1", filters: [] },
    ]);
    expect(stringifyPfv(pfv)).toBe(text);
  });

  it("足す・置き換える・消す", () => {
    let pfv = putExpression(emptyPfv(), "怒り~強", "a");
    pfv = putExpression(pfv, "怒り~強", "b");
    pfv = putExpression(pfv, "笑い", "c");
    pfv = parsePfv(stringifyPfv(pfv));
    expect(pfv.expressions.map((e) => [e.name, e.state])).toEqual([
      ["怒り~強", "b"],
      ["笑い", "c"],
    ]);
    expect(removeExpression(pfv, "怒り~強").expressions).toHaveLength(1);
  });

  it("違う形式は受け付けない", () => {
    expect(() => parsePfv("hello")).toThrow();
  });
});

describe("口と目の割り当て", () => {
  const mouthOf = (tree: TachieTree, sizeOf?: SizeOf) =>
    detectMouth(tree, initialChecked(tree), sizeOf);
  const foundMouth = (...args: Parameters<typeof mouthOf>) =>
    ensureNotNullish(mouthOf(...args));
  const eyesOf = (tree: TachieTree) =>
    detectEyes(tree, initialChecked(tree), sizes);
  const foundEyes = (tree: TachieTree) => ensureNotNullish(eyesOf(tree));

  it("今の口と同じ種類の段階を使い、入れ替えの相手に全部の口を入れる", () => {
    const normal = foundMouth(typical("*口閉じ_2", "*目_通常"));
    expect(last(normal.closed)).toBe("*口閉じ_2");
    expect(normal.opens.map(last)).toEqual(
      [1, 2, 3, 4, 5, 6, 7].map((n) => `*口_開き${n}`),
    );
    expect(normal.group).toHaveLength(mouthNames.length);
    const smile = foundMouth(typical("*口_笑顔_口閉じ3", "*目_通常"));
    expect(last(smile.closed)).toBe("*口_笑顔_口閉じ3");
    expect(last(smile.opens[0])).toBe("*口_笑顔_口開き1");
  });

  it("開いた口を選んでいたら、話す間の閉じ口は同じ種類の閉じ口", () => {
    const mouth = foundMouth(typical("*口_笑顔_口開き4", "*目_通常"));
    expect(last(mouth.closed)).toBe("*口_笑顔_口閉じ1");
    expect(mouth.opens).toHaveLength(7);
  });

  it("開きの順番は番号でなく絵の大きさで決める", () => {
    const mouth = foundMouth(typical("*口閉じ_1", "*目_通常"), reversedSizes);
    expect(last(mouth.opens[0])).toBe("*口_開き7");
  });

  it("すぼめた小さな口は、横に細く開いた口と大きい口の間に入れない", () => {
    // 配布されている立ち絵で測った面積。高さで並べると 3・4・1・2・5・7・6 になる
    const areas = [131, 123, 95, 326, 645, 1327, 1360];
    const mouth = foundMouth(typical("*口閉じ_1", "*目_通常"), (path) =>
      areas.at(Number(/\d+$/.exec(path)?.[0]) - 1),
    );
    expect(mouth.opens.map((path) => path.slice(-1)).join("")).toBe("3214567");
  });

  it("あいうえおの口", () => {
    const tree = make(
      folder("口", layers(["あ", "い", "う", "え", "お", "ん"], ["ん"])),
    );
    const mouth = foundMouth(tree);
    expect(mouth.closed).toBe("口/ん");
    expect(mouth.vowels).toEqual({
      a: "口/あ",
      i: "口/い",
      u: "口/う",
      e: "口/え",
      o: "口/お",
    });
    expect([...mouth.opens].sort()).toEqual(["口/あ", "口/え", "口/お"].sort());
  });

  it("口が無い・動かせない素材では何もしない", () => {
    expect(mouthOf(make(layer("体", false)))).toBeUndefined();
    expect(
      mouthOf(
        make(folder("口", layers(["*にっこり", "*への字"], ["*にっこり"]))),
      ),
    ).toBeUndefined();
  });

  it("瞬きは今の目の途中の絵を通り、笑った閉じ目は避ける", () => {
    const eyes = foundEyes(typical("*口閉じ_1", "*目_通常"));
    expect(last(eyes.open)).toBe("*目_通常");
    expect(eyes.mids.map(last)).toEqual(["*目_半目", "*目_細目"]);
    expect(last(eyes.closed)).toBe("*目_目閉じ_↓");
    const heart = foundEyes(typical("*口閉じ_1", "*目_通常_ハート"));
    expect(heart.mids.map(last)).toEqual(["*目_半目_ハート"]);
  });

  it("目と口が同じフォルダに並んでいても混ざらない", () => {
    const tree = make(
      folder(
        "目と口",
        layers(
          ["*目_開き", "*目_閉じ", "口_開き", "口_閉じ"],
          ["*目_開き", "口_閉じ"],
        ),
      ),
    );
    expect(foundMouth(tree).group).toEqual([
      "目と口/口_閉じ",
      "目と口/口_開き",
    ]);
    expect(foundEyes(tree).group).toEqual([
      "目と口/*目_閉じ",
      "目と口/*目_開き",
    ]);
  });

  it("「喜1・喜閉」のように閉じた口だけに印がある", () => {
    const tree = make(
      folder("口", layers(["*喜1", "*喜2", "*喜閉", "*哀", "*哀閉"], ["*喜2"])),
    );
    const mouth = foundMouth(tree, (path) => Number(path.slice(-1)) || 0);
    expect(mouth.closed).toBe("口/*喜閉");
    expect(mouth.opens).toEqual(["口/*喜1", "口/*喜2"]);
  });

  it("「わあー・いー・んー」のような声の形の名前", () => {
    const names = ["*わあー", "*ほほえみ", "*お", "*いー", "*うえー", "*んー"];
    const mouth = foundMouth(make(folder("!口", layers(names, ["*わあー"]))));
    expect(mouth.closed).toBe("!口/*んー");
    expect(mouth.vowels).toEqual({
      a: "!口/*わあー",
      i: "!口/*いー",
      o: "!口/*お",
    });
    expect([...mouth.opens].sort()).toEqual(["!口/*わあー", "!口/*お"].sort());
  });

  it("今の口に合う種類が無ければ、つらい表情の口は後回しにする", () => {
    const names = ["ちょぼ口", "への字_困", "開き楽1", "開き楽2"].concat(
      [1, 2, 3, 4].map((n) => `開き哀${n}`),
    );
    const openLabels = (shown: string) =>
      foundMouth(make(folder("口", layers(names, [shown])))).opens.map((path) =>
        last(path)?.slice(0, 3),
      );
    expect(new Set(openLabels("ちょぼ口"))).toEqual(new Set(["開き楽"]));
    expect(new Set(openLabels("への字_困"))).toEqual(new Set(["開き哀"]));
  });

  it("半目と組になっている目は、ふつうの目とみなす", () => {
    const names = ["*こっそり", "*こっそり半", "*星", "*閉じ"];
    const tree = make(folder("目", layers(names, ["*こっそり"])));
    const eyes = ensureNotNullish(
      detectEyes(tree, initialChecked(tree), (path) =>
        path.endsWith("半") ? 20 : 40,
      ),
    );
    expect(eyes.mids).toEqual(["目/*こっそり半"]);
    expect(eyes.closed).toBe("目/*閉じ");
    expect(eyesOf(make(folder("目", layers(names, ["*星"]))))).toBeUndefined();
  });

  const eyeSet = (shown: string, white = "*普通白目") =>
    make(
      folder("!目", [
        folder("*目セット", [
          folder("!黒目", layers(["*カメラ目線", "*ハート"], [shown])),
          ...layers(["*普通白目", "*白丸"], [white]),
        ]),
        ...layers(["*目閉じ", "*><"], []),
      ]),
    );
  it("黒目と白目を別々に選ぶ目は、フォルダごと閉じた目と入れ替える", () => {
    const eyes = foundEyes(eyeSet("*カメラ目線"));
    expect(eyes.open).toBe("!目/*目セット");
    expect(eyes.closed).toBe("!目/*目閉じ");
    expect(eyes.group).toContain("!目/*目セット");
    expect(eyesOf(eyeSet("*ハート", "*白丸"))).toBeUndefined();
  });

  it("手で選ぶ候補は、同じ「口」「目」フォルダの中身", () => {
    const pathsOf = (tree: TachieTree, kind: "mouth" | "eyes") =>
      partCandidates(tree, initialChecked(tree), kind).map(({ path }) => path);
    const numbered = make(
      folder("口", layers(["*01", "*02"], ["*02"])),
      folder("目", layers(["*01", "*02"], ["*01"])),
    );
    expect(pathsOf(numbered, "mouth")).toEqual(["口/*02", "口/*01"]);
    expect(shownPart(numbered, initialChecked(numbered), "mouth")).toBe(
      "口/*02",
    );
    expect(mouthOf(numbered)).toBeUndefined();
    // 「開き口」「閉じ口」に分けてあるものは両方の中身、黒目と白目の組は 1 つ
    const split = make(
      folder("!くち", [
        folder("*開き口", layers(["*1", "*2"], ["*1"])),
        folder("*閉じ口", layers(["*1", "*2"], ["*1"]), true),
      ]),
    );
    expect(pathsOf(split, "mouth")).toHaveLength(4);
    expect(pathsOf(eyeSet("*カメラ目線"), "eyes")).toEqual([
      "!目/*><",
      "!目/*目閉じ",
      "!目/*目セット",
    ]);
    expect(pathsOf(make(layer("体", false)), "mouth")).toEqual([]);
  });

  it("記号の目と閉じた目は瞬きしない", () => {
    expect(eyesOf(typical("*口閉じ_1", "*はわわ"))).toBeUndefined();
    expect(eyesOf(typical("*口閉じ_1", "*目_目閉じ_↑"))).toBeUndefined();
  });

  it("手で選んだ割り当てが優先、none は動かさない", () => {
    const tree = typical("*口閉じ_1", "*はわわ");
    const p = (name: string) =>
      ensureNotNullish(
        [...tree.byPath.keys()].find((path) => last(path) === name),
      );
    const parts = resolveParts(tree, initialChecked(tree), () => undefined, {
      mouth: "none",
      eyes: { closed: p("*＞＜"), mids: ["消えたレイヤー"] },
    });
    expect(parts.mouth).toBeUndefined();
    expect(last(parts.eyes?.open)).toBe("*はわわ");
    expect(parts.eyes?.mids).toEqual([]);
  });

  it("手で選んだ母音（あいうえお）を保持し、group にも含める", () => {
    const tree = make(
      folder(
        "口",
        layers(
          ["閉じ", "開き小", "開き大", "母音あ", "母音い", "母音う"],
          ["閉じ"],
        ),
      ),
    );
    const parts = resolveParts(tree, initialChecked(tree), () => undefined, {
      mouth: {
        closed: "口/閉じ",
        opens: ["口/開き小", "口/開き大"],
        vowels: { a: "口/母音あ", i: "口/母音い", u: "口/母音う" },
      },
    });
    expect(parts.mouth?.closed).toBe("口/閉じ");
    expect(parts.mouth?.opens).toEqual(["口/開き小", "口/開き大"]);
    expect(parts.mouth?.vowels).toEqual({
      a: "口/母音あ",
      i: "口/母音い",
      u: "口/母音う",
    });
    expect(parts.mouth?.group).toEqual(
      expect.arrayContaining([
        "口/閉じ",
        "口/母音あ",
        "口/母音い",
        "口/母音う",
      ]),
    );
  });

  it("手動の開きが無くても母音だけで補完し、い・うは開閉フォールバックから外す", () => {
    const tree = make(
      folder("口", layers(["閉じ", "あ", "い", "う", "え", "お"], ["閉じ"])),
    );
    const size = (path: string) =>
      (
        ({ "口/あ": 300, "口/お": 200, "口/え": 100 }) as Record<string, number>
      )[path];
    const parts = resolveParts(tree, initialChecked(tree), size, {
      mouth: {
        closed: "口/閉じ",
        opens: [],
        vowels: {
          a: "口/あ",
          i: "口/い",
          u: "口/う",
          e: "口/え",
          o: "口/お",
        },
      },
    });
    expect(parts.mouth?.opens).toEqual(["口/え", "口/お", "口/あ"]);
    expect(parts.mouth?.vowels).toEqual({
      a: "口/あ",
      i: "口/い",
      u: "口/う",
      e: "口/え",
      o: "口/お",
    });
  });
});
