/**
 * 口パクと瞬きに使うレイヤーを、名前から見つける。
 *
 * 名前の付け方は作者ごとに違うので、よくある書き方（開き・閉じ・番号・あいうえお・半目など）だけを読む。
 * 分からなければ動かさず（undefined）、画面で選んでもらう。
 */
import type { Checked, TachieNode, TachieTree } from "./tree";
import { isShown } from "./tree";

export type Vowel = "a" | "i" | "u" | "e" | "o";

export type MouthParts = {
  /** 口パクの間だけ入れ替える、同じ場所のレイヤー（今出ている口も含む）。 */
  group: string[];
  closed: string;
  /** 小さく開いた口から大きく開いた口へ。 */
  opens: string[];
  vowels?: Partial<Record<Vowel, string>>;
};

export type EyeParts = {
  group: string[];
  open: string;
  /** 半目など、閉じる途中の絵。開いている方から順に。 */
  mids: string[];
  closed: string;
};

/** 画面で直した割り当て。無ければ自動、"none" は動かさない。 */
export type PartsOverride = {
  mouth?:
    | (Pick<MouthParts, "closed" | "opens"> & {
        vowels?: Partial<Record<Vowel, string>>;
      })
    | "none";
  eyes?: Pick<EyeParts, "closed" | "mids"> | "none";
};

/**
 * レイヤーの絵の面積（分かるときだけ）。口や目の開き具合の順番を決めるのに使う。
 * 高さだけでは、すぼめた小さな口が、横に開いた口より大きいことになる。
 */
export type SizeOf = (path: string) => number | undefined;

const MOUTH_WORD = /口|くち|クチ|mouth/i;
const NOT_MOUTH = /口紅|口元|出口|入口/;
const EYE_WORD = /目|眼|瞳|^め|おめめ|eye/i;
const NOT_EYE =
  /目元|目線|目隠|眼鏡|眼帯|め(?:がね|ガネ)|まつ|睫|eyebrow|eyelash/i;

const isMouth = (label: string) =>
  MOUTH_WORD.test(label) && !NOT_MOUTH.test(label);
const isEye = (label: string) => EYE_WORD.test(label) && !NOT_EYE.test(label);

const CLOSED_WORD = /閉|とじ|つぶ|つむ|瞑|close|shut/i;
const OPEN_WORD = /開|ひらき|あけ|open/i;
const HALF_WORD = /半目|半開|細目|薄目|half/i;
/** 瞬きしてよい、ふつうに開いた目。＞＜ や はわわ のような記号の目は瞬かせない。 */
const NORMAL_EYE =
  /通常|普通|ふつう|基本|標準|デフォ|normal|default|ジト|じと|三白|半目|細目|開/i;
/** 閉じた目でも、瞬きには向かない笑った目など。 */
const SMILING_EYE = /笑|にこ|ニコ|\^|∩|↑|smile/i;
const VOWELS: Record<string, Vowel> = {
  // prettier-ignore
  あ: "a",
  ア: "a",
  a: "a",
  い: "i",
  イ: "i",
  i: "i",
  う: "u",
  ウ: "u",
  u: "u",
  え: "e",
  エ: "e",
  e: "e",
  お: "o",
  オ: "o",
  o: "o",
};

const SEPARATOR = /[\s_\-・.,:()（）【】[\]「」]+/;

type Kind = "open" | "closed" | "vowel" | "half" | "other";
type ParsedName = {
  kind: Kind;
  vowel?: Vowel;
  number: number;
  /** 「笑顔」「ハート」のような、種類を表す残りの言葉。 */
  variant: string;
};

function numberIn(text: string): number {
  const found = /\d+/.exec(text);
  return found == undefined ? 0 : Number(found[0]);
}

export function parseMouthName(label: string): ParsedName {
  const tokens = label
    .normalize("NFKC")
    .split(SEPARATOR)
    .map((token) => token.replace(/口|くち|クチ|mouth/gi, ""))
    .filter((token) => token !== "");
  let kind: Kind = "other";
  let vowel: Vowel | undefined;
  const rest: string[] = [];
  let number = 0;
  for (const token of tokens) {
    if (kind === "other" && token.toLowerCase() in VOWELS) {
      kind = "vowel";
      vowel = VOWELS[token.toLowerCase()];
      continue;
    }
    if (kind === "other" && (token === "ん" || token === "ン")) {
      kind = "closed";
      continue;
    }
    number = Math.max(number, numberIn(token));
    if (CLOSED_WORD.test(token)) kind = "closed";
    else if (OPEN_WORD.test(token)) kind = "open";
    const left = token
      .replace(/閉じ?る?|とじる?|つぶり?る?|つむり?る?|close[d]?|shut/gi, "")
      .replace(/開[けきく]?|ひらき|あけ|open/gi, "")
      .replace(/\d+/g, "");
    if (left !== "") rest.push(left);
  }
  return { kind, vowel, number, variant: rest.join("_") };
}

export function parseEyeName(label: string): ParsedName {
  const text = label.normalize("NFKC");
  const kind: Kind = CLOSED_WORD.test(text)
    ? "closed"
    : HALF_WORD.test(text)
      ? "half"
      : NORMAL_EYE.test(text)
        ? "open"
        : "other";
  const variant = text
    .replace(
      /半目|半開き?|細目|薄目|ジト目?|じと目?|三白眼?|通常|普通|ふつう|基本|標準|デフォ(?:ルト)?|開[きけ]?|目|眼|normal|default|half|open|eyes?/gi,
      "",
    )
    .replace(/\d+/g, "")
    .split(SEPARATOR)
    .filter((token) => token !== "")
    .join("_");
  return { kind, number: numberIn(text), variant };
}

/** 言葉に当てはまるレイヤーを、同じ階層ごとにまとめる。フォルダ名だけが当てはまるときは、その中身。 */
function findGroups(
  tree: TachieTree,
  isPart: (label: string) => boolean,
  isOtherPart: (label: string) => boolean,
): TachieNode[][] {
  /** 名前が当てはまるか。名前から分からなければ、いちばん近い、分かるフォルダで決める。 */
  const belongs = (node: TachieNode | undefined): boolean => {
    for (let p = node; p != undefined; p = p.parent) {
      if (isPart(p.label)) return true;
      if (isOtherPart(p.label)) return false;
    }
    return false;
  };
  const groups: TachieNode[][] = [];
  const visit = (siblings: readonly TachieNode[]) => {
    const group = siblings.filter(
      (node) =>
        !node.isFlipVariant &&
        node.kind !== "force" &&
        belongs(node) &&
        // 「口」フォルダの中に「笑顔」「怒り」のフォルダが並ぶ形では、いちばん内側を使う
        !node.children.some((child) => child.isFolder || isPart(child.label)) &&
        !(isPart(node.label) && node.children.length > 1),
    );
    if (group.length > 1) groups.push(group);
    for (const node of siblings) visit(node.children);
  };
  visit(tree.roots);
  return groups;
}

/** 今表示されているものを含むまとまりを先に見る。 */
function byShownFirst(
  groups: TachieNode[][],
  checked: Checked,
): TachieNode[][] {
  const shown = (group: TachieNode[]) =>
    group.some((node) => isShown(node, checked)) ? 1 : 0;
  return [...groups].sort((a, b) => shown(b) - shown(a) || b.length - a.length);
}

function sortByOpening(
  nodes: { node: TachieNode; number: number }[],
  sizeOf: SizeOf,
): string[] {
  const size = new Map(nodes.map(({ node }) => [node.path, sizeOf(node.path)]));
  // 番号は大きい順にも小さい順にも付けられるので、絵の大きさで決める。同じ大きさなら番号
  return [...nodes]
    .sort(
      (a, b) =>
        (size.get(a.node.path) ?? 0) - (size.get(b.node.path) ?? 0) ||
        a.number - b.number,
    )
    .map(({ node }) => node.path);
}

export function detectMouth(
  tree: TachieTree,
  checked: Checked,
  sizeOf: SizeOf = () => undefined,
): MouthParts | undefined {
  for (const group of byShownFirst(findGroups(tree, isMouth, isEye), checked)) {
    const items = group.map((node) => ({
      node,
      ...parseMouthName(node.label),
    }));
    const current = items.find(({ node }) => isShown(node, checked));
    const variants = [...new Set(items.map((item) => item.variant))].map(
      (variant) => {
        const own = items.filter((item) => item.variant === variant);
        const vowels: Partial<Record<Vowel, string>> = {};
        for (const item of own)
          if (item.vowel != undefined) vowels[item.vowel] ??= item.node.path;
        return {
          variant,
          closed: own
            .filter((item) => item.kind === "closed")
            .sort((a, b) => a.number - b.number)[0]?.node.path,
          opens: own.filter((item) => item.kind === "open"),
          vowels: Object.keys(vowels).length >= 3 ? vowels : undefined,
        };
      },
    );
    const usable = variants.filter(
      ({ opens, vowels, closed }) =>
        (opens.length > 0 || vowels != undefined) &&
        (closed != undefined ||
          (current != undefined &&
            current.kind !== "open" &&
            current.kind !== "vowel")),
    );
    // 今の口と同じ種類（笑顔など）を使う。無ければ飾りの付かない基本の口、それも無ければ段階の多いもの
    const chosen =
      usable.find(({ variant }) => variant === current?.variant) ??
      usable.find(({ variant }) => variant === "") ??
      [...usable].sort((a, b) => b.opens.length - a.opens.length)[0];
    if (chosen == undefined) continue;
    const sameVariant = current?.variant === chosen.variant;
    const closed =
      current != undefined &&
      current.kind !== "open" &&
      current.kind !== "vowel" &&
      (sameVariant || chosen.closed == undefined)
        ? current.node.path
        : chosen.closed;
    if (closed == undefined) continue;
    const vowelOpens = Object.entries(chosen.vowels ?? {})
      // 開き具合だけで動かすときは、横に広い「い」や、すぼめた「う」を途中に挟まない
      .filter(([vowel]) => vowel === "a" || vowel === "e" || vowel === "o")
      .map(([, path]) => tree.byPath.get(path))
      .filter((node) => node != undefined)
      .map((node) => ({ node, number: 0 }));
    return {
      group: group.map((node) => node.path),
      closed,
      opens: sortByOpening(
        chosen.opens.length > 0 ? chosen.opens : vowelOpens,
        sizeOf,
      ),
      vowels: chosen.vowels,
    };
  }
  return undefined;
}

export function detectEyes(
  tree: TachieTree,
  checked: Checked,
  sizeOf: SizeOf = () => undefined,
): EyeParts | undefined {
  for (const group of byShownFirst(findGroups(tree, isEye, isMouth), checked)) {
    const items = group.map((node) => ({ node, ...parseEyeName(node.label) }));
    const current = items.find(({ node }) => isShown(node, checked));
    if (current == undefined) continue;
    const closed = items
      .filter((item) => item.kind === "closed")
      .sort(
        (a, b) =>
          Number(SMILING_EYE.test(a.node.label)) -
            Number(SMILING_EYE.test(b.node.label)) || a.number - b.number,
      )[0];
    if (closed == undefined) continue;
    if (current.kind !== "open" && current.kind !== "half") return undefined;
    const openSize = sizeOf(current.node.path) ?? Infinity;
    const mids = items
      .filter(
        (item) =>
          item.kind === "half" &&
          item.node !== current.node &&
          item.variant === current.variant &&
          (sizeOf(item.node.path) ?? 0) < openSize,
      )
      .sort(
        (a, b) =>
          (sizeOf(b.node.path) ?? 0) - (sizeOf(a.node.path) ?? 0) ||
          a.number - b.number,
      )
      .map(({ node }) => node.path);
    return {
      group: group.map((node) => node.path),
      open: current.node.path,
      mids: mids.slice(0, 2),
      closed: closed.node.path,
    };
  }
  return undefined;
}

/** path と同じ階層で、いま表示されているもの。手で選んだ割り当てで、入れ替える相手を決めるのに使う。 */
function siblingPaths(tree: TachieTree, paths: readonly string[]): string[] {
  const first = tree.byPath.get(paths[0]);
  if (first == undefined) return [];
  // 1 つだけ選ぶ形なら全部、そうでなければ選んだものだけを入れ替える
  const siblings = first.parent?.children ?? tree.roots;
  const radios = siblings
    .filter((node) => node.kind === "radio" && !node.isFlipVariant)
    .map((node) => node.path);
  return [...new Set([...(first.kind === "radio" ? radios : []), ...paths])];
}

export function resolveParts(
  tree: TachieTree,
  checked: Checked,
  sizeOf: SizeOf,
  override: PartsOverride = {},
): { mouth: MouthParts | undefined; eyes: EyeParts | undefined } {
  const exists = (path: string) => tree.byPath.has(path);
  let mouth: MouthParts | undefined;
  if (override.mouth == undefined) {
    mouth = detectMouth(tree, checked, sizeOf);
  } else if (override.mouth !== "none" && exists(override.mouth.closed)) {
    const vowels: Partial<Record<Vowel, string>> = {};
    for (const [key, path] of Object.entries(override.mouth.vowels ?? {})) {
      if (typeof path === "string" && path !== "" && exists(path)) {
        vowels[key as Vowel] = path;
      }
    }
    const vowelEntries = Object.entries(vowels);
    let opens = override.mouth.opens.filter(exists);
    if (opens.length === 0 && vowelEntries.length > 0) {
      const preferred = vowelEntries.filter(
        ([vowel]) => vowel === "a" || vowel === "e" || vowel === "o",
      );
      const fallback = (preferred.length > 0 ? preferred : vowelEntries)
        .map(([, path]) => tree.byPath.get(path))
        .filter((node) => node != undefined)
        .map((node) => ({ node, number: 0 }));
      opens = sortByOpening(fallback, sizeOf);
    }
    if (opens.length > 0) {
      const vowelPaths = Object.values(vowels);
      mouth = {
        closed: override.mouth.closed,
        opens,
        group: siblingPaths(tree, [
          override.mouth.closed,
          ...opens,
          ...vowelPaths,
        ]),
        vowels: vowelEntries.length > 0 ? vowels : undefined,
      };
    }
  }
  let eyes: EyeParts | undefined;
  if (override.eyes == undefined) {
    eyes = detectEyes(tree, checked, sizeOf);
  } else if (override.eyes !== "none" && exists(override.eyes.closed)) {
    const mids = override.eyes.mids.filter(exists);
    const group = siblingPaths(tree, [override.eyes.closed, ...mids]);
    const open = group.find((path) => {
      const node = tree.byPath.get(path);
      return node != undefined && isShown(node, checked);
    });
    if (open != undefined && open !== override.eyes.closed)
      eyes = { group, open, closed: override.eyes.closed, mids };
  }
  return { mouth, eyes };
}
