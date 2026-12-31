/**
 * PSD の立ち絵のレイヤー構成。
 *
 * 記号の決まりと名前の書き方は PSDTool に合わせる（配布されている PSD がこれを前提に作られているため）。
 * - `*名前` … 同じ階層の `*` の中から 1 つだけ表示する
 * - `!名前` … 常に表示する
 * - `名前:flipx` など … 反転して表示するときの絵。反転はしないので、いつも隠す
 * - path … 階層を `/` でつないだ名前。同じ名前が並ぶときは下から数えて `\1`、`\2` を付ける
 */

/** 木を作るのに要る分だけの、PSD のレイヤー（ag-psd の Layer と同じ向き。children は下から上）。 */
export type RawLayer = {
  name?: string;
  hidden?: boolean;
  children?: RawLayer[];
};

export type TachieNodeKind = "check" | "radio" | "force";

export type TachieNode = {
  path: string;
  /** 記号を外した、画面に出す名前。 */
  label: string;
  kind: TachieNodeKind;
  isFolder: boolean;
  /** 反転用の絵。操作の対象にせず、表示もしない。 */
  isFlipVariant: boolean;
  /** PSD を保存したときに表示されていたか。 */
  initiallyVisible: boolean;
  parent: TachieNode | undefined;
  /** 下から上の順。 */
  children: TachieNode[];
};

export type TachieTree = {
  roots: TachieNode[];
  byPath: Map<string, TachieNode>;
};

/** 表示のチェックが付いているレイヤーの path。親が隠れていれば、付いていても見えない。 */
export type Checked = ReadonlySet<string>;

export function encodeLayerName(name: string): string {
  // eslint-disable-next-line no-control-regex
  return name.replace(/[\x00-\x1f"%'/\\~\x7f]/g, (char) => {
    return "%" + char.charCodeAt(0).toString(16).padStart(2, "0");
  });
}

const FLIP_SUFFIX = /:flip(?:xy|x|y)$/;

function parseName(name: string): {
  label: string;
  kind: TachieNodeKind;
  isFlipVariant: boolean;
} {
  let kind: TachieNodeKind = "check";
  let label = name;
  if (name.length > 1 && name !== "!?") {
    if (name.startsWith("!")) kind = "force";
    else if (name.startsWith("*")) kind = "radio";
    if (kind !== "check") label = name.slice(1);
  }
  const isFlipVariant = FLIP_SUFFIX.test(label);
  return { label: label.replace(FLIP_SUFFIX, ""), kind, isFlipVariant };
}

/**
 * レイヤーの並びから木を作る。
 * onNode で、元のレイヤーと木の節の対応を受け取れる。
 */
export function buildTachieTree<T extends RawLayer>(
  layers: readonly T[],
  onNode?: (node: TachieNode, layer: T) => void,
): TachieTree {
  const byPath = new Map<string, TachieNode>();
  const build = (
    list: readonly T[],
    parent: TachieNode | undefined,
  ): TachieNode[] => {
    const counts = new Map<string, number>();
    return list.map((layer) => {
      const name = layer.name ?? "";
      const index = counts.get(name) ?? 0;
      counts.set(name, index + 1);
      const own = encodeLayerName(name) + (index === 0 ? "" : `\\${index}`);
      const node: TachieNode = {
        path: parent == undefined ? own : `${parent.path}/${own}`,
        ...parseName(name),
        isFolder: layer.children != undefined,
        initiallyVisible: layer.hidden !== true,
        parent,
        children: [],
      };
      byPath.set(node.path, node);
      onNode?.(node, layer);
      node.children = build((layer.children ?? []) as T[], node);
      return node;
    });
  };
  return { roots: build(layers, undefined), byPath };
}

function siblingsOf(tree: TachieTree, node: TachieNode): TachieNode[] {
  return node.parent?.children ?? tree.roots;
}

function radiosOf(tree: TachieTree, node: TachieNode): TachieNode[] {
  return siblingsOf(tree, node).filter(
    (other) => other.kind === "radio" && !other.isFlipVariant,
  );
}

/** 常に表示のものを付け、1 つだけ選ぶ所は必ず 1 つにする。 */
export function normalizeChecked(
  tree: TachieTree,
  checked: Checked,
): Set<string> {
  const result = new Set<string>();
  const visit = (nodes: readonly TachieNode[]) => {
    let radioSeen = false;
    const radios = nodes.filter(
      (node) => node.kind === "radio" && !node.isFlipVariant,
    );
    // 上のレイヤーを優先する
    for (const node of [...nodes].reverse()) {
      if (node.isFlipVariant) continue;
      if (node.kind === "force") result.add(node.path);
      else if (checked.has(node.path)) {
        if (node.kind === "radio") {
          if (radioSeen) continue;
          radioSeen = true;
        }
        result.add(node.path);
      }
    }
    if (radios.length > 0 && !radioSeen)
      result.add(radios[radios.length - 1].path);
    for (const node of nodes) visit(node.children);
  };
  visit(tree.roots);
  return result;
}

/** PSD を保存したときの表示。 */
export function initialChecked(tree: TachieTree): Set<string> {
  const checked = new Set<string>();
  for (const node of tree.byPath.values())
    if (node.initiallyVisible) checked.add(node.path);
  return normalizeChecked(tree, checked);
}

/** 親も含めて表示されているか。 */
export function isShown(node: TachieNode, checked: Checked): boolean {
  for (
    let current: TachieNode | undefined = node;
    current != undefined;
    current = current.parent
  )
    if (!checked.has(current.path)) return false;
  return true;
}

/** レイヤーを押したときの動き。隠れた親の中のものを選んだら、親も表示する。 */
export function toggleNode(
  tree: TachieTree,
  checked: Checked,
  path: string,
): Set<string> {
  const result = new Set(checked);
  const node = tree.byPath.get(path);
  if (node == undefined || node.kind === "force") return result;
  const turnOn = (target: TachieNode) => {
    if (target.kind === "radio")
      for (const other of radiosOf(tree, target)) result.delete(other.path);
    result.add(target.path);
  };
  if (node.kind === "check" && result.has(path) && isShown(node, result)) {
    result.delete(path);
    return result;
  }
  for (
    let current: TachieNode | undefined = node;
    current != undefined;
    current = current.parent
  )
    turnOn(current);
  return result;
}

/**
 * 普段の着せ替えを変えたとき、表情のうち普段と同じだった所を一緒に変える。
 * 服を着替えても、保存した表情が前の服に戻らないようにするため。
 */
export function followBase(
  tree: TachieTree,
  before: Checked,
  after: Checked,
  expression: Checked,
): Set<string> {
  const result = new Set(expression);
  const visit = (nodes: readonly TachieNode[]) => {
    const groups: TachieNode[][] = [
      nodes.filter((node) => node.kind === "radio" && !node.isFlipVariant),
      ...nodes.filter((node) => node.kind === "check").map((node) => [node]),
    ];
    for (const group of groups) {
      const same = group.every(
        ({ path }) => expression.has(path) === before.has(path),
      );
      if (!same) continue;
      for (const { path } of group)
        if (after.has(path)) result.add(path);
        else result.delete(path);
    }
    for (const node of nodes) visit(node.children);
  };
  visit(tree.roots);
  return normalizeChecked(tree, result);
}

/** 表示の状態を PSDTool と同じ書き方の文字列にする（見えている末端のレイヤーを上から並べる）。 */
export function serializeChecked(tree: TachieTree, checked: Checked): string {
  const lines: string[] = [];
  const visit = (nodes: readonly TachieNode[]) => {
    for (const node of [...nodes].reverse()) {
      if (!checked.has(node.path)) continue;
      const before = lines.length;
      visit(node.children);
      if (lines.length === before) lines.push(node.path);
    }
  };
  visit(tree.roots);
  return lines.join("\n");
}

/** 文字列に出てくるレイヤーと、その親を集める。 */
function mentioned(state: string): { paths: Set<string>; exact: boolean } {
  const exact = state.startsWith("/");
  const paths = new Set<string>();
  for (const line of state.replaceAll("\r", "").split("\n")) {
    if (line === "" || line === "/") continue;
    const path = exact ? line.slice(1) : line;
    if (exact) {
      paths.add(path);
      continue;
    }
    const parts = path.split("/");
    for (let i = 1; i <= parts.length; i++)
      paths.add(parts.slice(0, i).join("/"));
  }
  return { paths, exact };
}

/**
 * serializeChecked や .pfv の文字列を読み、表示の状態にする。
 * 書かれていない所のうち、隠れたフォルダの中は今の選択を残す（PSDTool と同じ）。
 */
export function applyState(
  tree: TachieTree,
  checked: Checked,
  state: string,
): Set<string> {
  const { paths, exact } = mentioned(state);
  if (exact) return normalizeChecked(tree, paths);
  const result = new Set(checked);
  const visit = (nodes: readonly TachieNode[]) => {
    for (const node of nodes) {
      if (paths.has(node.path)) {
        result.add(node.path);
        visit(node.children);
      } else result.delete(node.path);
    }
  };
  visit(tree.roots);
  return normalizeChecked(tree, result);
}

/** 決められた範囲（filter）だけに state を当てる。範囲の外は今のまま。filters は外側から順に絞る。 */
export function applyPartialState(
  tree: TachieTree,
  checked: Checked,
  state: string,
  filters: readonly string[],
): Set<string> {
  if (filters.length === 0) return applyState(tree, checked, state);
  const { paths } = mentioned(state);
  const allowed = filters.map((filter) => mentioned(filter).paths);
  const result = new Set(checked);
  const visit = (nodes: readonly TachieNode[]) => {
    for (const node of nodes) {
      if (!allowed.every((filter) => filter.has(node.path))) continue;
      if (paths.has(node.path)) {
        result.add(node.path);
        visit(node.children);
      } else result.delete(node.path);
    }
  };
  visit(tree.roots);
  return normalizeChecked(tree, result);
}
