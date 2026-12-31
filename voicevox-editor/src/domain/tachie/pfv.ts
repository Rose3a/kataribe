/**
 * 表情の組み合わせのファイル（PSDTool のお気に入り、.pfv）の読み書き。
 * 専用の形式を作らず、PSDTool や配布物の .pfv とそのまま行き来できるようにする。
 */
import { encodeLayerName } from "./tree";

export const PFV_HEADER = "[PSDToolFavorites-v1]";

export type TachieExpression = {
  /** フォルダも含めた名前（`/` 区切り）。同じファイルの中で重ならない。 */
  name: string;
  /** レイヤーの表示の状態。 */
  state: string;
  /** 変えてよい範囲。空なら全体。外側のフィルターから順に並ぶ。 */
  filters: string[];
};

export type Pfv = {
  expressions: TachieExpression[];
  /** 読んだファイルの項目。書き戻すときに、画面で扱わないものを失わないために残す。 */
  entries: PfvEntry[];
  header: string[];
};

type PfvEntry = { path: string; type: string; body: string };

function decode(text: string): string {
  try {
    return decodeURIComponent(text);
  } catch {
    return text;
  }
}

export function emptyPfv(): Pfv {
  return {
    expressions: [],
    entries: [],
    header: ["root-name/kataribe", "faview-mode/2"],
  };
}

function toExpressions(entries: readonly PfvEntry[]): TachieExpression[] {
  const filters = entries.filter((entry) => entry.type === "filter");
  return entries
    .filter((entry) => entry.type === "item")
    .map((entry) => ({
      name: entry.path.split("/").map(decode).join("/"),
      state: entry.body,
      filters: filters
        .filter((filter) => entry.path.startsWith(`${filter.path}/`))
        .sort((a, b) => a.path.length - b.path.length)
        .map((filter) => filter.body)
        .filter((body) => body !== ""),
    }));
}

export function parsePfv(text: string): Pfv {
  const lines = text
    .replace(/^\uFEFF/, "")
    .replaceAll("\r", "")
    .split("\n");
  if (lines.shift() !== PFV_HEADER)
    throw new Error("表情のファイル（.pfv）の形式が違います");
  const header: string[] = [];
  const entries: PfvEntry[] = [];
  for (const line of lines) {
    if (line === "") continue;
    if (line.length > 2 && line.startsWith("//")) {
      const [path, type = "item"] = line.slice(2).split("~");
      entries.push({ path, type, body: "" });
      continue;
    }
    const last = entries.at(-1);
    if (last == undefined) header.push(line);
    else last.body = last.body === "" ? line : `${last.body}\n${line}`;
  }
  return { header, entries, expressions: toExpressions(entries) };
}

export function stringifyPfv(pfv: Pfv): string {
  const lines = [PFV_HEADER, ...pfv.header, ""];
  for (const { path, type, body } of pfv.entries) {
    lines.push(`//${path}${type === "item" ? "" : `~${type}`}`);
    if (body !== "") lines.push(body);
    lines.push("");
  }
  return lines.join("\n");
}

function withEntries(pfv: Pfv, entries: PfvEntry[]): Pfv {
  return { header: pfv.header, entries, expressions: toExpressions(entries) };
}

function encodePath(name: string): string {
  return name.split("/").map(encodeLayerName).join("/");
}

const samePath = (entry: PfvEntry, name: string) =>
  entry.type === "item" && entry.path.split("/").map(decode).join("/") === name;

/** 表情を足す。同じ名前があれば中身を置き換える。 */
export function putExpression(pfv: Pfv, name: string, state: string): Pfv {
  const found = pfv.entries.some((entry) => samePath(entry, name));
  return withEntries(
    pfv,
    found
      ? pfv.entries.map((entry) =>
          samePath(entry, name) ? { ...entry, body: state } : entry,
        )
      : [...pfv.entries, { path: encodePath(name), type: "item", body: state }],
  );
}

export function removeExpression(pfv: Pfv, name: string): Pfv {
  return withEntries(
    pfv,
    pfv.entries.filter((entry) => !samePath(entry, name)),
  );
}
