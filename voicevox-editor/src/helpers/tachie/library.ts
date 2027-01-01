/**
 * 話者ごとの立ち絵。エンジンが話者ファイルの隣に置いている PSD と設定を取り、読み込んだ絵を覚えておく。
 */
import { shallowReactive } from "vue";
import { z } from "zod";
import { loadImageSet, loadPsd, type ImageSet } from "./loader";
import { TachiePuppet } from "./puppet";
import type { TachieDocument } from "./renderer";
import { parsePfv } from "@/domain/tachie/pfv";
import {
  applyPartialState,
  applyState,
  initialChecked,
  type TachieTree,
} from "@/domain/tachie/tree";
import { irodoriRequest } from "@/helpers/irodoriEngine";
import type { CharacterInfo, StyleInfo } from "@/type/preload";

const partsOverrideSchema = z.object({
  mouth: z
    .union([
      z.object({
        closed: z.string(),
        opens: z.array(z.string()),
        vowels: z
          .object({
            a: z.string().optional(),
            i: z.string().optional(),
            u: z.string().optional(),
            e: z.string().optional(),
            o: z.string().optional(),
          })
          .optional(),
      }),
      z.literal("none"),
    ])
    .optional(),
  eyes: z
    .union([
      z.object({ closed: z.string(), mids: z.array(z.string()) }),
      z.literal("none"),
    ])
    .optional(),
});

const viewSchema = z.object({
  zoom: z.number().min(1).max(4),
  x: z.number().min(0).max(1),
  y: z.number().min(0).max(1),
});

const configSchema = z.object({
  /** 読み込んだファイルの名前。 */
  sourceName: z.string().optional(),
  /** 普段の着せ替え（PSDTool と同じ書き方）。 */
  state: z.string().optional(),
  /** 口と目の割り当てを手で直した分。 */
  parts: partsOverrideSchema.optional(),
  /** 立ち絵の表示位置（拡大・中心位置）。 */
  view: viewSchema.optional(),
});
export type TachieConfig = z.infer<typeof configSchema>;

const infoSchema = z.object({
  psd: z
    .object({ version: z.string(), bytes: z.number(), name: z.string() })
    .nullable(),
  // 手で直して合わなくなった設定は、無いものとして扱う
  config: configSchema.nullable().catch(null),
  pfv: z.string().nullable(),
  readme: z.string().nullable(),
  /** 同梱の絵でなく、この話者のアイコンがあるか。 */
  hasIcon: z.boolean(),
  /** 1 枚ずつの画像の立ち絵があるか。 */
  hasPortrait: z.boolean(),
});
export type TachieInfo = z.infer<typeof infoSchema>;

const choiceSchema = z.object({
  entry: z.string(),
  name: z.string(),
  width: z.number(),
  height: z.number(),
  bytes: z.number(),
});
export type TachieChoice = z.infer<typeof choiceSchema>;

const UPLOAD_TIMEOUT_MS = 300000;

const keyOf = (endpoint: string, speaker: string) => `${endpoint} ${speaker}`;

/** 取った情報。立ち絵を付けられない話者や、この機能の無いエンジンは "unavailable"。 */
const infos = shallowReactive(new Map<string, TachieInfo | "unavailable">());
const pending = new Map<string, Promise<void>>();

async function readJson(response: Response): Promise<unknown> {
  if (response.ok) return await response.json();
  let detail = await response.text();
  try {
    detail = (JSON.parse(detail) as { detail?: string }).detail ?? detail;
  } catch {
    // JSON でなければ本文のまま
  }
  throw new Error(detail || `立ち絵の通信に失敗しました (${response.status})`);
}

/** 取得済みの情報。まだ取っていなければ undefined（loadTachieInfo で取る）。 */
export function tachieInfo(
  endpoint: string,
  speaker: string,
): TachieInfo | "unavailable" | undefined {
  return infos.get(keyOf(endpoint, speaker));
}

export async function loadTachieInfo(
  endpoint: string,
  speaker: string,
): Promise<void> {
  const key = keyOf(endpoint, speaker);
  const running = pending.get(key);
  if (running != undefined) return await running;
  const promise = (async () => {
    const response = await irodoriRequest(
      endpoint,
      `/irodori/tachie?speaker=${encodeURIComponent(speaker)}`,
      { timeoutMs: 10000 },
    );
    const info =
      response.status === 404
        ? "unavailable"
        : infoSchema.parse(await readJson(response));
    // 同じ中身なら置き換えず、見ている側に描き直させない
    if (JSON.stringify(infos.get(key)) !== JSON.stringify(info))
      infos.set(key, info);
  })()
    .catch((error: unknown) => {
      // エンジンと話せないときは、今までの画像を出すだけにする
      if (!infos.has(key)) infos.set(key, "unavailable");
      throw error;
    })
    .finally(() => pending.delete(key));
  pending.set(key, promise);
  await promise;
}

async function post(
  endpoint: string,
  path: string,
  speaker: string,
  body: Record<string, unknown>,
): Promise<void> {
  const response = await irodoriRequest(endpoint, `/irodori/tachie/${path}`, {
    method: "POST",
    body: { speaker, ...body },
    // アイコンを変えると話者一覧を作り直す
    timeoutMs: 120000,
  });
  infos.set(
    keyOf(endpoint, speaker),
    infoSchema.parse(await readJson(response)),
  );
}

/** エンジンが受け取る大きさの上限（tachie_store.py の MAX_UPLOAD_BYTES と同じ）。 */
const MAX_UPLOAD_MB = 512;

/** 大きすぎるファイルなら、その説明。送り始めると、エンジンの断りが届く前に接続が切れて理由を出せない。 */
export function tachieFileProblem({
  name,
  size,
}: Pick<File, "name" | "size">): string | undefined {
  const megabytes = size / 1024 / 1024;
  if (megabytes <= MAX_UPLOAD_MB) return undefined;
  const advice = /\.zip$/i.test(name)
    ? "ZIP を展開して、中の PSD を 1 つ選んでください。"
    : "使わないレイヤーを減らすか、小さくした PSD を選んでください。";
  return `ファイルが大きすぎます（${Math.ceil(megabytes)}MB）。読み込めるのは ${MAX_UPLOAD_MB}MB までです。${advice}`;
}

/** PSD か ZIP を話者に付ける。ZIP に PSD が複数あれば、選択肢を返して何もしない。 */
export async function uploadTachie(
  endpoint: string,
  speaker: string,
  file: File,
  entry?: string,
): Promise<TachieChoice[] | undefined> {
  const query = new URLSearchParams({ speaker, name: file.name });
  if (entry != undefined) query.set("entry", entry);
  const result = await readJson(
    await irodoriRequest(endpoint, `/irodori/tachie/psd?${query.toString()}`, {
      method: "POST",
      body: file,
      timeoutMs: UPLOAD_TIMEOUT_MS,
    }),
  );
  const choices = z
    .object({ choices: z.array(choiceSchema) })
    .safeParse(result);
  if (choices.success) return choices.data.choices;
  infos.set(keyOf(endpoint, speaker), infoSchema.parse(result));
  return undefined;
}

export async function saveTachie(
  endpoint: string,
  speaker: string,
  value: { config?: TachieConfig; pfv?: string },
): Promise<void> {
  await post(endpoint, "save", speaker, value);
}

/** icon は PNG の data URL。 */
export async function saveTachieIcon(
  endpoint: string,
  speaker: string,
  icon: string,
): Promise<void> {
  await post(endpoint, "icon", speaker, { icon });
}

export async function deleteTachie(
  endpoint: string,
  speaker: string,
): Promise<void> {
  await post(endpoint, "delete", speaker, {});
}

/** 掛け合いで行を移るたびに読み直さないよう、最近の数人分を残す。 */
const MAX_DOCUMENTS = 4;
const documents = new Map<string, Promise<TachieDocument>>();

async function remember(
  key: string,
  load: () => Promise<TachieDocument>,
): Promise<TachieDocument> {
  const found = documents.get(key);
  const document = found ?? load();
  documents.delete(key);
  documents.set(key, document);
  if (documents.size > MAX_DOCUMENTS) {
    const [oldest] = documents.keys();
    documents.delete(oldest);
  }
  try {
    return await document;
  } catch (error) {
    documents.delete(key);
    throw error;
  }
}

export async function loadSpeakerPsd(
  endpoint: string,
  speaker: string,
  version: string,
): Promise<TachieDocument> {
  return await remember(`${keyOf(endpoint, speaker)} ${version}`, async () => {
    const response = await irodoriRequest(
      endpoint,
      `/irodori/tachie/psd?speaker=${encodeURIComponent(speaker)}`,
      { timeoutMs: UPLOAD_TIMEOUT_MS },
    );
    if (!response.ok) await readJson(response);
    return await loadPsd(await response.arrayBuffer());
  });
}

export async function loadPortraitImages(
  set: ImageSet,
): Promise<TachieDocument> {
  return await remember(
    JSON.stringify(set),
    async () => await loadImageSet(set),
  );
}

/** PSD の無い話者で使う、1 枚ずつ描かれた画像の組。 */
export function imageSetOf(
  character: CharacterInfo | undefined,
  style: StyleInfo | undefined,
): ImageSet | undefined {
  const portrait = style?.portraitPath || character?.portraitPath;
  if (!portrait) return undefined;
  return {
    portrait,
    mouthOpen: style?.mouthOpenPath,
    blink: style?.blinkPath,
    mouths: style?.mouthPaths,
  };
}

/** 普段の着せ替えに、行で選んだ表情を重ねた表示の状態。 */
export function checkedFor(
  tree: TachieTree,
  info: Pick<TachieInfo, "config" | "pfv"> | undefined,
  expression: string | undefined,
): Set<string> {
  let checked = initialChecked(tree);
  if (info?.config?.state != undefined)
    checked = applyState(tree, checked, info.config.state);
  const found =
    expression == undefined
      ? undefined
      : expressionsOf(info).find(({ name }) => name === expression);
  return found == undefined
    ? checked
    : applyPartialState(tree, checked, found.state, found.filters);
}

export function expressionsOf(info: Pick<TachieInfo, "pfv"> | undefined) {
  if (info?.pfv == undefined) return [];
  try {
    return parsePfv(info.pfv).expressions;
  } catch {
    return [];
  }
}

export function makePuppet(
  document: TachieDocument,
  info: Pick<TachieInfo, "config" | "pfv"> | undefined,
  expression: string | undefined,
): TachiePuppet {
  return new TachiePuppet(
    document,
    checkedFor(document.tree, info, expression),
    info?.config?.parts,
  );
}
