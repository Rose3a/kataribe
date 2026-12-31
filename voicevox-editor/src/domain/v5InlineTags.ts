/**
 * Irodori-TTS v5 のインライン演技タグ定義と挿入ヘルパー。
 *
 * - スコープタグ（<name>...</name>）: モデル語彙に追加された 7 種の特殊トークンペア。
 *   範囲で囲むことで発話区間全体のトーン・声量・話速を制御する。
 * - ブラケットタグ（[...]）: 公式 docs/tag_examples.md および tags.csv に基づく
 *   複合デリバリータグ（2〜3 語の組み合わせ）、単体タグ（連続クリックでカンマ結合）、
 *   および非言語イベント（息継ぎ・笑い・ためらい・間）。
 */

import type { SplitTextWhenPasteType } from "@/type/preload";

export type V5ScopedTag = {
  /** タグ名（例: "whisper" -> <whisper>...</whisper>） */
  name: string;
  label: string;
  description: string;
};

export type V5ScopedPreset = {
  /** 開き側に挿入する文字列（例: "<whisper>[hushed, breathy]"） */
  open: string;
  /** 閉じ側に挿入する文字列（例: "</whisper>"） */
  close: string;
  /** メニュー表示名 */
  label: string;
  description: string;
};

export type V5BracketTagKind = "delivery" | "event";

export type V5BracketTag = {
  /** ブラケット表記そのまま（例: "[calm, measured narration]" / "[soft inhalation]"） */
  tag: string;
  label: string;
  /**
   * delivery: 話し方・感情指定。直前がイベント系でない [...] の場合は
   *           "[a, b]" へカンマ結合する。
   * event:    息継ぎ・笑い・ためらい・間などの独立イベント。常に単独の [...] として挿入する。
   */
  kind: V5BracketTagKind;
};

export type V5BracketTagGroup = {
  label: string;
  /** true のとき「定番の組み合わせ」サブメニューに配置 */
  preset?: boolean;
  items: V5BracketTag[];
};

export type V5TagEditResult = {
  text: string;
  cursor: number;
};

export const V5_SCOPED_TAGS: V5ScopedTag[] = [
  { name: "whisper", label: "ささやき", description: "小声・耳元のささやき声" },
  { name: "emphasis", label: "強調", description: "言葉を際立たせて強調する" },
  { name: "soft", label: "やわらかく", description: "優しく柔らかなトーン" },
  { name: "fast", label: "早口", description: "テンポを上げて速めに話す" },
  { name: "slow", label: "ゆっくり", description: "テンポを落としてゆっくり話す" },
  { name: "stress", label: "強勢", description: "語調・アクセントを強く立てる" },
  { name: "forceful", label: "力強く", description: "強い意志・迫力のある口調" },
];

export const V5_SCOPED_PRESETS: V5ScopedPreset[] = [
  {
    open: "<whisper>[hushed, breathy]",
    close: "</whisper>",
    label: "<whisper>[hushed, breathy] ひそひそささやき",
    description: "近マイク・耳元でひそひそとささやく",
  },
  {
    open: "<whisper>[tender, breathy]<slow>",
    close: "</slow></whisper>",
    label: "<whisper>[tender, breathy]<slow> ゆっくり優しくささやく（ASMR）",
    description: "息遣いを添えてゆっくり優しくささやく",
  },
  {
    open: "<soft>[gentle, breathy]",
    close: "</soft>",
    label: "<soft>[gentle, breathy] 優しく柔らかく（耳元・添い寝）",
    description: "柔らかく息を添えた優しい声",
  },
  {
    open: "<soft>[breathy, intimate]",
    close: "</soft>",
    label: "<soft>[breathy, intimate] 親密に・近くで甘く",
    description: "距離の近い親密なトーン",
  },
  {
    open: "<forceful>[furious, shouting]",
    close: "</forceful>",
    label: "<forceful>[furious, shouting] 激怒して怒鳴る",
    description: "強い声圧で激しく怒鳴る・言い放つ",
  },
];

export const V5_BRACKET_TAG_GROUPS: V5BracketTagGroup[] = [
  {
    label: "感情・ドラマ演技（定番）",
    preset: true,
    items: [
      { tag: "[cheerful and energetic]", label: "元気いっぱい・嬉しそうに", kind: "delivery" },
      { tag: "[playful, teasing, breathy]", label: "からかいながら・甘くおどけて", kind: "delivery" },
      { tag: "[playfully smug]", label: "得意げに・ドヤ顔で", kind: "delivery" },
      { tag: "[shy, breathy]", label: "恥ずかしそうに・息混じりに", kind: "delivery" },
      { tag: "[gentle, breathy]", label: "優しく・息を添えて", kind: "delivery" },
      { tag: "[breathy, intimate]", label: "親密に・近くで甘く", kind: "delivery" },
      { tag: "[startled, breathy]", label: "はっと驚いて", kind: "delivery" },
      { tag: "[flustered, stammering]", label: "慌てて・しどろもどろに", kind: "delivery" },
      { tag: "[furious, shouting]", label: "激怒して・怒鳴る", kind: "delivery" },
      { tag: "[low, menacing]", label: "低く・凄みのある声で", kind: "delivery" },
      { tag: "[tearful, trembling]", label: "涙声で・声を震わせて", kind: "delivery" },
      { tag: "[weary, resigned]", label: "うんざり・諦め気味に", kind: "delivery" },
      { tag: "[weary, breathy]", label: "疲れ果てて・力なく", kind: "delivery" },
      { tag: "[thoughtful, hesitant]", label: "考え込みながら・ためらいつつ", kind: "delivery" },
    ],
  },
  {
    label: "ナレーション・会話・報道（定番）",
    preset: true,
    items: [
      { tag: "[calm, measured narration]", label: "落ち着いた整ったナレーション", kind: "delivery" },
      { tag: "[calm, reflective narrative tone]", label: "穏やかで回想的な語り", kind: "delivery" },
      { tag: "[calm, somber narrative tone]", label: "静かでしんみりした語り", kind: "delivery" },
      { tag: "[serious, composed narrative tone]", label: "真剣で落ち着いた語り", kind: "delivery" },
      { tag: "[composed, professional newsreading tone]", label: "ニュース・報道アナウンス", kind: "delivery" },
      { tag: "[calm, matter-of-fact]", label: "淡々と・事務的に", kind: "delivery" },
      { tag: "[casual, conversational]", label: "気さくな会話・トーク", kind: "delivery" },
      { tag: "[cheerful, polite, smiling tone]", label: "明るく丁寧・笑顔で", kind: "delivery" },
    ],
  },
  {
    label: "感情（単体・カンマ結合可）",
    items: [
      { tag: "[cheerful]", label: "明るく元気に", kind: "delivery" },
      { tag: "[excited]", label: "ワクワク・興奮して", kind: "delivery" },
      { tag: "[surprised]", label: "驚いて", kind: "delivery" },
      { tag: "[angry]", label: "怒って", kind: "delivery" },
      { tag: "[exasperated]", label: "呆れて・うんざりして", kind: "delivery" },
      { tag: "[worried]", label: "心配そうに", kind: "delivery" },
      { tag: "[panicked]", label: "パニック・焦って", kind: "delivery" },
      { tag: "[flustered]", label: "慌てて・うろたえて", kind: "delivery" },
      { tag: "[relieved]", label: "ほっとして・安堵", kind: "delivery" },
      { tag: "[shy]", label: "恥ずかしそうに", kind: "delivery" },
      { tag: "[embarrassed]", label: "照れながら", kind: "delivery" },
      { tag: "[tearful]", label: "涙声で", kind: "delivery" },
      { tag: "[affectionate]", label: "愛情を込めて", kind: "delivery" },
    ],
  },
  {
    label: "話し方・声質（単体・カンマ結合可）",
    items: [
      { tag: "[calm]", label: "落ち着いて", kind: "delivery" },
      { tag: "[gentle]", label: "優しく", kind: "delivery" },
      { tag: "[soft]", label: "柔らかく控えめに", kind: "delivery" },
      { tag: "[breathy]", label: "息混じりに", kind: "delivery" },
      { tag: "[hushed]", label: "声を潜めて", kind: "delivery" },
      { tag: "[tender]", label: "慈しむように優しく", kind: "delivery" },
      { tag: "[playful]", label: "おどけて・茶目っ気たっぷりに", kind: "delivery" },
      { tag: "[teasing]", label: "からかうように", kind: "delivery" },
      { tag: "[serious]", label: "真剣に", kind: "delivery" },
      { tag: "[urgent]", label: "切羽詰まって・急いで", kind: "delivery" },
      { tag: "[sleepy]", label: "眠そうに", kind: "delivery" },
      { tag: "[trembling]", label: "声を震わせて", kind: "delivery" },
      { tag: "[shouting]", label: "叫ぶように", kind: "delivery" },
    ],
  },
  {
    label: "息継ぎ・笑い・ためらい・間",
    items: [
      { tag: "[soft inhalation]", label: "軽く息を吸う", kind: "event" },
      { tag: "[soft exhalation]", label: "そっと息を吐く", kind: "event" },
      { tag: "[sharp inhale]", label: "はっと鋭く息を吸う", kind: "event" },
      { tag: "[shaky inhale]", label: "震えながら息を吸う", kind: "event" },
      { tag: "[soft breathy exhale]", label: "柔らかい吐息", kind: "event" },
      { tag: "[soft sighing exhale]", label: "ため息混じりの吐息", kind: "event" },
      { tag: "[long weary sigh]", label: "長く疲れたため息", kind: "event" },
      { tag: "[soft sigh]", label: "小さなため息", kind: "event" },
      { tag: "[sigh]", label: "ため息", kind: "event" },
      { tag: "[sharp gasp]", label: "はっと息をのむ", kind: "event" },
      { tag: "[gasp]", label: "息をのむ", kind: "event" },
      { tag: "[soft breathy giggle]", label: "小さく柔らかい笑い", kind: "event" },
      { tag: "[breathy giggle]", label: "息混じりのくすっと笑い", kind: "event" },
      { tag: "[soft giggle]", label: "小さく笑う", kind: "event" },
      { tag: "[giggle]", label: "くすっと笑う", kind: "event" },
      { tag: "[breathy chuckle]", label: "息混じりの含み笑い", kind: "event" },
      { tag: "[soft chuckle]", label: "優しい含み笑い", kind: "event" },
      { tag: "[chuckle]", label: "くすくす笑い", kind: "event" },
      { tag: "[laughing]", label: "笑い声", kind: "event" },
      { tag: "[crying]", label: "泣き声", kind: "event" },
      { tag: "[panting]", label: "息切れ・ハァハァ", kind: "event" },
      { tag: "[brief hesitation]", label: "短い言い淀み", kind: "event" },
      { tag: "[drawn-out thinking hum]", label: "うーんと考え込む", kind: "event" },
      { tag: "[lip smack]", label: "リップ音", kind: "event" },
      { tag: "[brief pause]", label: "短い間", kind: "event" },
      { tag: "[pause]", label: "間（ポーズ）", kind: "event" },
      { tag: "[long pause]", label: "長い間", kind: "event" },
    ],
  },
];

const V5_EVENT_TAG_SET = new Set<string>([
  ...V5_BRACKET_TAG_GROUPS.flatMap((group) =>
    group.items
      .filter((item) => item.kind === "event")
      .map((item) => item.tag.toLowerCase()),
  ),
  "[breath]",
  "[inhale]",
  "[exhale]",
  "[sob]",
  "[cough]",
  "[yawn]",
  "[sniff]",
  "[throat clearing]",
]);

/** 息継ぎ・笑い・間などの非言語イベントタグか判定する（カンマ結合の対象外）。 */
export function isV5EventBracketTag(bracketTag: string): boolean {
  return V5_EVENT_TAG_SET.has(bracketTag.trim().toLowerCase());
}

/**
 * ブラケットタグ [...] をカーソル位置へ挿入する。
 *
 * - 本家 docs/tag_examples.md に合わせ、タグ直後に余分な半角スペースは入れない。
 * - kind === "delivery" かつカーソル直前がイベント系でない `[...]` のときは、
 *   新しい括弧を増やさず `[a, b]` のようにカンマで結合する（重複語句は省く）。
 * - kind === "event" または直前がイベントタグのときは独立した `[...]` として連結する。
 */
export function applyV5BracketTag(
  text: string,
  cursor: number,
  tag: string,
  kind: V5BracketTagKind = "delivery",
): V5TagEditResult {
  const safeCursor = Math.max(0, Math.min(cursor, text.length));
  const before = text.slice(0, safeCursor);
  const after = text.slice(safeCursor);

  if (kind === "delivery") {
    const prevMatch = before.match(/\[([^[\]]+)\]$/);
    if (prevMatch && !isV5EventBracketTag(prevMatch[0])) {
      const existingInner = prevMatch[1].trim();
      const incomingInner = tag.replace(/^\[|\]$/g, "").trim();
      const existingSet = new Set(
        existingInner
          .split(",")
          .map((part) => part.trim().toLowerCase())
          .filter(Boolean),
      );
      const additions = incomingInner
        .split(",")
        .map((part) => part.trim())
        .filter(
          (part) => part.length > 0 && !existingSet.has(part.toLowerCase()),
        );
      if (additions.length === 0) {
        return { text, cursor: safeCursor };
      }
      const prefix = before.slice(0, before.length - prevMatch[0].length);
      const merged = `[${existingInner}, ${additions.join(", ")}]`;
      return {
        text: prefix + merged + after,
        cursor: prefix.length + merged.length,
      };
    }
  }

  return {
    text: before + tag + after,
    cursor: safeCursor + tag.length,
  };
}

/**
 * スコープタグ（またはスコープ＋ブラケットの定番セット）で選択範囲を囲む。
 * 選択範囲が空で行に文字がある場合は行全体を囲んで末尾へ、空行なら内側へ、
 * 選択範囲があれば閉じタグの後ろへカーソルを移動する。
 */
export function applyV5ScopedWrap(
  text: string,
  start: number,
  end: number,
  open: string,
  close: string,
): V5TagEditResult {
  const safeStart = Math.max(0, Math.min(start, text.length));
  const safeEnd = Math.max(safeStart, Math.min(end, text.length));
  if (safeStart === safeEnd) {
    if (text.length === 0) {
      return { text: open + close, cursor: open.length };
    }
    const nextText = open + text + close;
    return { text: nextText, cursor: nextText.length };
  }
  const selected = text.slice(safeStart, safeEnd);
  const nextText =
    text.slice(0, safeStart) + open + selected + close + text.slice(safeEnd);
  const cursor = safeStart + open.length + selected.length + close.length;
  return { text: nextText, cursor };
}

const V5_SCOPED_TAG_PATTERN =
  "whisper|emphasis|soft|fast|slow|stress|forceful";
const V5_SCOPED_TAG_TOKEN_RE = new RegExp(
  `<(\\/?)(${V5_SCOPED_TAG_PATTERN})>`,
  "gi",
);
const V5_SCOPED_TAG_ONLY_LINE_RE = new RegExp(
  `^(?:\\s*<\\/?(?:${V5_SCOPED_TAG_PATTERN})>)+\\s*$`,
  "i",
);
// 句点の直後に続く閉じ括弧や v5 スコープの閉じタグ（例: 。</soft> や 。」</whisper>）を
// 次の行へ切り離さないように含めて区切る。
const PASTE_PERIOD_SPLIT_RE = new RegExp(
  `。([」』）】》]*(?:\\s*<\\/(?:${V5_SCOPED_TAG_PATTERN})>)*)`,
  "gi",
);

function updateOpenScopeStack(stack: string[], text: string): void {
  V5_SCOPED_TAG_TOKEN_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = V5_SCOPED_TAG_TOKEN_RE.exec(text)) !== null) {
    const isClose = match[1] === "/";
    const name = match[2].toLowerCase();
    if (!isClose) {
      stack.push(name);
    } else {
      const idx = stack.lastIndexOf(name);
      if (idx !== -1) {
        stack.splice(idx, 1);
      }
    }
  }
}

/**
 * ペースト時のテキスト分割。
 *
 * - `。</soft>` のような直後の閉じタグを別行に分離しない。
 * - `<soft>\n...\n</soft>` のようなタグだけの行を単独セルにしない。
 * - 複数文・複数行にまたがる `<soft>A。B。</soft>` を分割したときは、
 *   各セルが単体で成立するように自動で閉じタグ・開きタグを補完する。
 * - 文字列全体がタグのみ（例: 手動で `</soft>` だけ貼り付け）の場合はそのまま返す。
 */
export function splitTextForPaste(
  text: string,
  splitType: SplitTextWhenPasteType,
): string[] {
  if (splitType === "OFF") {
    return [text];
  }

  const normalized =
    splitType === "PERIOD_AND_NEW_LINE"
      ? text.replace(PASTE_PERIOD_SPLIT_RE, "。$1\r\n")
      : text;
  const rawLines = normalized.split(/\r\n|\r|\n/);

  const result: string[] = [];
  const openScopes: string[] = [];

  for (const rawLine of rawLines) {
    const trimmed = rawLine.trim();
    if (trimmed === "") {
      continue;
    }

    if (V5_SCOPED_TAG_ONLY_LINE_RE.test(trimmed)) {
      updateOpenScopeStack(openScopes, trimmed);
      continue;
    }

    const prefix = openScopes.map((name) => `<${name}>`).join("");
    updateOpenScopeStack(openScopes, trimmed);
    const suffix = [...openScopes]
      .reverse()
      .map((name) => `</${name}>`)
      .join("");
    result.push(prefix + trimmed + suffix);
  }

  return result.length > 0 ? result : [text];
}
