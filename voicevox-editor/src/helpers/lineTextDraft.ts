import { shallowReactive } from "vue";
import type { AudioKey } from "@/type/preload";

/**
 * セリフ欄に打ったまま、まだストアに確定していない文字。
 * 確定は欄を離れたときに行い、エンジンへの問い合わせを待つので少しかかる。
 * その間に押された再生ボタンなどが、打つ前の文字を見ないようにここで共有する。
 */
type LineTextDraft = { text: string; commit: () => Promise<void> };

const drafts = shallowReactive(new Map<AudioKey, LineTextDraft>());

export function setLineTextDraft(audioKey: AudioKey, draft: LineTextDraft) {
  drafts.set(audioKey, draft);
}

export function clearLineTextDraft(audioKey: AudioKey) {
  drafts.delete(audioKey);
}

/** 打っている途中の文字。無ければ undefined（ストアの文字が最新）。 */
export function lineTextDraft(audioKey: AudioKey): string | undefined {
  return drafts.get(audioKey)?.text;
}

/** 打っている途中の文字をすべて確定し、ストアに入るまで待つ。 */
export async function commitLineTextDrafts(): Promise<void> {
  await Promise.all([...drafts.values()].map((draft) => draft.commit()));
}
