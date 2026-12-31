/**
 * セリフのうち、声に出さない書き込み（演出タグと絵文字）を見分ける。
 *
 * 「[calm] おはよう」「<laugh>」「😊」は話し方の指示で、エンジンは読み上げない。
 * 文字ごとの表示・口パク・発話時刻の測定では、無いものとして扱う。
 */

/** タグの範囲は text_cleanup.py の _V5_ANNOTATION_TAG・acting_tags.py の _STRICT とそろえる。 */
const UNSPOKEN =
  /\[[^[\]]*\]|［[^［］]*］|<[^<>]*>|＜[^＜＞]*＞|\p{Extended_Pictographic}(?:\p{Extended_Pictographic}|\p{Emoji_Modifier}|\u200d|\ufe0e|\ufe0f)*/gu;

/** 声に出す文字だけのセリフ。 */
export function spokenText(text: string): string {
  return text.replace(UNSPOKEN, "");
}

/** セリフを文字ごとに分け、それぞれを声に出すかを付ける。 */
export function markSpoken(text: string): { char: string; spoken: boolean }[] {
  const marked: { char: string; spoken: boolean }[] = [];
  const add = (part: string, spoken: boolean) => {
    for (const char of part) marked.push({ char, spoken });
  };
  let end = 0;
  for (const match of text.matchAll(UNSPOKEN)) {
    add(text.slice(end, match.index), true);
    add(match[0], false);
    end = match.index + match[0].length;
  }
  add(text.slice(end), true);
  return marked;
}
