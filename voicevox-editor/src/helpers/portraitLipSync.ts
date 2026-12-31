/**
 * 立ち絵の口パクに使う、音量・設定・母音の時刻。
 *
 * 口の開き具合は音量で決める。『あいうえお』の口がある立ち絵では、開いている間の形を母音の時刻から選ぶ。
 * どの絵をいつ出すかは domain/tachie/motion.ts が決める。
 */

/** 20ms のRMSエンベロープ。音声の追加ルーティングはしない。 */
export const ENVELOPE_SECONDS = 0.02;

export type LipSyncMode = "off" | "simple" | "vowel";

/** 母音タイムラインの作り方。mora=セリフから推定、asr=ASRのトークン時刻から。 */
export type TimelineSource = "mora" | "asr";

export const TIMELINE_SOURCE_LABELS: Record<TimelineSource, string> = {
  mora: "推定（文字数から）",
  asr: "ASR（発話時刻から）",
};

/**
 * 口パクに ASR で測った発話時刻を使うか。
 * セリフの文字ごとの表示が同じ時刻を測るので、表示がオンなら口もそれに合わせる。
 */
export function usesAsrLipSync(settings: {
  lipSyncTimeline: TimelineSource;
  showPlaybackTextFollow: boolean;
}): boolean {
  return settings.lipSyncTimeline === "asr" || settings.showPlaybackTextFollow;
}

/** n = 口を閉じた状態（無音・鼻音・促音） */
export type MouthShape = "n" | "a" | "i" | "u" | "e" | "o";

export const MOUTH_SHAPES: readonly MouthShape[] = [
  "n",
  "a",
  "i",
  "u",
  "e",
  "o",
];

/**
 * 口の動きの速さ。
 * holdMs は口の形を変えてから次に変えるまでの最短、flutter は 1 音ごとの細かい開閉をどれだけ付けるか。
 */
export type LipSyncSpeed = "slow" | "normal" | "fast" | "max";

export const LIP_SYNC_SPEED_PRESETS: Record<
  LipSyncSpeed,
  { holdMs: number; flutter: number; label: string }
> = {
  slow: { holdMs: 120, flutter: 0.1, label: "ゆっくり" },
  normal: { holdMs: 55, flutter: 0.4, label: "標準" },
  fast: { holdMs: 35, flutter: 0.7, label: "速い" },
  max: { holdMs: 0, flutter: 1, label: "最速" },
};

export type LipSyncBlink = "off" | "normal" | "often";

export const LIP_SYNC_BLINK_PRESETS: Record<
  LipSyncBlink,
  { minMs: number; maxMs: number; closedMs: number; label: string }
> = {
  off: { minMs: 0, maxMs: 0, closedMs: 0, label: "なし" },
  normal: { minMs: 2200, maxMs: 5400, closedMs: 110, label: "標準" },
  often: { minMs: 1200, maxMs: 2800, closedMs: 90, label: "多め" },
};

export function createVolumeEnvelope(audio: AudioBuffer): Float32Array {
  const frameSize = Math.max(
    1,
    Math.round(audio.sampleRate * ENVELOPE_SECONDS),
  );
  const levels = new Float32Array(Math.ceil(audio.length / frameSize));
  for (let channel = 0; channel < audio.numberOfChannels; channel++) {
    const samples = audio.getChannelData(channel);
    for (let frame = 0; frame < levels.length; frame++) {
      const start = frame * frameSize;
      const end = Math.min(start + frameSize, samples.length);
      let sum = 0;
      for (let i = start; i < end; i++) sum += samples[i] * samples[i];
      // ステレオは位相干渉を避けるためチャンネルごとに評価して最大を取る
      levels[frame] = Math.max(levels[frame], Math.sqrt(sum / (end - start)));
    }
  }
  return levels;
}

// ---------------------------------------------------------------------------
// かな → 母音
// ---------------------------------------------------------------------------

const VOWEL_ROWS: Record<Exclude<MouthShape, "n">, string> = {
  a: "あかさたなはまやらわがざだばぱぁゃゕゎ",
  i: "いきしちにひみりゐぎじぢびぴぃ",
  u: "うくすつぬふむゆるゔぐずづぶぷぅゅゔ",
  e: "えけせてねへめれゑげぜでべぺぇ",
  o: "おこそとのほもよろをごぞどぼぽぉょ",
};

const KANA_TO_VOWEL = new Map<string, MouthShape>();
for (const [vowel, row] of Object.entries(VOWEL_ROWS) as [
  MouthShape,
  string,
][]) {
  for (const char of row) KANA_TO_VOWEL.set(char, vowel);
}

const SMALL_KANA = new Set([..."ゃゅょぁぃぅぇぉゎゕゖ"]);

/** 全角カタカナをひらがなへ寄せる（母音判定用）。 */
function toHiragana(char: string): string {
  const code = char.codePointAt(0);
  if (code == undefined) return char;
  if (code >= 0x30a1 && code <= 0x30f6)
    return String.fromCodePoint(code - 0x60);
  if (char === "ー") return "ー";
  if (char === "ン") return "ん";
  if (char === "ッ") return "っ";
  return char;
}

/**
 * 1文字の母音を返す。母音を持たない文字（句読点・記号）は undefined。
 * ん と っ は口を閉じる "n" を返す。
 */
export function vowelOf(char: string): MouthShape | undefined {
  const kana = toHiragana(char);
  if (kana === "ん" || kana === "っ") return "n";
  return KANA_TO_VOWEL.get(kana);
}

export type MoraStep = {
  mora: string;
  /** 漢字など、文字から読みが分からなければ undefined。 */
  vowel: MouthShape | undefined;
  start: number;
  end: number;
};

/** 声に出さない文字。口を閉じる。 */
function isPause(char: string): boolean {
  return /[\p{P}\p{S}\p{Z}]/u.test(char);
}

/** 漢字 1 字の読みの長さは平均で 2 モーラ弱。 */
const KANJI_WEIGHT = 1.8;

/** 母音の時間配分に使う重み。小書きかなは前のモーラへ合成する。 */
const MORA_WEIGHTS: Record<string, number> = {
  っ: 0.5,
  ー: 0.6,
  ん: 0.9,
  "、": 0.8,
  "。": 0.8,
  "，": 0.8,
  "．": 0.8,
  " ": 0.4,
  "　": 0.4,
};

/**
 * セリフと音声長からモーラ単位のタイムラインを作る。
 *
 * ASRやアラインメント無しでも「あいうえお」を切り替えられるようにするための
 * 簡易配分。モーラ数を数えて発話時間を比例配分するだけなので、実際の発話と
 * 実際より早い・遅い所は出る。
 */
export function moraTimeline(
  text: string,
  durationSeconds: number,
): MoraStep[] {
  const chars = [...text].filter((char) => char.trim() !== "");
  const slots: { mora: string; vowel: MoraStep["vowel"]; weight: number }[] =
    [];

  for (const char of chars) {
    const kana = toHiragana(char);
    const last = slots[slots.length - 1];
    if (SMALL_KANA.has(kana)) {
      // きゃ のような拗音は前のモーラに畳み、母音は小書きかな側に合わせる
      if (last) {
        last.vowel = KANA_TO_VOWEL.get(kana) ?? last.vowel;
        last.weight += 0.35;
      }
      continue;
    }
    if (kana === "ー" && last) {
      // 長音符は直前の母音を伸ばす
      last.weight += MORA_WEIGHTS["ー"];
      continue;
    }
    const vowel = vowelOf(char);
    if (vowel == undefined) {
      slots.push({
        mora: char,
        vowel: isPause(char) ? "n" : undefined,
        weight:
          MORA_WEIGHTS[kana] ??
          (/\p{Script=Han}/u.test(char) ? KANJI_WEIGHT : 0.7),
      });
      continue;
    }
    slots.push({ mora: char, vowel, weight: MORA_WEIGHTS[kana] ?? 1 });
  }

  const totalWeight = slots.reduce((sum, slot) => sum + slot.weight, 0);
  if (slots.length === 0 || totalWeight <= 0 || durationSeconds <= 0) return [];

  const scale = durationSeconds / totalWeight;
  const steps: MoraStep[] = [];
  let cursor = 0;
  for (const slot of slots) {
    const start = cursor;
    cursor += slot.weight * scale;
    steps.push({
      mora: slot.mora,
      vowel: slot.vowel,
      start: Number(start.toFixed(4)),
      end: Number(cursor.toFixed(4)),
    });
  }
  return steps;
}

/**
 * ASR が返した文字ごとの時刻から、モーラ単位のタイムラインを作る。
 *
 * ASR は「いつ発話されたか」だけを提供し、母音は入力セリフ（既知）から取る。
 * 小書きかな・長音符は前のモーラへ畳み、終端は後ろの文字の時刻に合わせる。
 */
export function moraTimelineFromAnchors(
  anchors: readonly { char: string; start: number; end: number }[],
): MoraStep[] {
  const steps: MoraStep[] = [];
  for (const anchor of anchors) {
    const kana = toHiragana(anchor.char);
    const last = steps[steps.length - 1];
    if (SMALL_KANA.has(kana) && last) {
      last.vowel = KANA_TO_VOWEL.get(kana) ?? last.vowel;
      last.end = Math.max(last.end, anchor.end);
      continue;
    }
    if (kana === "ー" && last) {
      last.end = Math.max(last.end, anchor.end);
      continue;
    }
    steps.push({
      mora: anchor.char,
      vowel: vowelOf(anchor.char) ?? (isPause(anchor.char) ? "n" : undefined),
      start: Number(anchor.start.toFixed(4)),
      end: Number(anchor.end.toFixed(4)),
    });
  }
  return steps;
}

/** 指定時刻の母音を返す。範囲外・無音区間は undefined。 */
export function vowelAt(
  timeline: readonly MoraStep[],
  seconds: number,
): MouthShape | undefined {
  if (timeline.length === 0) return undefined;
  if (seconds < timeline[0].start) return undefined;
  const last = timeline[timeline.length - 1];
  if (seconds >= last.end) return undefined;
  // 線形探索で十分（モーラ数は多くても数百）
  for (const step of timeline) {
    if (seconds >= step.start && seconds < step.end) return step.vowel;
  }
  return undefined;
}
