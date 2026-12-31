/**
 * 立ち絵の口と目の動き。いつ、どの段階の絵を出すかだけを決める（絵は扱わない）。
 */
import {
  ENVELOPE_SECONDS,
  LIP_SYNC_BLINK_PRESETS,
  LIP_SYNC_SPEED_PRESETS,
  vowelAt,
  type LipSyncBlink,
  type LipSyncSpeed,
  type MoraStep,
} from "@/helpers/portraitLipSync";
import type { MouthPose } from "@/helpers/tachie/puppet";

/** 再生中の音声の、20ms ごとの音量と今の位置。 */
export type PlaybackLevels = { levels: ArrayLike<number>; seconds: number };

/** これより小さい音は無音とみなす。 */
const SILENCE = 0.008;
/** その行の大きめの声を 0dB として、口を閉じる大きさと全開にする大きさ。 */
const CLOSED_DB = -26;
const FULL_DB = -4;
/** 前後 120ms の山と谷を見る。 */
const NEIGHBOR_FRAMES = 6;

/** その行の大きめの声（上から 5% のところ）。行ごとの声の大きさの違いをならす。 */
export function referenceLevel(levels: ArrayLike<number>): number {
  const voiced = Array.from(levels).filter((level) => level > SILENCE);
  if (voiced.length === 0) return 1;
  voiced.sort((a, b) => a - b);
  return voiced[Math.floor((voiced.length - 1) * 0.95)];
}

/**
 * 口の開き具合（0〜1）。
 * 音量だけだと声を伸ばす間ずっと開いたままになるので、前後の山谷の中での位置を flutter の割合で混ぜる。
 */
export function mouthOpenness(
  levels: ArrayLike<number>,
  frame: number,
  reference: number,
  flutter: number,
): number {
  const level = levels[frame] ?? 0;
  if (level < SILENCE) return 0;
  const decibel = (value: number) =>
    20 * Math.log10(Math.max(value, 1e-6) / reference);
  const now = decibel(level);
  let high = now;
  let low = now;
  const end = Math.min(levels.length - 1, frame + NEIGHBOR_FRAMES);
  for (let i = Math.max(0, frame - NEIGHBOR_FRAMES); i <= end; i++) {
    const value = decibel(levels[i]);
    high = Math.max(high, value);
    low = Math.min(low, value);
  }
  low = Math.max(low, high - 12);
  const place = high - low > 2 ? Math.max(0, (now - low) / (high - low)) : 1;
  const loudness = Math.min(
    1,
    Math.max(0, (now - CLOSED_DB) / (FULL_DB - CLOSED_DB)),
  );
  return loudness * (1 - flutter + flutter * place);
}

/** 開き具合の段階しか無い口で、母音ごとにどこまで開けるか。 */
const VOWEL_OPENNESS = { a: 1, e: 0.75, o: 0.7, i: 0.5, u: 0.45 };

export class MouthMotion {
  private stage = 0;
  private changedAt = -Infinity;
  private pose: MouthPose = { type: "open", stage: 0 };
  private measured: ArrayLike<number> | undefined;
  private measuredLength = 0;
  private reference = 1;

  constructor(private speed: LipSyncSpeed) {}

  /**
   * @param stages 開いた口の段階の数
   * @param timeline セリフの母音の時刻
   * @param hasVowels 『あいうえお』の口があるか。無ければ、母音に合わせて開き具合を変える
   */
  update(
    playback: PlaybackLevels,
    stages: number,
    timeMs: number,
    timeline?: readonly MoraStep[],
    hasVowels = false,
  ): MouthPose {
    const { levels, seconds } = playback;
    // ストリーミング中は音量が後ろに足されていくので、長さも見る
    if (this.measured !== levels || this.measuredLength !== levels.length) {
      this.measured = levels;
      this.measuredLength = levels.length;
      this.reference = referenceLevel(levels);
    }
    const { holdMs, flutter } = LIP_SYNC_SPEED_PRESETS[this.speed];
    const frame = Math.floor(seconds / ENVELOPE_SECONDS);
    const vowel =
      timeline == undefined ? undefined : vowelAt(timeline, seconds);
    let openness = mouthOpenness(levels, frame, this.reference, flutter);
    if (vowel === "n") openness = 0;
    else if (vowel != undefined && !hasVowels && stages >= 3)
      openness *= VOWEL_OPENNESS[vowel];
    const target = openness * stages;
    let next = this.stage;
    // 境目で細かく行き来しないよう、半段より少し余計に動いたときだけ変える
    if (Math.abs(target - this.stage) > 0.6) next = Math.round(target);
    if (openness === 0) next = 0;
    // 段階の多い口は、短い間隔で途中の絵を通して動かす
    const smooth = stages >= 3;
    const step = smooth ? Math.ceil(stages / 2) : stages;
    next = Math.min(this.stage + step, Math.max(this.stage - step, next));
    next = Math.min(stages, Math.max(0, next));

    let pose: MouthPose = { type: "open", stage: next };
    // 漢字など読みの分からない所は、音量の段階のまま
    if (next > 0 && hasVowels && vowel != undefined && vowel !== "n")
      pose = { type: "vowel", vowel };
    const same =
      pose.type === this.pose.type &&
      (pose.type === "vowel"
        ? this.pose.type === "vowel" && pose.vowel === this.pose.vowel
        : this.pose.type === "open" && pose.stage === this.pose.stage);
    if (same) {
      this.stage = next;
      return this.pose;
    }
    if (timeMs - this.changedAt < (smooth ? holdMs / 2 : holdMs))
      return this.pose;
    this.stage = next;
    this.pose = pose;
    this.changedAt = timeMs;
    return pose;
  }
}

/** 目が途中の絵で止まる長さ。 */
const HALF_MS = 35;

/** 瞬き。0 は開いた目、段階が進むほど閉じ、最後が閉じた目。 */
export class BlinkMotion {
  private startAt: number;

  constructor(
    private frequency: LipSyncBlink,
    now: number,
    private random: () => number = Math.random,
  ) {
    this.startAt = now + this.interval();
  }

  private interval(): number {
    const { minMs, maxMs } = LIP_SYNC_BLINK_PRESETS[this.frequency];
    return maxMs <= 0 ? Infinity : minMs + this.random() * (maxMs - minMs);
  }

  /**
   * @param stages 途中の絵と閉じた目の数
   * @returns stage と、次に変わる時刻
   */
  update(timeMs: number, stages: number): { stage: number; nextAt: number } {
    if (stages <= 0) return { stage: 0, nextAt: Infinity };
    const { closedMs } = LIP_SYNC_BLINK_PRESETS[this.frequency];
    const halves = stages - 1;
    const total = halves * HALF_MS * 2 + closedMs;
    // 画面が止まっていた間の分をまとめて瞬きしない
    if (timeMs >= this.startAt + total) this.startAt = timeMs + this.interval();
    const elapsed = timeMs - this.startAt;
    if (elapsed < 0) return { stage: 0, nextAt: this.startAt };
    const closing = Math.floor(elapsed / HALF_MS);
    if (closing < halves)
      return {
        stage: closing + 1,
        nextAt: this.startAt + (closing + 1) * HALF_MS,
      };
    const closedUntil = halves * HALF_MS + closedMs;
    if (elapsed < closedUntil)
      return { stage: stages, nextAt: this.startAt + closedUntil };
    const opening = Math.floor((elapsed - closedUntil) / HALF_MS);
    return {
      stage: Math.max(0, halves - opening),
      nextAt: this.startAt + closedUntil + (opening + 1) * HALF_MS,
    };
  }
}
