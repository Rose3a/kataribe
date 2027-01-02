import { markRaw, reactive, ref } from "vue";
import { IRODORI_MAX_AUTO_RETAKE_COUNT } from "@/domain/irodori";
import type { AudioKey } from "@/type/preload";

const MAX_SEED_VALUE = 2147483647;
const MAX_TAKE_BLOB_BYTES = 128 * 1024 * 1024;
const takeBlobLru = new Map<string, { audioKey: AudioKey; takeId: string; size: number }>();
let takeBlobTotalBytes = 0;

function trackTakeBlob(audioKey: AudioKey, take: AudioTake): void {
  const key = `${audioKey}\0${take.id}`;
  const prev = takeBlobLru.get(key);
  if (prev != undefined) {
    takeBlobLru.delete(key);
    takeBlobTotalBytes -= prev.size;
  }
  const size = take.blob.size;
  takeBlobLru.set(key, { audioKey, takeId: take.id, size });
  takeBlobTotalBytes += size;
  for (const [oldKey, entry] of takeBlobLru) {
    if (takeBlobTotalBytes <= MAX_TAKE_BLOB_BYTES) break;
    if (oldKey === key) continue;
    const grp = audioTakeGroups[entry.audioKey];
    if (grp != undefined && grp.selectedTakeId === entry.takeId) continue;
    takeBlobLru.delete(oldKey);
    takeBlobTotalBytes -= entry.size;
    if (grp != undefined) {
      grp.takes = grp.takes.filter((t) => t.id !== entry.takeId);
    }
  }
}

function untrackTakeGroup(audioKey: AudioKey): void {
  for (const [key, entry] of takeBlobLru) {
    if (entry.audioKey === audioKey) {
      takeBlobLru.delete(key);
      takeBlobTotalBytes -= entry.size;
    }
  }
}

export type AudioTake = {
  /** テイク識別子（キャッシュ ID と同じ）。 */
  id: string;
  /** このテイクの確定シード値（採用時に行の seed に書き戻して再現性を保つ）。 */
  seed: number;
  /** 合成済み WAV Blob。 */
  blob: Blob;
  /** このテイクの音声キャッシュ ID（続き生成の contextId と一致する）。 */
  cacheId: string;
  /** 生成時に参照した直前行の contextId（続き生成の整合性チェックに使う）。 */
  contextId?: string;
  /** WAV から求めた音声長（秒）。 */
  durationSec?: number;
};

export type AudioLineTakeGroup = {
  /** シード以外の全合成条件から計算したキー。設定や文が変わると切り替わる。 */
  conditionKey: string;
  /** 生成時に参照した直前行の contextId。 */
  contextId?: string;
  /** 生成済みテイク一覧（最大 IRODORI_MAX_AUTO_RETAKE_COUNT 件）。 */
  takes: AudioTake[];
  /** 現在採用中のテイク ID（★）。続き生成・連続再生・書き出しは常にこれをベースにする。 */
  selectedTakeId: string;
  /** 裏リテイク生成中か。 */
  generatingRetakes: boolean;
  /** 進行中の目標テイク数（スピナー表示用）。 */
  targetCount: number;
};

/**
 * セリフ行ごとの複数テイク状態。
 * 各行の AudioCell 下段テイクバーがリアクティブに参照する。
 */
export const audioTakeGroups = reactive<Record<string, AudioLineTakeGroup>>({});

/** 現在試聴再生中のテイク（▶ 停止トグルとハイライトに使う）。 */
export const playingTakeState = ref<
  { audioKey: AudioKey; takeId: string } | undefined
>(undefined);

/**
 * 各行の採用済み音声 ID（lastAudioIds）が変わるたびに増えるバージョン。
 * 続き生成で後続行の「前の行が変更された」状態をリアクティブに再評価するために使う。
 */
export const lineAudioContextVersion = ref(0);

export function bumpLineAudioContextVersion(): void {
  lineAudioContextVersion.value++;
}

/** 31-bit 正整数のランダムシードを返す（ランダム設定時でも採用テイクをシード固定で再現可能にする）。 */
export function randomIrodoriSeed(): number {
  if (
    typeof crypto !== "undefined" &&
    typeof crypto.getRandomValues === "function"
  ) {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    const val = buf[0] & MAX_SEED_VALUE;
    return val === 0 ? 1 : val;
  }
  return Math.max(1, Math.floor(Math.random() * MAX_SEED_VALUE));
}

/**
 * 基準シードから重複しない次のリテイク用シードを決める。
 * 固定シードなら +1, +2, ... と決定論的にずらす。
 */
export function pickNextRetakeSeed(
  baseSeed: number,
  existingSeeds: ReadonlySet<number>,
): number {
  const normalizedBase =
    Number.isFinite(baseSeed) && baseSeed >= 0
      ? Math.trunc(baseSeed) % (MAX_SEED_VALUE + 1)
      : 1;
  for (let offset = 1; offset <= existingSeeds.size + 16; offset++) {
    const candidate = (normalizedBase + offset) % (MAX_SEED_VALUE + 1);
    if (!existingSeeds.has(candidate)) {
      return candidate;
    }
  }
  let fallback = randomIrodoriSeed();
  while (existingSeeds.has(fallback)) {
    fallback = (fallback + 1) % (MAX_SEED_VALUE + 1);
  }
  return fallback;
}

/** WAV バイナリから再生時間（秒）を軽量に求める。失敗時は undefined。 */
export async function readWavDurationSec(
  blob: Blob,
): Promise<number | undefined> {
  try {
    const headerSlice = blob.slice(0, 4096);
    const buf = await headerSlice.arrayBuffer();
    if (buf.byteLength < 44) return undefined;
    const view = new DataView(buf);
    // "RIFF" & "WAVE"
    if (view.getUint32(0, false) !== 0x52494646) return undefined;
    if (view.getUint32(8, false) !== 0x57415645) return undefined;

    let offset = 12;
    let byteRate = 0;
    let dataSize = 0;
    while (offset + 8 <= buf.byteLength) {
      const chunkId = view.getUint32(offset, false);
      const chunkSize = view.getUint32(offset + 4, true);
      if (chunkId === 0x666d7420 && offset + 20 <= buf.byteLength) {
        // "fmt "
        byteRate = view.getUint32(offset + 16, true);
      } else if (chunkId === 0x64617461) {
        // "data"
        dataSize = Math.min(chunkSize, Math.max(0, blob.size - (offset + 8)));
        break;
      }
      offset += 8 + chunkSize + (chunkSize % 2);
    }
    if (byteRate <= 0 || dataSize <= 0) return undefined;
    return dataSize / byteRate;
  } catch {
    return undefined;
  }
}

/**
 * メイン生成（通常再生・連続再生・ストリーミング再生）で得られたテイクを記録し、採用（★）にする。
 * 同じ conditionKey のテイク群がすでにある場合は既存テイクを保持したまま採用を切り替える。
 */
export function recordPrimaryTake(
  audioKey: AudioKey,
  conditionKey: string,
  take: AudioTake,
): AudioLineTakeGroup {
  take = { ...take, blob: markRaw(take.blob) };
  const existing = audioTakeGroups[audioKey];
  if (existing != undefined && existing.conditionKey === conditionKey) {
    const match = existing.takes.find(
      (t) => t.id === take.id || t.seed === take.seed,
    );
    if (match != undefined) {
      match.blob = take.blob;
      match.cacheId = take.cacheId;
      match.contextId = take.contextId;
      if (take.durationSec != undefined) match.durationSec = take.durationSec;
      existing.selectedTakeId = match.id;
      trackTakeBlob(audioKey, match);
      return existing;
    }
    if (existing.takes.length < IRODORI_MAX_AUTO_RETAKE_COUNT) {
      existing.takes.push(take);
      existing.selectedTakeId = take.id;
      trackTakeBlob(audioKey, take);
      return existing;
    }
    // すでに上限件数に達しており新しいシードが来た場合は先頭を入れ替える
    existing.takes[0] = take;
    existing.selectedTakeId = take.id;
    trackTakeBlob(audioKey, take);
    return existing;
  }

  untrackTakeGroup(audioKey);
  const group: AudioLineTakeGroup = {
    conditionKey,
    contextId: take.contextId,
    takes: [take],
    selectedTakeId: take.id,
    generatingRetakes: false,
    targetCount: 1,
  };
  audioTakeGroups[audioKey] = group;
  trackTakeBlob(audioKey, take);
  return group;
}

/**
 * 裏リテイク（別シード）をテイク群に追加する。
 * conditionKey が一致しない場合（生成中に文や設定が変わった場合）は破棄する。
 * 採用テイク（selectedTakeId）は変更しない。
 */
export function recordRetake(
  audioKey: AudioKey,
  conditionKey: string,
  take: AudioTake,
): boolean {
  take = { ...take, blob: markRaw(take.blob) };
  const group = audioTakeGroups[audioKey];
  if (group == undefined || group.conditionKey !== conditionKey) return false;
  if (group.takes.length >= IRODORI_MAX_AUTO_RETAKE_COUNT) return false;
  if (group.takes.some((t) => t.id === take.id || t.seed === take.seed)) {
    return false;
  }
  group.takes.push(take);
  trackTakeBlob(audioKey, take);
  return true;
}

/** 指定テイクを採用（★）に切り替える。 */
export function selectTake(
  audioKey: AudioKey,
  takeId: string,
): AudioTake | undefined {
  const group = audioTakeGroups[audioKey];
  if (group == undefined) return undefined;
  const target = group.takes.find((t) => t.id === takeId);
  if (target == undefined) return undefined;
  group.selectedTakeId = target.id;
  return target;
}

/** 指定行の採用テイクを返す。 */
export function getSelectedTake(audioKey: AudioKey): AudioTake | undefined {
  const group = audioTakeGroups[audioKey];
  if (group == undefined) return undefined;
  return (
    group.takes.find((t) => t.id === group.selectedTakeId) ?? group.takes[0]
  );
}

/** 裏リテイクの生成中状態を更新する。 */
export function setGeneratingRetakes(
  audioKey: AudioKey,
  generating: boolean,
  targetCount?: number,
): void {
  const group = audioTakeGroups[audioKey];
  if (group == undefined) return;
  group.generatingRetakes = generating;
  if (targetCount != undefined) {
    group.targetCount = targetCount;
  }
}

/** 1 行分のテイク状態を削除する（行削除時など）。 */
export function removeAudioTakes(audioKey: AudioKey): void {
  untrackTakeGroup(audioKey);
  delete audioTakeGroups[audioKey];
  if (playingTakeState.value?.audioKey === audioKey) {
    playingTakeState.value = undefined;
  }
}

/** 全行のテイク状態を消去する（キャッシュ全消去・モデル切替時など）。 */
export function clearAudioTakes(): void {
  takeBlobLru.clear();
  takeBlobTotalBytes = 0;
  for (const key of Object.keys(audioTakeGroups)) {
    delete audioTakeGroups[key];
  }
  playingTakeState.value = undefined;
  bumpLineAudioContextVersion();
}

/**
 * 続き生成で直前行を参照して作られたテイク群が、現在の直前行（採用テイク）と
 * ずれているかを判定する。
 */
export function isTakeGroupStaleForContext(
  group: AudioLineTakeGroup | undefined,
  currentPrevContextId: string | undefined,
): boolean {
  if (group == undefined) return false;
  if (group.contextId == undefined) return false;
  return group.contextId !== currentPrevContextId;
}
