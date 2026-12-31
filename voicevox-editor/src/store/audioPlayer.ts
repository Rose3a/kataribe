/**
 * HTMLAudioElement周りの音声再生・停止などを担当する。
 */
import { shallowRef } from "vue";
import { createPartialStore } from "./vuex";
import type { AudioPlayerStoreState, AudioPlayerStoreTypes } from "./type";
import type { PlaybackLevels } from "@/domain/tachie/motion";
import { createVolumeEnvelope } from "@/helpers/portraitLipSync";
import type { AudioKey } from "@/type/preload";
import { showAlertDialog } from "@/components/Dialog/Dialog";

// ユニットテストが落ちるのを回避するための遅延読み込み
const getAudioElement = (() => {
  let audioElement: HTMLAudioElement | undefined = undefined;
  return () => {
    if (audioElement == undefined) {
      audioElement = new Audio();
    }
    return audioElement;
  };
})();

// ストリーミング再生中の音声（WebAudio）。STOP_AUDIO で止められるようにしておく。
let activeAudioStream: { stop: () => void } | undefined;
export function setActiveAudioStream(
  stream: { stop: () => void } | undefined,
  onlyIfCurrent?: { stop: () => void },
) {
  if (onlyIfCurrent != undefined && activeAudioStream !== onlyIfCurrent) return;
  activeAudioStream = stream;
}

// 生成しながら鳴らすときは後から決まるので、watch できるようにする
const playbackBlob = shallowRef<Blob>();
/** いま鳴っている音声。生成しながら鳴らしていて、まだ全体が揃っていなければ undefined。 */
export function getPlaybackBlob(): Blob | undefined {
  return playbackBlob.value;
}

let volumeEnvelope: Float32Array | undefined;
let envelopeVersion = 0;
let audioDurationSeconds = 0;

// 連続再生（WebAudio の時刻予約）で鳴っている行の時計。audio 要素の代わりに、
// 再生位置（アクセント句の強調）と口パクの音量に使う。
let scheduledClock: { now: () => number; startAt: number } | undefined;

function scheduledSeconds(): number | undefined {
  if (scheduledClock == undefined) return undefined;
  return Math.max(0, scheduledClock.now() - scheduledClock.startAt);
}

/** 連続再生で次の行が鳴り始めた。startAt は行の頭に当たる now() の時刻。 */
export function startScheduledPlayback(params: {
  blob: Blob;
  buffer: AudioBuffer;
  now: () => number;
  startAt: number;
}) {
  envelopeVersion++;
  playbackBlob.value = params.blob;
  volumeEnvelope = createVolumeEnvelope(params.buffer);
  audioDurationSeconds = params.buffer.duration;
  scheduledClock = { now: params.now, startAt: params.startAt };
}

export function endScheduledPlayback() {
  scheduledClock = undefined;
}

// 生成しながら鳴らしている音声の音量と位置。
let streamLevels: (() => PlaybackLevels | undefined) | undefined;
let streamSeconds = 0;

/** 生成しながらの再生が始まった。前に鳴らした音声の長さや時刻を使い回さない。 */
export function startStreamPlayback(source: () => PlaybackLevels | undefined) {
  envelopeVersion++;
  playbackBlob.value = undefined;
  volumeEnvelope = undefined;
  audioDurationSeconds = 0;
  streamSeconds = 0;
  streamLevels = source;
}

/** 生成しながら鳴らしている音声の全体が揃った。 */
export function completeStreamPlayback(params: {
  blob: Blob;
  seconds: number;
}) {
  if (streamLevels == undefined) return;
  audioDurationSeconds = params.seconds;
  playbackBlob.value = params.blob;
}

export function endStreamPlayback() {
  streamLevels = undefined;
}

/** 生成しながら鳴らしている音声の再生位置。途切れている間は、最後の位置で待つ。 */
function streamPosition(): number | undefined {
  if (streamLevels == undefined) return undefined;
  streamSeconds = streamLevels()?.seconds ?? streamSeconds;
  return streamSeconds;
}

/** いま鳴っている音声の音量と位置。鳴っていなければ undefined。 */
export function getPlaybackLevels(): PlaybackLevels | undefined {
  if (streamLevels != undefined) return streamLevels();
  if (volumeEnvelope == undefined) return undefined;
  const scheduled = scheduledSeconds();
  if (scheduled != undefined)
    return { levels: volumeEnvelope, seconds: scheduled };
  const audio = getAudioElement();
  if (audio.paused || audio.ended || audio.readyState < 3) return undefined;
  return { levels: volumeEnvelope, seconds: audio.currentTime };
}

/** 直近に読み込んだ音声の長さ(秒)。口パクの母音タイムライン配分に使う。 */
export function getAudioDurationSeconds(): number {
  return audioDurationSeconds;
}

async function prepareVolumeEnvelope(blob: Blob) {
  const version = ++envelopeVersion;
  volumeEnvelope = undefined;
  audioDurationSeconds = 0;
  if (!window.AudioContext) return;
  let context: AudioContext | undefined;
  try {
    context = new AudioContext();
    const audio = await context.decodeAudioData(await blob.arrayBuffer());
    if (version === envelopeVersion) {
      volumeEnvelope = createVolumeEnvelope(audio);
      audioDurationSeconds = audio.duration;
    }
  } catch {
    // Unsupported audio can still play normally; leave the portrait closed.
  } finally {
    await context?.close().catch(() => undefined);
  }
}

export const audioPlayerStoreState: AudioPlayerStoreState = {
  nowPlayingAudioKey: undefined,
};

export const audioPlayerStore = createPartialStore<AudioPlayerStoreTypes>({
  ACTIVE_AUDIO_ELEM_CURRENT_TIME_GETTER: {
    getter: (state) => {
      return () =>
        state._activeAudioKey != undefined
          ? (streamPosition() ??
            scheduledSeconds() ??
            getAudioElement().currentTime)
          : undefined;
    },
  },

  NOW_PLAYING: {
    getter(state, getters) {
      const activeAudioKey = getters.ACTIVE_AUDIO_KEY;
      return (
        activeAudioKey != undefined &&
        activeAudioKey === state.nowPlayingAudioKey
      );
    },
  },

  SET_AUDIO_NOW_PLAYING: {
    mutation(
      state,
      { audioKey, nowPlaying }: { audioKey: AudioKey; nowPlaying: boolean },
    ) {
      state.nowPlayingAudioKey = nowPlaying ? audioKey : undefined;
    },
  },

  SET_AUDIO_SOURCE: {
    mutation(_, { audioBlob }: { audioBlob: Blob }) {
      playbackBlob.value = audioBlob;
      scheduledClock = undefined;
      getAudioElement().src = URL.createObjectURL(audioBlob);
      void prepareVolumeEnvelope(audioBlob);
    },
  },

  PLAY_AUDIO_PLAYER: {
    async action(
      { state, mutations },
      { offset, audioKey }: { offset?: number; audioKey?: AudioKey },
    ) {
      const audioElement = getAudioElement();

      if (offset != undefined) {
        audioElement.currentTime = offset;
      }

      // 一部ブラウザではsetSinkIdが実装されていないので、その環境では無視する
      if (audioElement.setSinkId) {
        audioElement
          .setSinkId(state.savingSetting.audioOutputDevice)
          .catch((err: unknown) => {
            const stop = () => {
              audioElement.pause();
              audioElement.removeEventListener("canplay", stop);
            };
            audioElement.addEventListener("canplay", stop);
            void showAlertDialog({
              title: "エラー",
              message: "再生デバイスが見つかりません",
            });
            throw err;
          });
      }

      // 再生終了時にresolveされるPromiseを返す
      const played = async () => {
        if (audioKey) {
          mutations.SET_AUDIO_NOW_PLAYING({ audioKey, nowPlaying: true });
        }
      };
      audioElement.addEventListener("play", played);

      let paused: () => void;
      const audioPlayPromise = new Promise<boolean>((resolve) => {
        paused = () => {
          resolve(audioElement.ended);
        };
        audioElement.addEventListener("pause", paused);
      }).finally(async () => {
        audioElement.removeEventListener("play", played);
        audioElement.removeEventListener("pause", paused);
        if (audioKey) {
          mutations.SET_AUDIO_NOW_PLAYING({ audioKey, nowPlaying: false });
        }
      });

      void audioElement.play();

      return audioPlayPromise;
    },
  },

  STOP_AUDIO: {
    // 停止中でも呼び出して問題ない
    action() {
      // PLAY_ でonpause時の処理が設定されているため、pauseするだけで良い
      getAudioElement().pause();
      activeAudioStream?.stop();
    },
  },
});
