import type { PlaybackLevels } from "@/domain/tachie/motion";
import { ENVELOPE_SECONDS } from "@/helpers/portraitLipSync";

/**
 * 届いた PCM（16bit モノラル）を、届いた順に途切れなくつないで再生する。
 *
 * 生成が終わるのを待たずに鳴らすためのもので、WebAudio の時刻予約で
 * チャンクをつなぐ。最初のチャンクだけ少し先に予約して、後続が届くまでの
 * 揺れを吸収する。
 */
const START_DELAY_SECONDS = 0.04;

export class PcmStreamPlayer {
  private context: AudioContext | undefined;
  private nextTime = 0;
  private lastSource: AudioBufferSourceNode | undefined;
  private finished = false;
  private stopped = false;
  private resolveEnded!: (completed: boolean) => void;
  /** 全チャンクを鳴らし終えたら true、止められたら false で解決する。 */
  readonly ended = new Promise<boolean>((resolve) => {
    this.resolveEnded = resolve;
  });
  /** 再生が始まった（最初のチャンクを予約した）時刻。performance.now() 基準。 */
  startedAt: number | undefined;
  /** 届いた音声の長さ（秒）。 */
  get duration(): number {
    const last = this.chunks.at(-1);
    return last == undefined ? 0 : last.offset + last.duration;
  }

  /** 届いた音声の 20ms ごとの音量（口パク用）。 */
  private readonly levels: number[] = [];
  private pendingSquares = 0;
  private pendingSamples = 0;
  /** チャンクを鳴らし始める時刻と、音声の中での位置。間に合わずに空いた分を除いて数える。 */
  private readonly chunks: { at: number; offset: number; duration: number }[] =
    [];

  constructor(private readonly sinkId?: string) {}

  async push(samples: Int16Array, sampleRate: number): Promise<void> {
    if (this.stopped || samples.length === 0) return;
    if (this.context == undefined) {
      this.context = new AudioContext({ sampleRate });
      if (this.sinkId != undefined && this.context.setSinkId != undefined) {
        await this.context.setSinkId(this.sinkId).catch(() => undefined);
      }
      this.nextTime = this.context.currentTime + START_DELAY_SECONDS;
      this.startedAt = performance.now();
    }
    const context = this.context;
    const buffer = context.createBuffer(1, samples.length, sampleRate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    // 後続が間に合わなかったら（underrun）、いま鳴らせる時刻から続ける。
    const at = Math.max(this.nextTime, context.currentTime);
    source.start(at);
    this.measure(channel, sampleRate);
    const last = this.chunks.at(-1);
    this.chunks.push({
      at,
      offset: last == undefined ? 0 : last.offset + last.duration,
      duration: buffer.duration,
    });
    this.nextTime = at + buffer.duration;
    this.lastSource = source;
    source.onended = () => {
      if (this.finished && this.lastSource === source) this.close(true);
    };
  }

  private measure(samples: Float32Array, sampleRate: number): void {
    const size = Math.max(1, Math.round(sampleRate * ENVELOPE_SECONDS));
    for (const sample of samples) {
      this.pendingSquares += sample * sample;
      if (++this.pendingSamples < size) continue;
      this.levels.push(Math.sqrt(this.pendingSquares / size));
      this.pendingSquares = 0;
      this.pendingSamples = 0;
    }
  }

  /** いま鳴っている所の音量。次のチャンクを待って途切れている間は undefined。 */
  playbackLevels(): PlaybackLevels | undefined {
    const now = this.context?.currentTime;
    if (now == undefined) return undefined;
    const chunk = this.chunks.findLast((item) => item.at <= now);
    if (chunk == undefined || now >= chunk.at + chunk.duration)
      return undefined;
    return { levels: this.levels, seconds: chunk.offset + now - chunk.at };
  }

  /** これ以上チャンクは来ない。残りを鳴らし終えたら ended が解決する。 */
  finish(): void {
    this.finished = true;
    if (this.lastSource == undefined) this.close(true);
  }

  stop(): void {
    if (this.stopped) return;
    this.stopped = true;
    this.close(false);
  }

  private close(completed: boolean): void {
    this.stopped = true;
    const context = this.context;
    this.context = undefined;
    void context?.close().catch(() => undefined);
    this.resolveEnded(completed);
  }
}
