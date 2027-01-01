/**
 * 着せ替えた立ち絵を、口と目の状態に合わせて描く。
 *
 * 全身を描くのは着せ替えが変わったときだけ。口と目は周りの小さな範囲を描き直し、一度描いた組み合わせは覚えておく。
 */
import {
  areaOf,
  boundsOf,
  clampRect,
  findLayer,
  renderTachie,
  unionRects,
  type Rect,
  type TachieDocument,
} from "./renderer";
import { resolveParts, shownPart } from "@/domain/tachie/parts";
import type {
  EyeParts,
  MouthParts,
  PartsOverride,
  Vowel,
} from "@/domain/tachie/parts";
import type { Checked } from "@/domain/tachie/tree";

export type MouthPose =
  /** 話していない。選んだ表情のまま。 */
  | { type: "rest" }
  /** 0 は閉じた口、1〜 は opens の何番目か。 */
  | { type: "open"; stage: number }
  | { type: "vowel"; vowel: Vowel };

/** 0 は開いた目、1〜 は途中の絵、最後は閉じた目。 */
export type EyePose = number;

type Context = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

export class TachiePuppet {
  readonly mouth: MouthParts | undefined;
  readonly eyes: EyeParts | undefined;
  private base: OffscreenCanvas | undefined;
  private region: Rect | undefined;
  private patches = new Map<string, OffscreenCanvas>();
  private drawn: { context: Context; key: string } | undefined;

  constructor(
    readonly document: TachieDocument,
    private checked: Checked,
    override?: PartsOverride,
  ) {
    const boundsAt = (path: string) => {
      const layer = findLayer(document.layers, path);
      return layer == undefined ? undefined : boundsOf(layer);
    };
    const parts = resolveParts(
      document.tree,
      checked,
      (path) => {
        const layer = findLayer(document.layers, path);
        return layer == undefined ? undefined : areaOf(layer);
      },
      override,
    );
    this.mouth = parts.mouth;
    this.eyes = parts.eyes;
    const moving = unionRects(
      [
        ...(this.mouth?.group ?? []),
        ...(this.eyes == undefined
          ? []
          : [this.eyes.open, ...this.eyes.mids, this.eyes.closed]),
      ].map(boundsAt),
    );
    if (moving != undefined) this.region = clampRect(moving, document);
  }

  /** 口の段階の数（閉じた口を除く）。 */
  get mouthStages(): number {
    return this.mouth?.opens.length ?? 0;
  }

  /** 目の段階の数（開いた目を除く）。 */
  get eyeStages(): number {
    return this.eyes == undefined ? 0 : this.eyes.mids.length + 1;
  }

  private mouthPath(pose: MouthPose): string | undefined {
    if (this.mouth == undefined || pose.type === "rest") return undefined;
    if (pose.type === "vowel")
      return (
        this.mouth.vowels?.[pose.vowel] ??
        this.mouth.opens.at(-1) ??
        this.mouth.closed
      );
    if (pose.stage <= 0) return this.mouth.closed;
    return this.mouth.opens[Math.min(pose.stage, this.mouth.opens.length) - 1];
  }

  private eyePath(pose: EyePose): string | undefined {
    if (this.eyes == undefined || pose <= 0) return undefined;
    return this.eyes.mids[pose - 1] ?? this.eyes.closed;
  }

  /** 顔の場所の手がかりになる口と目。動かせるものが見つからなくても、今表示しているものを返す。 */
  get facePaths(): { mouth: string[]; eyes: string[] } {
    const shown = (kind: "mouth" | "eyes") => {
      const path = shownPart(this.document.tree, this.checked, kind);
      return path == undefined ? [] : [path];
    };
    return {
      mouth:
        this.mouth == undefined
          ? shown("mouth")
          : [this.mouth.closed, ...this.mouth.opens],
      eyes:
        this.eyes == undefined
          ? shown("eyes")
          : [this.eyes.open, this.eyes.closed],
    };
  }

  private render(
    mouth: string | undefined,
    eye: string | undefined,
    rect?: Rect,
  ): OffscreenCanvas {
    const hidden = new Set<string>();
    const shown = new Set<string>();
    const show = (path: string) => {
      shown.add(path);
      // 別のフォルダ（「閉じ口」など）の中から選んだときは、そのフォルダに切り替える
      const { byPath, roots } = this.document.tree;
      for (let p = byPath.get(path)?.parent; p != undefined; p = p.parent) {
        if (this.checked.has(p.path)) continue;
        shown.add(p.path);
        if (p.kind !== "radio") continue;
        for (const other of p.parent?.children ?? roots)
          if (other !== p && other.kind === "radio") hidden.add(other.path);
      }
    };
    if (mouth != undefined) {
      for (const path of this.mouth?.group ?? []) hidden.add(path);
      show(mouth);
    }
    if (eye != undefined) {
      for (const path of this.eyes?.group ?? []) hidden.add(path);
      show(eye);
    }
    return renderTachie(
      this.document,
      (node) =>
        !node.isFlipVariant &&
        (shown.has(node.path) ||
          (!hidden.has(node.path) && this.checked.has(node.path))),
      rect,
    );
  }

  /** 動かしていない全身。 */
  get still(): OffscreenCanvas {
    this.base ??= this.render(undefined, undefined);
    return this.base;
  }

  /** context（文書と同じ大きさ）に描く。前と同じ状態なら何もしない。 */
  draw(context: Context, mouthPose: MouthPose, eyePose: EyePose): void {
    const mouth = this.mouthPath(mouthPose);
    const eye = this.eyePath(eyePose);
    const key = `${mouth ?? ""}\n${eye ?? ""}`;
    const isNew = this.drawn?.context !== context;
    if (!isNew && this.drawn?.key === key) return;
    if (isNew) {
      context.clearRect(0, 0, this.document.width, this.document.height);
      context.drawImage(this.still, 0, 0);
    }
    this.drawn = { context, key };
    const region = this.region;
    if (
      region == undefined ||
      (isNew && mouth == undefined && eye == undefined)
    )
      return;
    let patch = this.patches.get(key);
    if (patch == undefined) {
      patch = this.render(mouth, eye, region);
      this.patches.set(key, patch);
    }
    context.clearRect(region.x, region.y, region.width, region.height);
    context.drawImage(patch, region.x, region.y);
  }

  /** 次に描くときは全身から描き直す（描く先の大きさを変えて中身が消えたとき）。 */
  invalidate(): void {
    this.drawn = undefined;
  }
}
