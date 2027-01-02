/** 口と目を手で選ぶときに並べる、小さな見本の絵。 */
import { boundsOf, findLayer, renderTachie } from "./renderer";
import type { Rect, TachieDocument } from "./renderer";
import type { PartKind } from "@/domain/tachie/parts";
import {
  isShown,
  toggleNode,
  type Checked,
  type TachieNode,
} from "@/domain/tachie/tree";

const PICTURE_SIZE = 144;

const median = (values: number[]) =>
  values.sort((a, b) => a - b)[Math.floor(values.length / 2)];

/** 見本に写す四角。涙などで大きな候補が混ざっても寄りすぎないように、真ん中の値で決める。 */
export function partPictureFrame(
  document: TachieDocument,
  paths: readonly string[],
  kind: PartKind,
): Rect | undefined {
  const rects = paths
    .map((path) => {
      const layer = findLayer(document.layers, path);
      return layer && boundsOf(layer);
    })
    .filter((rect) => rect != undefined)
    .filter(({ width, height }) => width > 1 && height > 1);
  if (rects.length === 0) return undefined;
  const width = median(rects.map((rect) => rect.width));
  const height = median(rects.map((rect) => rect.height));
  const size = Math.max(
    16,
    Math.round(Math.max(width, height) * (kind === "mouth" ? 3 : 1.35)),
  );
  return {
    x: Math.round(median(rects.map((r) => r.x + r.width / 2)) - size / 2),
    y: Math.round(median(rects.map((r) => r.y + r.height / 2)) - size / 2),
    width: size,
    height: size,
  };
}

let sampleCanvas: HTMLCanvasElement | undefined;

/** いまの見た目のうち、口（目）だけを path に替えた絵の data URL。 */
export function partPicture(
  document: TachieDocument,
  checked: Checked,
  candidates: readonly TachieNode[],
  path: string,
  frame: Rect,
): string {
  const node = document.tree.byPath.get(path);
  const visible = new Set(
    node == undefined || isShown(node, checked)
      ? checked
      : toggleNode(document.tree, checked, path),
  );
  // 1 つだけ選ぶ形になっていない素材では、ほかの口（目）が重なったままになる
  for (const other of candidates)
    if (other.path !== path) visible.delete(other.path);
  if (sampleCanvas == undefined) {
    sampleCanvas = window.document.createElement("canvas");
    sampleCanvas.width = PICTURE_SIZE;
    sampleCanvas.height = PICTURE_SIZE;
  }
  const canvas = sampleCanvas;
  const context = canvas.getContext("2d");
  if (context == undefined) throw new Error("canvas が使えません");
  context.clearRect(0, 0, PICTURE_SIZE, PICTURE_SIZE);
  context.imageSmoothingQuality = "high";
  const rendered = renderTachie(
    document,
    (item) => !item.isFlipVariant && visible.has(item.path),
    frame,
  );
  context.drawImage(rendered, 0, 0, PICTURE_SIZE, PICTURE_SIZE);
  rendered.width = 0;
  rendered.height = 0;
  return canvas.toDataURL("image/png");
}
