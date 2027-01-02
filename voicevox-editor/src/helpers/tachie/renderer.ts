/**
 * 立ち絵のレイヤーを重ねて描く。
 *
 * 範囲（rect）を決めて描けるので、口や目だけを描き直すときは、その周りだけの小さな計算で済む。
 */
import { blendPixels, CANVAS_BLEND, isPixelBlend } from "./blend";
import type { TachieNode, TachieTree } from "@/domain/tachie/tree";

export type Rect = { x: number; y: number; width: number; height: number };

type LayerMask = {
  /** 不透明度をマスクの濃さにした絵。 */
  image: OffscreenCanvas | undefined;
  left: number;
  top: number;
  /** 絵の外側を見せるか。 */
  showOutside: boolean;
};

export type RenderLayer = {
  node: TachieNode;
  /** 画面に出す大きさに縮めた絵。フォルダには無い。 */
  image?: OffscreenCanvas;
  /** 読み込み時に計算した不透明画素の面積。 */
  area?: number;
  left: number;
  top: number;
  opacity: number;
  /** PSD の描画モード。"replace" は、その範囲を消してから描く（差分画像用）。 */
  blend: string;
  /** すぐ下のレイヤーの形で切り抜く。 */
  clipping: boolean;
  mask?: LayerMask;
  children: RenderLayer[];
};

export type TachieDocument = {
  tree: TachieTree;
  layers: RenderLayer[];
  width: number;
  height: number;
};

export type Visible = (node: TachieNode) => boolean;

function newContext(rect: Rect): OffscreenCanvasRenderingContext2D {
  const context = new OffscreenCanvas(rect.width, rect.height).getContext(
    "2d",
    {
      willReadFrequently: false,
    },
  );
  if (context == undefined) throw new Error("canvas が使えません");
  return context;
}

function overlaps(layer: RenderLayer, rect: Rect): boolean {
  if (layer.image == undefined) return true;
  return (
    layer.left < rect.x + rect.width &&
    layer.top < rect.y + rect.height &&
    layer.left + layer.image.width > rect.x &&
    layer.top + layer.image.height > rect.y
  );
}

function put(
  target: OffscreenCanvasRenderingContext2D,
  image: OffscreenCanvas,
  blend: string,
  opacity: number,
): void {
  if (isPixelBlend(blend)) {
    const { width, height } = target.canvas;
    const sourceContext = image.getContext("2d");
    if (sourceContext == undefined) return;
    const below = target.getImageData(0, 0, width, height);
    const above = sourceContext.getImageData(0, 0, width, height);
    blendPixels(below.data, above.data, blend, opacity);
    target.putImageData(below, 0, 0);
    return;
  }
  target.globalCompositeOperation = CANVAS_BLEND[blend] ?? "source-over";
  target.globalAlpha = opacity;
  target.drawImage(image, 0, 0);
  target.globalCompositeOperation = "source-over";
  target.globalAlpha = 1;
}

function releaseCanvas(canvas: OffscreenCanvas | undefined): void {
  if (canvas != undefined) {
    canvas.width = 0;
    canvas.height = 0;
  }
}

function intersectRect(a: Rect, b: Rect): Rect | undefined {
  const x = Math.max(a.x, b.x);
  const y = Math.max(a.y, b.y);
  const right = Math.min(a.x + a.width, b.x + b.width);
  const bottom = Math.min(a.y + a.height, b.y + b.height);
  return right > x && bottom > y
    ? { x, y, width: right - x, height: bottom - y }
    : undefined;
}

function applyMask(
  context: OffscreenCanvasRenderingContext2D,
  mask: LayerMask,
  rect: Rect,
): void {
  const { image, left, top, showOutside } = mask;
  if (image == undefined) {
    if (!showOutside) context.clearRect(0, 0, rect.width, rect.height);
    return;
  }
  const shape = newContext(rect);
  if (showOutside) {
    shape.fillRect(0, 0, rect.width, rect.height);
    shape.clearRect(left - rect.x, top - rect.y, image.width, image.height);
  }
  shape.drawImage(image, left - rect.x, top - rect.y);
  context.globalCompositeOperation = "destination-in";
  context.drawImage(shape.canvas, 0, 0);
  context.globalCompositeOperation = "source-over";
  releaseCanvas(shape.canvas);
}

/** 1 枚（かフォルダ）の中身だけを、範囲の大きさの絵にする。描画モードと不透明度はまだ掛けない。 */
function content(
  layer: RenderLayer,
  rect: Rect,
  visible: Visible,
): OffscreenCanvas {
  const context = newContext(rect);
  if (layer.image != undefined)
    context.drawImage(layer.image, layer.left - rect.x, layer.top - rect.y);
  else drawLayers(context, layer.children, rect, visible);
  if (layer.mask != undefined) applyMask(context, layer.mask, rect);
  return context.canvas;
}

function drawLayers(
  target: OffscreenCanvasRenderingContext2D,
  layers: readonly RenderLayer[],
  rect: Rect,
  visible: Visible,
): void {
  for (let i = 0; i < layers.length; i++) {
    const layer = layers[i];
    const clipped: RenderLayer[] = [];
    while (i + 1 < layers.length && layers[i + 1].clipping)
      clipped.push(layers[++i]);
    if (!visible(layer.node)) continue; // 切り抜きの元が隠れていれば、上に載るものも出ない
    const over = clipped.filter(
      (item) => visible(item.node) && overlaps(item, rect),
    );
    if (!overlaps(layer, rect)) continue;
    const plain = over.length === 0 && layer.mask == undefined;
    if (layer.image != undefined && plain) {
      const x = layer.left - rect.x;
      const y = layer.top - rect.y;
      if (layer.blend === "replace") {
        target.clearRect(x, y, layer.image.width, layer.image.height);
        target.drawImage(layer.image, x, y);
        continue;
      }
      if (!isPixelBlend(layer.blend)) {
        target.globalCompositeOperation =
          CANVAS_BLEND[layer.blend] ?? "source-over";
        target.globalAlpha = layer.opacity;
        target.drawImage(layer.image, x, y);
        target.globalCompositeOperation = "source-over";
        target.globalAlpha = 1;
        continue;
      }
    }
    if (
      layer.image == undefined &&
      plain &&
      layer.blend === "pass through" &&
      layer.opacity === 1
    ) {
      drawLayers(target, layer.children, rect, visible);
      continue;
    }
    const subRect =
      layer.image != undefined && !isPixelBlend(layer.blend)
        ? intersectRect(rect, {
            x: layer.left,
            y: layer.top,
            width: layer.image.width,
            height: layer.image.height,
          })
        : rect;
    if (subRect == undefined) continue;
    const base = content(layer, subRect, visible);
    if (over.length > 0) {
      const shape = new OffscreenCanvas(subRect.width, subRect.height);
      shape.getContext("2d")?.drawImage(base, 0, 0);
      const baseContext = base.getContext("2d");
      if (baseContext == undefined) {
        releaseCanvas(shape);
        releaseCanvas(base);
        continue;
      }
      for (const item of over) {
        const image = content(item, subRect, visible);
        const imageContext = image.getContext("2d");
        if (imageContext == undefined) {
          releaseCanvas(image);
          continue;
        }
        imageContext.globalCompositeOperation = "destination-in";
        imageContext.drawImage(shape, 0, 0);
        imageContext.globalCompositeOperation = "source-over";
        put(baseContext, image, item.blend, item.opacity);
        releaseCanvas(image);
      }
      releaseCanvas(shape);
    }
    if (subRect === rect) {
      put(target, base, layer.blend, layer.opacity);
    } else {
      target.globalCompositeOperation =
        CANVAS_BLEND[layer.blend] ?? "source-over";
      target.globalAlpha = layer.opacity;
      target.drawImage(base, subRect.x - rect.x, subRect.y - rect.y);
      target.globalCompositeOperation = "source-over";
      target.globalAlpha = 1;
    }
    releaseCanvas(base);
  }
}

/** 範囲を描いた絵を返す。 */
export function renderTachie(
  document: TachieDocument,
  visible: Visible,
  rect: Rect = { x: 0, y: 0, width: document.width, height: document.height },
): OffscreenCanvas {
  const context = newContext(rect);
  drawLayers(context, document.layers, rect, visible);
  return context.canvas;
}

export function findLayer(
  layers: readonly RenderLayer[],
  path: string,
): RenderLayer | undefined {
  for (const layer of layers) {
    if (layer.node.path === path) return layer;
    if (path.startsWith(`${layer.node.path}/`))
      return findLayer(layer.children, path);
  }
  return undefined;
}

/** レイヤー（フォルダなら中身全部）の絵がある範囲。 */
export function boundsOf(layer: RenderLayer): Rect | undefined {
  if (layer.image != undefined)
    return {
      x: layer.left,
      y: layer.top,
      width: layer.image.width,
      height: layer.image.height,
    };
  return unionRects(layer.children.map(boundsOf));
}

const areas = new WeakMap<RenderLayer, number>();
/** 絵のある部分の面積（半透明は薄さの分だけ数える）。 */
export function areaOf(layer: RenderLayer): number {
  const known = areas.get(layer);
  if (known != undefined) return known;
  let area = 0;
  if (layer.area != undefined) {
    area = layer.area;
  } else {
    const { image } = layer;
    const context = image?.getContext("2d");
    if (image != undefined && context != undefined) {
      const { data } = context.getImageData(0, 0, image.width, image.height);
      for (let i = 3; i < data.length; i += 4) area += data[i];
      area /= 255;
    }
  }
  for (const child of layer.children) area += areaOf(child);
  areas.set(layer, area);
  return area;
}

export function unionRects(
  rects: readonly (Rect | undefined)[],
): Rect | undefined {
  let result: Rect | undefined;
  for (const rect of rects) {
    if (rect == undefined) continue;
    if (result == undefined) {
      result = rect;
      continue;
    }
    const x = Math.min(result.x, rect.x);
    const y = Math.min(result.y, rect.y);
    result = {
      x,
      y,
      width: Math.max(result.x + result.width, rect.x + rect.width) - x,
      height: Math.max(result.y + result.height, rect.y + rect.height) - y,
    };
  }
  return result;
}

/** 絵の外にはみ出した分を切る。 */
export function clampRect(
  rect: Rect,
  { width, height }: { width: number; height: number },
): Rect | undefined {
  const x = Math.max(0, Math.floor(rect.x));
  const y = Math.max(0, Math.floor(rect.y));
  const right = Math.min(width, Math.ceil(rect.x + rect.width));
  const bottom = Math.min(height, Math.ceil(rect.y + rect.height));
  return right > x && bottom > y
    ? { x, y, width: right - x, height: bottom - y }
    : undefined;
}
