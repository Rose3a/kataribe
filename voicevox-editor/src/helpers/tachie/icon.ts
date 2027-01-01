/** 立ち絵の顔の所を四角く切り抜いて、アイコンにする。 */
import type { TachiePuppet } from "./puppet";
import {
  boundsOf,
  findLayer,
  unionRects,
  type Rect,
  type TachieDocument,
} from "./renderer";

export type IconFrame = { x: number; y: number; size: number };

/** 立ち絵の表示位置（zoom は拡大率、x/y は中心位置 0〜1）。 */
export type TachieView = { zoom: number; x: number; y: number };

export const MIN_TACHIE_ZOOM = 1;
export const MAX_TACHIE_ZOOM = 4;
export const DEFAULT_TACHIE_VIEW: TachieView = { zoom: 1, x: 0.5, y: 0.5 };

export function clampView(view: TachieView): TachieView {
  const zoom = Math.min(MAX_TACHIE_ZOOM, Math.max(MIN_TACHIE_ZOOM, view.zoom));
  return {
    zoom: Math.round(zoom * 100) / 100,
    x: Math.round(Math.min(1, Math.max(0, view.x)) * 1000) / 1000,
    y: Math.round(Math.min(1, Math.max(0, view.y)) * 1000) / 1000,
  };
}

export function isDefaultView(view: TachieView | undefined): boolean {
  if (view == undefined) return true;
  return (
    view.zoom <= 1.005 &&
    Math.abs(view.x - 0.5) < 0.005 &&
    Math.abs(view.y - 0.5) < 0.005
  );
}

/** 上半身（頭〜腰あたり）にフォーカスする表示位置を推定する。 */
export function guessUpperBodyView(puppet: TachiePuppet): TachieView {
  const { document } = puppet;
  const drawn = drawnBounds(puppet.still) ?? {
    x: 0,
    y: 0,
    width: document.width,
    height: document.height,
  };
  const face = guessIconFrame(puppet);
  const top = Math.max(0, drawn.y - drawn.height * 0.02);
  const span = Math.min(
    drawn.height * 0.6,
    Math.max(drawn.height * 0.48, face.size * 1.9),
  );
  return clampView({
    zoom: document.height / Math.max(span, 1),
    x: (face.x + face.size / 2) / document.width,
    y: (top + span / 2) / document.height,
  });
}

/** 顔を中心にアップする表示位置を推定する。 */
export function guessFaceView(puppet: TachiePuppet): TachieView {
  const { document } = puppet;
  const face = guessIconFrame(puppet);
  return clampView({
    zoom: Math.max(1.5, document.height / Math.max(face.size * 1.45, 1)),
    x: (face.x + face.size / 2) / document.width,
    y: (face.y + face.size / 2) / document.height,
  });
}

const ICON_SIZE = 512;

/** 絵のある範囲。 */
function drawnBounds(canvas: OffscreenCanvas): Rect | undefined {
  // 大まかな位置が分かればよいので、小さくして調べる
  const scale = Math.min(1, 200 / canvas.height);
  const width = Math.max(1, Math.round(canvas.width * scale));
  const height = Math.max(1, Math.round(canvas.height * scale));
  const context = new OffscreenCanvas(width, height).getContext("2d");
  if (context == undefined) return undefined;
  context.drawImage(canvas, 0, 0, width, height);
  const { data } = context.getImageData(0, 0, width, height);
  let [left, top, right, bottom] = [width, height, -1, -1];
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      if (data[(y * width + x) * 4 + 3] < 32) continue;
      left = Math.min(left, x);
      right = Math.max(right, x);
      top = Math.min(top, y);
      bottom = Math.max(bottom, y);
    }
  if (right < 0) return undefined;
  return {
    x: left / scale,
    y: top / scale,
    width: (right + 1 - left) / scale,
    height: (bottom + 1 - top) / scale,
  };
}

/** 顔の場所を、口と目のレイヤーの位置から決める。分からなければ、絵の上の方にする。 */
export function guessIconFrame(puppet: TachiePuppet): IconFrame {
  const { document } = puppet;
  const partBounds = (paths: readonly string[]) =>
    unionRects(
      paths.map((path) => {
        const layer = findLayer(document.layers, path);
        // 画像の組から作った立ち絵の「通常の目」などは、左上にある 1×1 の空の絵。位置の手がかりにしない
        if (layer?.image != undefined && layer.image.width <= 1)
          return undefined;
        return layer && boundsOf(layer);
      }),
    );
  const paths = puppet.facePaths;
  const eyes = partBounds(paths.eyes);
  const mouth = partBounds(paths.mouth);
  const drawn = drawnBounds(puppet.still) ?? {
    x: 0,
    y: 0,
    width: document.width,
    height: document.height,
  };
  if (eyes != undefined && mouth != undefined) {
    // 目から口までの高さのおよそ 4 倍に、髪からあごまでが収まる
    const face = mouth.y + mouth.height - eyes.y;
    const size = Math.max(face * 3.4, eyes.width * 2.1);
    return clampFrame(document, {
      x: eyes.x + eyes.width / 2 - size / 2,
      y: eyes.y + face * 0.35 - size / 2,
      size,
    });
  }
  const size = Math.min(drawn.width, drawn.height * 0.4);
  if (eyes != undefined) {
    const wide = Math.min(eyes.width * 2.4, document.width);
    return clampFrame(document, {
      x: eyes.x + eyes.width / 2 - wide / 2,
      y: eyes.y + eyes.height / 2 - wide * 0.48,
      size: wide,
    });
  }
  if (mouth != undefined)
    return clampFrame(document, {
      x: mouth.x + mouth.width / 2 - size / 2,
      y: mouth.y + mouth.height / 2 - size * 0.68,
      size,
    });
  return clampFrame(document, {
    x: drawn.x + drawn.width / 2 - size / 2,
    y: drawn.y,
    size,
  });
}

/** 枠の中心が絵の外に出ないようにする。端は、絵からはみ出してもよい（透明になる）。 */
export function clampFrame(
  { width, height }: Pick<TachieDocument, "width" | "height">,
  { x, y, size }: IconFrame,
): IconFrame {
  const limited = Math.min(Math.max(size, 16), Math.max(width, height));
  const place = (start: number, length: number) =>
    Math.min(length - limited / 2, Math.max(-limited / 2, start));
  return { x: place(x, width), y: place(y, height), size: limited };
}

/** 切り抜いた絵の PNG（data URL）。 */
export async function cropIcon(
  puppet: TachiePuppet,
  frame: IconFrame,
): Promise<string> {
  const canvas = new OffscreenCanvas(ICON_SIZE, ICON_SIZE);
  const context = canvas.getContext("2d");
  if (context == undefined) throw new Error("canvas が使えません");
  context.imageSmoothingQuality = "high";
  const scale = ICON_SIZE / frame.size;
  context.drawImage(
    puppet.still,
    -frame.x * scale,
    -frame.y * scale,
    puppet.document.width * scale,
    puppet.document.height * scale,
  );
  const blob = await canvas.convertToBlob({ type: "image/png" });
  return await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") resolve(reader.result);
      else reject(new Error("アイコンを作れませんでした"));
    };
    reader.onerror = () =>
      reject(reader.error ?? new Error("アイコンを作れませんでした"));
    reader.readAsDataURL(blob);
  });
}
