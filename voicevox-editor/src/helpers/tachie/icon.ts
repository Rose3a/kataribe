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
        return layer && boundsOf(layer);
      }),
    );
  const eyes =
    puppet.eyes && partBounds([puppet.eyes.open, puppet.eyes.closed]);
  const mouth =
    puppet.mouth && partBounds([puppet.mouth.closed, ...puppet.mouth.opens]);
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
