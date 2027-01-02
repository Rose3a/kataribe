/**
 * 立ち絵の読み込み。PSD と、今までの「通常・口を開けた絵・目を閉じた絵」の画像を、同じ形にそろえる。
 */
import type { Layer, PixelData } from "ag-psd";
import type { RenderLayer, TachieDocument } from "./renderer";
import {
  buildTachieTree,
  type RawLayer,
  type TachieNode,
} from "@/domain/tachie/tree";

/** 画面に出す大きさには十分な高さ。大きな PSD は、読み込むときにここまで縮める。 */
export const MAX_TACHIE_HEIGHT = 1600;

function releaseCanvas(canvas: OffscreenCanvas | undefined): void {
  if (canvas != undefined) {
    canvas.width = 0;
    canvas.height = 0;
  }
}

function toCanvas(
  pixels: PixelData,
  alphaFromRed = false,
): { canvas: OffscreenCanvas; area: number } | undefined {
  const { width, height, data } = pixels;
  if (width <= 0 || height <= 0) return undefined;
  const canvas = new OffscreenCanvas(width, height);
  const bytes = new Uint8ClampedArray(width * height * 4);
  if (data instanceof Uint16Array)
    for (let i = 0; i < bytes.length; i++) bytes[i] = data[i] / 257;
  else if (data instanceof Float32Array)
    for (let i = 0; i < bytes.length; i++) bytes[i] = data[i] * 255;
  else bytes.set(data);
  let area = 0;
  if (alphaFromRed) {
    for (let i = 0; i < bytes.length; i += 4) bytes[i + 3] = bytes[i];
  } else {
    for (let i = 3; i < bytes.length; i += 4) area += bytes[i];
    area /= 255;
  }
  canvas
    .getContext("2d")
    ?.putImageData(new ImageData(bytes, width, height), 0, 0);
  return { canvas, area };
}

/** 元の絵の (left, top) にある絵を scale 倍し、画素の境目にそろえて置く。 */
function place(
  source: OffscreenCanvas | ImageBitmap,
  left: number,
  top: number,
  scale: number,
): { image: OffscreenCanvas; left: number; top: number } | undefined {
  const x = Math.floor(left * scale);
  const y = Math.floor(top * scale);
  const width = Math.ceil((left + source.width) * scale) - x;
  const height = Math.ceil((top + source.height) * scale) - y;
  if (width <= 0 || height <= 0) return undefined;
  if (scale === 1 && source instanceof OffscreenCanvas)
    return { image: source, left, top };
  const image = new OffscreenCanvas(width, height);
  const context = image.getContext("2d");
  if (context == undefined) return undefined;
  context.imageSmoothingQuality = "high";
  context.drawImage(
    source,
    left * scale - x,
    top * scale - y,
    source.width * scale,
    source.height * scale,
  );
  return { image, left: x, top: y };
}

function readMask(layer: Layer, scale: number): RenderLayer["mask"] {
  const mask = layer.mask;
  if (mask == undefined || mask.disabled === true) return undefined;
  const showOutside = (mask.defaultColor ?? 0) > 127;
  const outside = { image: undefined, left: 0, top: 0, showOutside };
  if (mask.imageData == undefined) return outside;
  const converted = toCanvas(mask.imageData, true);
  if (converted == undefined) return outside;
  const placed = place(converted.canvas, mask.left ?? 0, mask.top ?? 0, scale);
  if (placed == undefined || placed.image !== converted.canvas) {
    releaseCanvas(converted.canvas);
  }
  return placed == undefined ? outside : { ...placed, showOutside };
}

/** PSD を読む。画面が固まり続けないように、レイヤーを変換する途中で時々手を離す。 */
export async function loadPsd(
  buffer: ArrayBuffer,
  maxHeight = MAX_TACHIE_HEIGHT,
): Promise<TachieDocument> {
  const { readPsd } = await import("ag-psd");
  const psd = readPsd(buffer, {
    useImageData: true,
    skipCompositeImageData: true,
    skipThumbnail: true,
    skipLinkedFilesData: true,
  });
  const scale = Math.min(1, maxHeight / psd.height);
  const nodes = new Map<Layer, TachieNode>();
  const tree = buildTachieTree(psd.children ?? [], (node, layer) =>
    nodes.set(layer, node),
  );
  let resumeAt = performance.now() + 30;
  const convert = async (layers: Layer[]): Promise<RenderLayer[]> => {
    const result: RenderLayer[] = [];
    for (const layer of layers) {
      if (performance.now() > resumeAt) {
        await new Promise((resolve) => setTimeout(resolve));
        resumeAt = performance.now() + 30;
      }
      const node = nodes.get(layer);
      if (node == undefined) continue;
      const isFolder = layer.children != undefined;
      const source =
        !isFolder && layer.imageData != undefined
          ? toCanvas(layer.imageData)
          : undefined;
      delete layer.imageData; // 変換し終えた元の絵は、すぐ手放す
      const placed =
        source && place(source.canvas, layer.left ?? 0, layer.top ?? 0, scale);
      if (source != undefined && placed?.image !== source.canvas) {
        releaseCanvas(source.canvas);
      }
      const area =
        source != undefined ? source.area * scale * scale : undefined;
      // 絵の無いレイヤー（調整レイヤーなど）は描けないが、切り抜きの順番のために残す
      result.push({
        node,
        image: isFolder
          ? undefined
          : (placed?.image ?? new OffscreenCanvas(1, 1)),
        area,
        left: placed?.left ?? 0,
        top: placed?.top ?? 0,
        opacity: (layer.opacity ?? 1) * (layer.fillOpacity ?? 1),
        blend: layer.blendMode ?? (isFolder ? "pass through" : "normal"),
        clipping: layer.clipping === true,
        mask: readMask(layer, scale),
        children: await convert(layer.children ?? []),
      });
    }
    return result;
  };
  const layers = await convert(psd.children ?? []);
  return {
    tree,
    layers,
    width: Math.max(1, Math.round(psd.width * scale)),
    height: Math.max(1, Math.round(psd.height * scale)),
  };
}

export type ImageSet = {
  portrait: string;
  mouthOpen?: string;
  blink?: string;
  /** 母音ごとの口（n は閉じた口）。 */
  mouths?: Partial<Record<"n" | "a" | "i" | "u" | "e" | "o", string>>;
};

async function loadBitmap(src: string): Promise<ImageBitmap> {
  const image = new Image();
  image.crossOrigin = "anonymous";
  image.src = src;
  await image.decode();
  return await createImageBitmap(image);
}

/**
 * 1 枚ずつ描かれた画像の組を読む。
 * 土台と違う所だけを切り出し、口と目を別々のレイヤーにする（話しながら瞬きできる）。
 */
export async function loadImageSet(
  set: ImageSet,
  maxHeight = MAX_TACHIE_HEIGHT,
): Promise<TachieDocument> {
  const base = await loadBitmap(set.portrait);
  const scale = Math.min(1, maxHeight / base.height);
  const width = Math.max(1, Math.round(base.width * scale));
  const height = Math.max(1, Math.round(base.height * scale));
  const fit = (bitmap: ImageBitmap) => {
    const canvas = new OffscreenCanvas(width, height);
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (context == undefined) throw new Error("canvas が使えません");
    context.imageSmoothingQuality = "high";
    context.drawImage(bitmap, 0, 0, width, height);
    bitmap.close();
    return { canvas, context };
  };
  const ground = fit(base);
  const groundPixels = ground.context.getImageData(0, 0, width, height).data;
  /** 土台と違う範囲だけの絵。違いが無ければ undefined。 */
  const difference = async (src: string) => {
    const { canvas, context } = fit(await loadBitmap(src));
    const pixels = context.getImageData(0, 0, width, height).data;
    let [left, top, right, bottom] = [width, height, -1, -1];
    for (let i = 0, y = 0; y < height; y++)
      for (let x = 0; x < width; x++, i += 4) {
        if (
          Math.abs(pixels[i] - groundPixels[i]) <= 6 &&
          Math.abs(pixels[i + 1] - groundPixels[i + 1]) <= 6 &&
          Math.abs(pixels[i + 2] - groundPixels[i + 2]) <= 6 &&
          Math.abs(pixels[i + 3] - groundPixels[i + 3]) <= 6
        )
          continue;
        if (x < left) left = x;
        if (x > right) right = x;
        if (y < top) top = y;
        if (y > bottom) bottom = y;
      }
    if (right < 0) {
      releaseCanvas(canvas);
      return undefined;
    }
    // 薄い境目を残さないように、少し広く取る
    left = Math.max(0, left - 2);
    top = Math.max(0, top - 2);
    const image = new OffscreenCanvas(
      Math.min(width, right + 3) - left,
      Math.min(height, bottom + 3) - top,
    );
    image.getContext("2d")?.drawImage(canvas, -left, -top);
    releaseCanvas(canvas);
    return { image, left, top };
  };
  const names: Record<string, string | undefined> = {
    "*口_開き": set.mouthOpen,
    "*口_閉じ": set.mouths?.n,
    "*口_あ": set.mouths?.a,
    "*口_い": set.mouths?.i,
    "*口_う": set.mouths?.u,
    "*口_え": set.mouths?.e,
    "*口_お": set.mouths?.o,
    "*目_閉じ": set.blink,
  };
  const entries = Object.entries(names).filter(
    (entry): entry is [string, string] => entry[1] != undefined,
  );
  const decoded = await Promise.all(
    entries.map(async ([name, src]) => [name, await difference(src)] as const),
  );
  const parts = new Map<string, Awaited<ReturnType<typeof difference>>>(decoded);
  const folder = (label: string, rest: string) => ({
    name: `!${label}`,
    children: [
      ...[...parts.keys()]
        .filter((name) => name.startsWith(`*${label}`) && name !== rest)
        .map((name) => ({ name, hidden: true })),
      { name: rest, hidden: false },
    ],
  });
  const raw = [
    { name: "!土台" },
    folder("目", "*目_通常"),
    folder("口", "*口_閉じ"),
  ];
  const tree = buildTachieTree<RawLayer>(raw);
  const toLayer = (node: TachieNode): RenderLayer => {
    const name = node.path.split("/").at(-1) ?? "";
    const part = parts.get(name);
    return {
      node,
      image: node.isFolder
        ? undefined
        : node.path === "!土台"
          ? ground.canvas
          : (part?.image ?? new OffscreenCanvas(1, 1)),
      left: part?.left ?? 0,
      top: part?.top ?? 0,
      opacity: 1,
      blend: node.isFolder
        ? "pass through"
        : part != undefined
          ? "replace"
          : "normal",
      clipping: false,
      children: node.children.map(toLayer),
    };
  };
  return { tree, layers: tree.roots.map(toLayer), width, height };
}
