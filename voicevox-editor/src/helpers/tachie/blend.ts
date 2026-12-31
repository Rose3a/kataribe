/**
 * PSD の描画モード。canvas にあるものはそれを使い、無いものは画素ごとに計算する。
 */

/** canvas の globalCompositeOperation で同じ結果になるもの。 */
export const CANVAS_BLEND: Record<string, GlobalCompositeOperation> = {
  normal: "source-over",
  dissolve: "source-over",
  "pass through": "source-over",
  darken: "darken",
  multiply: "multiply",
  "color burn": "color-burn",
  lighten: "lighten",
  screen: "screen",
  "color dodge": "color-dodge",
  overlay: "overlay",
  "soft light": "soft-light",
  "hard light": "hard-light",
  difference: "difference",
  exclusion: "exclusion",
  hue: "hue",
  saturation: "saturation",
  color: "color",
  luminosity: "luminosity",
};

const clamp = (value: number) => (value < 0 ? 0 : value > 1 ? 1 : value);
const burn = (b: number, s: number) =>
  s <= 0 ? 0 : 1 - Math.min(1, (1 - b) / s);
const dodge = (b: number, s: number) => (s >= 1 ? 1 : Math.min(1, b / (1 - s)));
const vivid = (b: number, s: number) =>
  s <= 0.5 ? burn(b, 2 * s) : dodge(b, 2 * s - 1);

/** 色ごとに計算するもの。b は下、s は上の色（0〜1）。 */
export const CHANNEL_BLEND: Record<string, (b: number, s: number) => number> = {
  "linear burn": (b, s) => clamp(b + s - 1),
  "linear dodge": (b, s) => clamp(b + s),
  "vivid light": vivid,
  "linear light": (b, s) => clamp(b + 2 * s - 1),
  "pin light": (b, s) =>
    s <= 0.5 ? Math.min(b, 2 * s) : Math.max(b, 2 * s - 1),
  "hard mix": (b, s) => (vivid(b, s) < 0.5 ? 0 : 1),
  subtract: (b, s) => clamp(b - s),
  subtraction: (b, s) => clamp(b - s),
  divide: (b, s) => (s <= 0 ? 1 : clamp(b / s)),
};

/** 明るさを比べて、どちらかの色をそのまま使うもの。 */
const PICK_BLEND: Record<string, (b: number, s: number) => boolean> = {
  "darker color": (b, s) => s < b,
  "lighter color": (b, s) => s > b,
};

export function isPixelBlend(mode: string): boolean {
  return mode in CHANNEL_BLEND || mode in PICK_BLEND;
}

const luminance = (data: Uint8ClampedArray, i: number) =>
  data[i] * 0.3 + data[i + 1] * 0.59 + data[i + 2] * 0.11;

/** 下の画素 backdrop に、上の画素 source を重ねた結果を backdrop に書く。どちらも乗算済みでない RGBA。 */
export function blendPixels(
  backdrop: Uint8ClampedArray,
  source: Uint8ClampedArray,
  mode: string,
  opacity: number,
): void {
  const channel = CHANNEL_BLEND[mode];
  const pick = PICK_BLEND[mode];
  for (let i = 0; i < source.length; i += 4) {
    const as = (source[i + 3] / 255) * opacity;
    if (as === 0) continue;
    const ab = backdrop[i + 3] / 255;
    const ao = as + ab * (1 - as);
    const useSource =
      pick != undefined && pick(luminance(backdrop, i), luminance(source, i));
    for (let c = i; c < i + 3; c++) {
      const cb = backdrop[c] / 255;
      const cs = source[c] / 255;
      const mixed =
        channel != undefined ? channel(cb, cs) : useSource ? cs : cb;
      const co = as * (1 - ab) * cs + as * ab * mixed + (1 - as) * ab * cb;
      backdrop[c] = Math.round((co / ao) * 255);
    }
    backdrop[i + 3] = Math.round(ao * 255);
  }
}
