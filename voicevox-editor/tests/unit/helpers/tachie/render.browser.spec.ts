import { writePsd, type Layer, type Psd } from "ag-psd";
import { describe, expect, it } from "vitest";
import { partCandidates } from "@/domain/tachie/parts";
import { initialChecked } from "@/domain/tachie/tree";
import {
  clampView,
  guessFaceView,
  guessIconFrame,
  guessUpperBodyView,
  isDefaultView,
} from "@/helpers/tachie/icon";
import { loadImageSet, loadPsd } from "@/helpers/tachie/loader";
import { partPicture, partPictureFrame } from "@/helpers/tachie/partPicture";
import { TachiePuppet } from "@/helpers/tachie/puppet";
import { renderTachie, type Rect } from "@/helpers/tachie/renderer";
import { ensureNotNullish } from "@/type/utility";

type Rgba = [number, number, number, number];

function fill(width: number, height: number, color: Rgba) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < data.length; i += 4) data.set(color, i);
  return { data, width, height };
}

function box(
  name: string,
  { x, y, width, height }: Rect,
  color: Rgba,
  rest: Partial<Layer> = {},
): Layer {
  return {
    name,
    left: x,
    top: y,
    right: x + width,
    bottom: y + height,
    imageData: fill(width, height, color),
    ...rest,
  };
}

function context2d(canvas: OffscreenCanvas) {
  return ensureNotNullish(canvas.getContext("2d"));
}

const at = (x: number, y: number, width: number, height: number): Rect => ({
  x,
  y,
  width,
  height,
});

async function load(children: Layer[], size = 20, maxHeight?: number) {
  const psd: Psd = { width: size, height: size, children };
  return await loadPsd(writePsd(psd, { generateThumbnail: false }), maxHeight);
}

function pixel(canvas: OffscreenCanvas, x: number, y: number): number[] {
  return [...context2d(canvas).getImageData(x, y, 1, 1).data];
}

function expectPixel(
  canvas: OffscreenCanvas,
  x: number,
  y: number,
  want: Rgba,
) {
  const got = pixel(canvas, x, y);
  for (let i = 0; i < 4; i++)
    expect(
      Math.abs(got[i] - want[i]),
      `(${x},${y}) ${got.join()} != ${want.join()}`,
    ).toBeLessThanOrEqual(2);
}

async function render(children: Layer[]) {
  const document = await load(children);
  const checked = initialChecked(document.tree);
  return renderTachie(document, (node) => checked.has(node.path));
}

const RED: Rgba = [255, 0, 0, 255];
const BLUE: Rgba = [0, 0, 255, 255];
const base = box("体", at(0, 0, 10, 20), [200, 100, 50, 255]);

describe("PSD の重ね描き", () => {
  it("位置・上下・不透明度・非表示", async () => {
    const canvas = await render([
      base,
      box("半分", at(5, 5, 10, 5), BLUE, { opacity: 0.5 }),
      box("隠れ", at(0, 0, 20, 20), RED, { hidden: true }),
    ]);
    expectPixel(canvas, 1, 1, [200, 100, 50, 255]);
    expectPixel(canvas, 6, 6, [100, 50, 153, 255]);
    expectPixel(canvas, 12, 6, [0, 0, 255, 128]);
    expectPixel(canvas, 18, 18, [0, 0, 0, 0]);
  });

  it("描画モード", async () => {
    const over: Rgba = [128, 128, 128, 255];
    const wants: [Layer["blendMode"], Rgba][] = [
      ["multiply", [100, 50, 25, 255]],
      ["screen", [228, 178, 153, 255]],
      ["linear dodge", [255, 228, 178, 255]],
      ["linear burn", [73, 0, 0, 255]],
      ["subtract", [72, 0, 0, 255]],
      ["linear light", [201, 101, 51, 255]],
      ["darken", [128, 100, 50, 255]],
      ["lighter color", [128, 128, 128, 255]],
    ];
    for (const [blendMode, want] of wants) {
      const canvas = await render([
        base,
        box("上", at(0, 0, 20, 20), over, { blendMode }),
      ]);
      expectPixel(canvas, 2, 2, want);
      expectPixel(canvas, 15, 2, over); // 下に何も無い所は上の色のまま
    }
  });

  it("下のレイヤーでの切り抜きは、元が隠れれば一緒に消える", async () => {
    const clip = box("影", at(0, 0, 20, 20), BLUE, { clipping: true });
    const canvas = await render([base, clip]);
    expectPixel(canvas, 2, 2, BLUE);
    expectPixel(canvas, 15, 2, [0, 0, 0, 0]);
    const hidden = await render([{ ...base, hidden: true }, clip]);
    expectPixel(hidden, 2, 2, [0, 0, 0, 0]);
  });

  it("レイヤーマスク", async () => {
    const mask = {
      left: 0,
      top: 0,
      right: 5,
      bottom: 20,
      defaultColor: 0,
      imageData: fill(5, 20, [255, 255, 255, 255]),
    };
    const canvas = await render([{ ...base, mask }]);
    expectPixel(canvas, 2, 2, [200, 100, 50, 255]);
    expectPixel(canvas, 7, 2, [0, 0, 0, 0]);
  });

  it("フォルダの不透明度はまとめて掛け、通過のフォルダは下の絵に直接効く", async () => {
    const inside = [
      box("a", at(0, 0, 10, 10), RED),
      box("b", at(0, 0, 10, 10), BLUE),
    ];
    const grouped = await render([
      { name: "組", opacity: 0.5, blendMode: "normal", children: inside },
    ]);
    expectPixel(grouped, 2, 2, [0, 0, 255, 128]);
    const shade = [
      box("乗算", at(0, 0, 20, 20), [128, 128, 128, 255], {
        blendMode: "multiply",
      }),
    ];
    const through = await render([
      base,
      { name: "組", blendMode: "pass through", children: shade },
    ]);
    expectPixel(through, 2, 2, [100, 50, 25, 255]);
    const isolated = await render([
      base,
      { name: "組", blendMode: "normal", children: shade },
    ]);
    expectPixel(isolated, 2, 2, [128, 128, 128, 255]);
  });

  it("大きな PSD は縮めて読む", async () => {
    const document = await load([box("a", at(20, 10, 20, 20), RED)], 40, 20);
    expect([document.width, document.height]).toEqual([20, 20]);
    const canvas = renderTachie(document, () => true);
    expectPixel(canvas, 15, 10, RED);
    expectPixel(canvas, 5, 10, [0, 0, 0, 0]);
  });
});

const face = () => [
  base,
  {
    name: "!口",
    children: [
      box("*口_開き2", at(2, 12, 4, 4), [10, 0, 0, 255], { hidden: true }),
      box("*口_開き1", at(2, 12, 4, 2), [20, 0, 0, 255], { hidden: true }),
      box("*口_閉じ", at(2, 12, 4, 1), [30, 0, 0, 255]),
    ],
  },
  {
    name: "!目",
    children: [
      box("*目_閉じ", at(2, 4, 4, 1), [0, 10, 0, 255], { hidden: true }),
      box("*目_半目", at(2, 4, 4, 2), [0, 20, 0, 255], { hidden: true }),
      box("*目_通常", at(2, 4, 4, 4), [0, 30, 0, 255]),
    ],
  },
  // 口と目の上に掛かる影。描き直した所にも同じに載ること
  box("影", at(0, 0, 20, 14), [128, 128, 128, 255], { blendMode: "multiply" }),
];

describe("口と目の動き", () => {
  it("周りだけの描き直しが、全身を描いたものと同じになる", async () => {
    const document = await load(face());
    const checked = initialChecked(document.tree);
    const puppet = new TachiePuppet(document, checked);
    expect([puppet.mouthStages, puppet.eyeStages]).toEqual([2, 2]);
    const context = context2d(new OffscreenCanvas(20, 20));
    const states: [number, number, string, string][] = [
      [0, 0, "*口_閉じ", "*目_通常"],
      [1, 1, "*口_開き1", "*目_半目"],
      [2, 2, "*口_開き2", "*目_閉じ"],
      [2, 0, "*口_開き2", "*目_通常"],
      [0, 0, "*口_閉じ", "*目_通常"],
    ];
    for (const [stage, eye, mouthName, eyeName] of states) {
      puppet.draw(context, { type: "open", stage }, eye);
      const shown = new Set([
        ...[...checked].filter((path) => !path.includes("/")),
        `!口/${mouthName}`,
        `!目/${eyeName}`,
      ]);
      const whole = renderTachie(document, (node) => shown.has(node.path));
      expect(context.getImageData(0, 0, 20, 20).data).toEqual(
        context2d(whole).getImageData(0, 0, 20, 20).data,
      );
    }
    puppet.draw(context, { type: "rest" }, 0);
    expect(context.getImageData(0, 0, 20, 20).data).toEqual(
      context2d(puppet.still).getImageData(0, 0, 20, 20).data,
    );
  });
});

describe("画像の組", () => {
  const picture = async (boxes: [Rect, string][]) => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 40;
    const context = ensureNotNullish(canvas.getContext("2d"));
    for (const [rect, color] of boxes) {
      context.fillStyle = color;
      context.fillRect(rect.x, rect.y, rect.width, rect.height);
    }
    return await Promise.resolve(canvas.toDataURL());
  };

  it("口と目の差を分けて、同時に動かせる", async () => {
    const body: [Rect, string] = [at(5, 5, 30, 30), "rgb(200,150,100)"];
    const eye: [Rect, string] = [at(10, 10, 8, 4), "rgb(0,0,200)"];
    const closed: [Rect, string] = [at(10, 13, 8, 1), "rgb(0,0,50)"];
    const mouth: [Rect, string] = [at(15, 25, 6, 5), "rgb(200,0,0)"];
    const set = await loadImageSet({
      portrait: await picture([body, eye]),
      mouthOpen: await picture([body, eye, mouth]),
      blink: await picture([body, closed]),
    });
    const puppet = new TachiePuppet(set, initialChecked(set.tree));
    expect([puppet.mouthStages, puppet.eyeStages]).toEqual([1, 1]);
    const canvas = new OffscreenCanvas(set.width, set.height);
    const context = context2d(canvas);
    puppet.draw(context, { type: "open", stage: 1 }, 1);
    expectPixel(canvas, 17, 27, [200, 0, 0, 255]);
    expectPixel(canvas, 12, 11, [200, 150, 100, 255]);
    expectPixel(canvas, 12, 13, [0, 0, 50, 255]);
    puppet.draw(context, { type: "open", stage: 0 }, 0);
    expectPixel(canvas, 17, 27, [200, 150, 100, 255]);
    expectPixel(canvas, 12, 11, [0, 0, 200, 255]);
  });

  it("アイコンの枠は顔に合わせ、左上の空のレイヤーに引っぱられない", async () => {
    const body: [Rect, string] = [at(5, 5, 30, 30), "rgb(200,150,100)"];
    const eye: [Rect, string] = [at(22, 10, 4, 2), "rgb(0,0,200)"];
    const mouth: [Rect, string] = [at(22, 14, 4, 2), "rgb(200,0,0)"];
    const set = await loadImageSet({
      portrait: await picture([body, eye]),
      mouthOpen: await picture([body, eye, mouth]),
      blink: await picture([body]),
    });
    const puppet = new TachiePuppet(set, initialChecked(set.tree));
    const frame = guessIconFrame(puppet);
    expect(Math.abs(frame.x + frame.size / 2 - 24)).toBeLessThan(2);
  });

  it("口も目も無い 1 枚絵は、動かさずに出す", async () => {
    const set = await loadImageSet({
      portrait: await picture([[at(0, 0, 40, 40), "red"]]),
    });
    const puppet = new TachiePuppet(set, initialChecked(set.tree));
    expect([puppet.mouthStages, puppet.eyeStages]).toEqual([0, 0]);
    expectPixel(puppet.still, 20, 20, RED);
  });
});

describe("名前だけでは動かせない立ち絵", () => {
  const GREEN: Rgba = [0, 200, 0, 255];
  const scene = async (faces: Layer[]) => {
    const doc = await load(
      [
        box("背景", at(0, 0, 200, 200), [20, 20, 80, 255]),
        box("頭", at(20, 120, 40, 40), [200, 150, 100, 255]),
        ...faces,
      ],
      200,
    );
    return new TachiePuppet(doc, initialChecked(doc.tree));
  };
  const mouths: Layer = {
    name: "口",
    children: [
      box("*01", at(37, 150, 6, 4), RED),
      box("*02", at(37, 150, 6, 4), GREEN, { hidden: true }),
    ],
  };
  const eyes: Layer = {
    name: "目",
    children: [
      box("*01", at(30, 135, 20, 5), BLUE),
      box("*02", at(30, 135, 20, 5), GREEN, { hidden: true }),
    ],
  };

  it.each([
    ["口と目", [mouths, eyes]],
    ["口だけ", [mouths]],
    ["目だけ", [eyes]],
  ])("背景があっても、アイコンは顔に合わせる（%s）", async (_, faces) => {
    const puppet = await scene(faces);
    expect([puppet.mouthStages, puppet.eyeStages]).toEqual([0, 0]);
    const { x, y, size } = guessIconFrame(puppet);
    expect(Math.abs(x + size / 2 - 40)).toBeLessThan(3);
    // 顔（高さ 120〜160）が枠に収まる
    expect(y).toBeLessThan(135);
    expect(y + size).toBeGreaterThan(154);
  });

  it("見本は、口だけを替えて顔の周りを写す", async () => {
    const { document } = await scene([mouths]);
    const checked = initialChecked(document.tree);
    const candidates = partCandidates(document.tree, checked, "mouth");
    const paths = candidates.map(({ path }) => path);
    const frame = ensureNotNullish(partPictureFrame(document, paths, "mouth"));
    const image = new Image();
    image.src = partPicture(document, checked, candidates, "口/*02", frame);
    await image.decode();
    const canvas = new OffscreenCanvas(image.width, image.height);
    context2d(canvas).drawImage(image, 0, 0);
    expectPixel(canvas, image.width / 2, image.height / 2, GREEN);
    expectPixel(canvas, 2, 2, [200, 150, 100, 255]);
  });

  it("別のフォルダの閉じた口を選んでも、口が消えない", async () => {
    const doc = await load([
      {
        name: "!口",
        children: [
          {
            name: "*閉じ口",
            hidden: true,
            children: [
              box("*1", at(5, 5, 5, 5), BLUE),
              box("*2", at(5, 5, 5, 5), GREEN, { hidden: true }),
            ],
          },
          { name: "*開き口", children: [box("*1", at(5, 5, 5, 5), RED)] },
        ],
      },
    ]);
    const puppet = new TachiePuppet(doc, initialChecked(doc.tree), {
      mouth: { closed: "!口/*閉じ口/*2", opens: ["!口/*開き口/*1"] },
    });
    const canvas = new OffscreenCanvas(20, 20);
    puppet.draw(context2d(canvas), { type: "open", stage: 1 }, 0);
    expectPixel(canvas, 7, 7, RED);
    puppet.draw(context2d(canvas), { type: "open", stage: 0 }, 0);
    expectPixel(canvas, 7, 7, GREEN);
  });
});

describe("表示位置（ズーム・フォーカス）", () => {
  it("clampView と isDefaultView が範囲と初期値を正しく扱う", () => {
    expect(isDefaultView(undefined)).toBe(true);
    expect(isDefaultView({ zoom: 1, x: 0.5, y: 0.5 })).toBe(true);
    expect(isDefaultView({ zoom: 1.5, x: 0.5, y: 0.5 })).toBe(false);
    expect(clampView({ zoom: 10, x: -0.5, y: 2 })).toEqual({
      zoom: 4,
      x: 0,
      y: 1,
    });
    expect(clampView({ zoom: 0.2, x: 0.25, y: 0.75 })).toEqual({
      zoom: 1,
      x: 0.25,
      y: 0.75,
    });
  });

  it("全身の立ち絵から上半身と顔のフォーカス位置を推定できる", async () => {
    const doc = await load(
      [box("全身", at(30, 5, 40, 90), [200, 150, 100, 255])],
      100,
    );
    const puppet = new TachiePuppet(doc, initialChecked(doc.tree));
    const upper = guessUpperBodyView(puppet);
    expect(upper.zoom).toBeGreaterThan(1.5);
    expect(upper.y).toBeLessThan(0.4);
    expect(upper.x).toBeGreaterThan(0.3);
    expect(upper.x).toBeLessThan(0.7);
    const face = guessFaceView(puppet);
    expect(face.zoom).toBeGreaterThanOrEqual(upper.zoom);
    expect(face.y).toBeLessThan(upper.y);
  });
});
