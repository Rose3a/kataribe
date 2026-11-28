import { reactive, ref } from "vue";

export type EngineFlowButton = {
  text: string;
  variant?: "default" | "primary" | "danger";
  /** チェックボックスにチェックが入るまで押せない。 */
  needsCheck?: boolean;
};

/** EngineFlowDialog が映すもの。flows.ts がこれを書き換えて案内を進める。 */
export type EngineFlowView = {
  title: string;
  message: string;
  lines: string[];
  /** 本文のあとに出すリンク（外部のブラウザで開く）。 */
  links?: { text: string; url: string }[];
  progress?: { percent: number; text: string; log: string };
  checkbox?: { label: string; checked: boolean };
  buttons: EngineFlowButton[];
  resolve?: (index: number) => void;
};

export function createFlowView(title: string): EngineFlowView {
  return reactive<EngineFlowView>({
    title,
    message: "",
    lines: [],
    buttons: [],
  });
}

/**
 * いま開いているダイアログの view。Quasar の Dialog Plugin は props を写してしまい、あとからの書き換えが
 * 映らないので、ダイアログはこの ref を直接読む。
 */
export const activeFlowView = ref<EngineFlowView>();
