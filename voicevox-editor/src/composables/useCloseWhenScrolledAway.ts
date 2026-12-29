import { onMounted, onUnmounted } from "vue";
import type { ComponentPublicInstance } from "vue";

type Popup = ComponentPublicInstance & { hidePopup?: () => void };

/**
 * QSelectの入力欄がスクロールで見えなくなったら、開いている一覧を閉じる。
 * Quasarの一覧は入力欄に追従するが、入力欄が隠れても閉じず、画面の端に残る。
 *
 * 返り値を各QSelectの`:ref`に渡す。
 */
export function useCloseWhenScrolledAway() {
  const selects = new Set<Popup>();

  const onScroll = ({ target }: Event) => {
    if (!(target instanceof Element)) return;
    const view = target.getBoundingClientRect();
    for (const select of selects) {
      const element = select.$el as Element;
      if (!element.isConnected) {
        selects.delete(select);
      } else if (target.contains(element)) {
        const field = element.getBoundingClientRect();
        // 閉じているときは何も起きない
        if (field.bottom <= view.top || field.top >= view.bottom)
          select.hidePopup?.();
      }
    }
  };

  // scrollは親へ伝わらないので、キャプチャで受け取る
  const options = { capture: true, passive: true };
  onMounted(() => document.addEventListener("scroll", onScroll, options));
  onUnmounted(() => document.removeEventListener("scroll", onScroll, options));

  return (select: Element | ComponentPublicInstance | null) => {
    if (select != null && "$el" in select) selects.add(select);
  };
}
