import { mount } from "@vue/test-utils";
import { QSelect, Quasar } from "quasar";
import { afterEach, describe, expect, test, vi } from "vitest";
import { defineComponent, h } from "vue";
import BaseScrollArea from "@/components/Base/BaseScrollArea.vue";
import { useCloseWhenScrolledAway } from "@/composables/useCloseWhenScrolledAway";

const rect = (top: number, bottom: number) =>
  ({ top, bottom }) as unknown as DOMRect;

afterEach(() => {
  vi.restoreAllMocks();
  document.body.innerHTML = "";
});

function setup() {
  const wrapper = mount(
    defineComponent({
      setup() {
        const register = useCloseWhenScrolledAway();
        return () =>
          h(BaseScrollArea, null, {
            default: () => h(QSelect, { ref: register, options: ["a", "b"] }),
          });
      },
    }),
    { attachTo: document.body, global: { plugins: [Quasar] } },
  );
  const select = wrapper.getComponent(QSelect);
  const hidePopup = vi.spyOn(select.vm, "hidePopup");
  // Quasarのメニューも同じ方法（.scroll）で、追従するスクロール領域を探す
  const field = select.element as HTMLElement;
  const area = field.closest(".scroll");
  if (area == null) throw new Error("スクロール領域が見つかりません");
  vi.spyOn(area, "getBoundingClientRect").mockReturnValue(rect(90, 700));
  const scrollTo = (top: number, target: Element = area) => {
    vi.spyOn(field, "getBoundingClientRect").mockReturnValue(
      rect(top, top + 60),
    );
    target.dispatchEvent(new Event("scroll"));
  };
  return { wrapper, area, hidePopup, scrollTo };
}

describe("useCloseWhenScrolledAway", () => {
  test("BaseScrollAreaでは、実際にスクロールする要素に.scrollが付く", () => {
    const { area } = setup();
    expect(area.hasAttribute("data-reka-scroll-area-viewport")).toBe(true);
  });

  test("見えているあいだは閉じず、上下に隠れたら閉じる", () => {
    const { hidePopup, scrollTo } = setup();
    scrollTo(300);
    scrollTo(50);
    expect(hidePopup).not.toHaveBeenCalled();
    scrollTo(20);
    expect(hidePopup).toHaveBeenCalledTimes(1);
    scrollTo(710);
    expect(hidePopup).toHaveBeenCalledTimes(2);
  });

  test("一覧の中など、入力欄を含まない要素のスクロールでは閉じない", () => {
    const { hidePopup, scrollTo } = setup();
    const menu = document.body.appendChild(document.createElement("div"));
    scrollTo(20, menu);
    expect(hidePopup).not.toHaveBeenCalled();
  });

  test("画面を閉じたあとは反応しない", () => {
    const { wrapper, hidePopup, scrollTo } = setup();
    wrapper.unmount();
    scrollTo(20);
    expect(hidePopup).not.toHaveBeenCalled();
  });
});
