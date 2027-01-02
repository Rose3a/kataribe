import {
  type Ref,
  ref,
  onUnmounted,
  onMounted,
  type MaybeRefOrGetter,
  toValue,
} from "vue";
import { isMac } from "@/helpers/platform";

type Target = EventTarget & GlobalEventHandlers;

type SharedKeyState = {
  isActive: Ref<boolean>;
  refCount: number;
  onKeydown: (e: KeyboardEvent) => void;
  onKeyup: (e: KeyboardEvent) => void;
  onBlur: () => void;
};

// Share a single set of DOM listeners per (target, key) across all mounted AudioCells.
const sharedKeyStates = new WeakMap<Target, Map<string, SharedKeyState>>();

function getSharedKeyState(target: Target, key: string): SharedKeyState {
  let byKey = sharedKeyStates.get(target);
  if (byKey == undefined) {
    byKey = new Map();
    sharedKeyStates.set(target, byKey);
  }
  let entry = byKey.get(key);
  if (entry == undefined) {
    const isActive = ref(false);
    entry = {
      isActive,
      refCount: 0,
      onKeydown: (e: KeyboardEvent) => {
        if (e.key === key) {
          isActive.value = true;
        }
      },
      onKeyup: (e: KeyboardEvent) => {
        if (e.key === key) {
          isActive.value = false;
        }
      },
      onBlur: () => {
        isActive.value = false;
      },
    };
    byKey.set(key, entry);
  }
  return entry;
}

const useCreateUseKey = (
  key: string,
  _target: MaybeRefOrGetter<Target> = window,
): Ref<boolean> => {
  const target = toValue(_target);
  const entry = getSharedKeyState(target, key);

  onMounted(() => {
    if (entry.refCount === 0) {
      target.addEventListener("keydown", entry.onKeydown);
      target.addEventListener("keyup", entry.onKeyup);
      target.addEventListener("blur", entry.onBlur);
    }
    entry.refCount++;
  });

  onUnmounted(() => {
    entry.refCount = Math.max(0, entry.refCount - 1);
    if (entry.refCount === 0) {
      target.removeEventListener("keydown", entry.onKeydown);
      target.removeEventListener("keyup", entry.onKeyup);
      target.removeEventListener("blur", entry.onBlur);
      entry.isActive.value = false;
    }
  });

  return entry.isActive;
};

/** Shiftキーが押されているかどうかを返す */
export const useShiftKey = (target: Target = window) =>
  useCreateUseKey("Shift", target);

/** Altキー（MacではOptionキー）が押されているかどうかを返す */
export const useAltKey = (target: Target = window) =>
  useCreateUseKey("Alt", target);

const useMetaKey = (target: Target = window) => useCreateUseKey("Meta", target);
const useControlKey = (target: Target = window) =>
  useCreateUseKey("Control", target);

/** Ctrlキー（MacではCommandキー）が押されているかどうかを返す */
export const useCommandOrControlKey = (target: Target = window) => {
  if (isMac) {
    return useMetaKey(target);
  }
  return useControlKey(target);
};
