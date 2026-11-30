<!--
  Rust 版で使えない機能の理由の横に置く「Python 版に切り替える」ボタン。
  PyTorch が削除されていれば、その場で再インストールする確認が出る（flows.ts）。
-->
<template>
  <QBtn
    dense
    outline
    noCaps
    color="primary"
    icon="swap_horiz"
    label="Python 版に切り替える"
    :loading="busy"
    :disable="busy"
    data-testid="switch-to-python"
    @click="run"
  />
</template>

<script setup lang="ts">
import { ref } from "vue";
import { switchToPython } from "./flows";
import { useStore } from "@/store";

const store = useStore();
const busy = ref(false);
async function run() {
  busy.value = true;
  try {
    await switchToPython(store);
  } finally {
    busy.value = false;
  }
}
</script>
