<!--
  エンジンの切り替え・コンポーネントのインストールと削除を、1 つのダイアログの中で案内する。
  Quasar の Dialog Plugin から開き、flows.ts が view を書き換えて確認→進捗→結果と進める。
-->
<template>
  <BaseDialog
    ref="dialogRef"
    v-model:open="modelValue"
    :title="view.title"
    :description="view.message"
    persistent
    data-testid="engine-flow-dialog"
  >
    <div v-if="view.lines.length > 0" class="lines">
      <div v-for="line in view.lines" :key="line" class="line">{{ line }}</div>
    </div>
    <div v-if="view.links && view.links.length > 0" class="lines">
      <a
        v-for="link in view.links"
        :key="link.url"
        :href="link.url"
        target="_blank"
        rel="noopener noreferrer"
        class="link"
        >{{ link.text }}</a
      >
    </div>
    <div
      v-if="view.progress"
      class="progress"
      data-testid="engine-flow-progress"
    >
      <QLinearProgress
        :value="view.progress.percent / 100"
        :indeterminate="view.progress.percent <= 0"
        rounded
        size="10px"
      />
      <div class="progress-text">
        {{ view.progress.percent }}% {{ view.progress.text }}
      </div>
      <div v-if="view.progress.log" class="progress-log">
        {{ view.progress.log }}
      </div>
    </div>
    <BaseCheckbox
      v-if="view.checkbox"
      v-model:checked="checked"
      :label="view.checkbox.label"
      class="checkbox"
    />
    <div v-if="view.buttons.length > 0" class="footer">
      <BaseButton
        v-for="(button, index) in view.buttons"
        :key="button.text"
        :label="button.text"
        :variant="button.variant"
        :disabled="button.needsCheck === true && !checked"
        @click="view.resolve?.(index)"
      />
    </div>
  </BaseDialog>
</template>

<script setup lang="ts">
import { computed } from "vue";
import { useDialogPluginComponent } from "quasar";
import {
  activeFlowView,
  createFlowView,
  type EngineFlowView,
} from "./flowView";
import BaseDialog from "@/components/Base/BaseDialog.vue";
import BaseButton from "@/components/Base/BaseButton.vue";
import BaseCheckbox from "@/components/Base/BaseCheckbox.vue";

// view は flows.ts が持つ状態（props 経由だと更新が映らないので、共有の ref から読む）
const view = computed<EngineFlowView>(() => activeFlowView.value ?? emptyView);
const emptyView = createFlowView("");
defineEmits({ ...useDialogPluginComponent.emitsObject });

// 確認のチェックボックス。view は flows.ts が持つ状態なので、ここでは写して書き戻す。
const checked = computed({
  get: () => view.value.checkbox?.checked ?? false,
  set: (value: boolean) => {
    if (view.value.checkbox) view.value.checkbox.checked = value;
  },
});
const modelValue = defineModel<boolean>({ default: false });
const { dialogRef } = useDialogPluginComponent();
</script>

<style scoped lang="scss">
@use "@/styles/v2/variables" as vars;

.lines {
  display: flex;
  flex-direction: column;
  gap: vars.$gap-1;
  font-size: 0.9em;
}
.link {
  color: inherit;
  text-decoration: underline;
  word-break: break-all;
}
.line {
  white-space: pre-wrap;
}
.progress {
  display: flex;
  flex-direction: column;
  gap: vars.$gap-1;
}
.progress-text {
  font-size: 0.9em;
}
.progress-log {
  font-size: 0.8em;
  opacity: 0.7;
  word-break: break-all;
}
.checkbox {
  justify-content: flex-start;
}
.footer {
  display: flex;
  justify-content: end;
  gap: vars.$gap-1;
}
</style>
