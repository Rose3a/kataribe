<!--
  部品（PyTorch・Python 用 TensorRT・Rust 版エンジン・Rust 版の plan・uv キャッシュ）の一覧。
  容量を見て、入れる／消す。Electron 版のみ（処理は tools\components.ps1）。
-->
<template>
  <div class="components" data-testid="component-manager">
    <div class="row items-center q-gutter-x-sm q-mb-sm">
      <div class="text-caption col">
        <template v-if="list">
          部品の合計 {{ formatBytes(totalBytes) }} · 使っているエンジン:
          {{ backend === "rust" ? "Rust 版" : "Python 版" }}
        </template>
        <template v-else-if="error">{{ error }}</template>
        <template v-else>読み込み中…</template>
      </div>
      <QBtn
        flat
        round
        icon="refresh"
        :loading
        :disable="loading"
        aria-label="部品の一覧を更新"
        @click="load"
      />
    </div>
    <QList v-if="list" dense separator>
      <QItem v-for="item in items" :key="item.key" class="q-px-none">
        <QItemSection>
          <QItemLabel class="entry-label">{{ item.label }}</QItemLabel>
          <QItemLabel caption>{{ item.caption }}</QItemLabel>
        </QItemSection>
        <QItemSection side top class="items-end">
          <QItemLabel caption>{{ item.sizeText }}</QItemLabel>
          <QBadge
            :color="item.installed ? 'primary' : 'grey-7'"
            :label="item.installed ? '導入済み' : '未導入'"
            class="q-mt-xs"
          />
          <QBtn
            v-if="item.installed && item.update"
            outline
            color="primary"
            icon="sync"
            label="更新"
            class="q-mt-sm"
            :disable="busy"
            :data-testid="`update-${item.key}`"
            @click="item.update"
          />
          <QBtn
            v-if="item.installed && item.remove"
            outline
            color="negative"
            icon="delete"
            label="消す"
            class="q-mt-sm"
            :disable="busy || item.removeBlocked != undefined"
            :data-testid="`remove-${item.key}`"
            @click="item.remove"
          >
            <QTooltip v-if="item.removeBlocked">{{
              item.removeBlocked
            }}</QTooltip>
          </QBtn>
          <QBtn
            v-if="!item.installed && item.install"
            outline
            color="primary"
            icon="download"
            label="入れる"
            class="q-mt-sm"
            :disable="busy || !item.canInstall"
            :data-testid="`install-${item.key}`"
            @click="item.install"
          />
        </QItemSection>
      </QItem>
    </QList>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import {
  formatBytes,
  performComponentAction,
  updateRustEngine,
} from "@/components/Dialog/EngineFlow/flows";
import { useStore } from "@/store";
import type { ComponentRow, ComponentsList } from "@/type/preload";

const store = useStore();
const list = ref<ComponentsList>();
const backend = ref<"python" | "rust">("python");
const loading = ref(false);
const busy = ref(false);
const error = ref("");

async function load() {
  loading.value = true;
  error.value = "";
  try {
    list.value = await window.backend.listComponents();
    backend.value = (await window.backend.getEngineBackend()).backend;
  } catch (e) {
    error.value = `部品の一覧を読めませんでした: ${String(e)}`;
  } finally {
    loading.value = false;
  }
}
onMounted(() => void load());

const totalBytes = computed(() => {
  const l = list.value;
  if (l == undefined) return 0;
  return (
    l.components.reduce((sum, c) => sum + c.bytes, 0) +
    l.rustPlansBytes +
    l.uvCacheBytes
  );
});

type Item = {
  key: string;
  label: string;
  caption: string;
  sizeText: string;
  installed: boolean;
  canInstall?: boolean;
  removeBlocked?: string;
  install?: () => void;
  remove?: () => void;
  update?: () => void;
};

async function act(run: () => Promise<boolean>) {
  busy.value = true;
  try {
    await run();
  } finally {
    busy.value = false;
    await load();
  }
}

function component(id: ComponentRow["id"]): ComponentRow | undefined {
  return list.value?.components.find((c) => c.id === id);
}

const items = computed<Item[]>(() => {
  const l = list.value;
  if (l == undefined) return [];
  const result: Item[] = [];
  const torch = component("pytorch");
  if (torch) {
    result.push({
      key: "pytorch",
      label: "PyTorch 一式（torch・torchaudio・torchvision など）",
      caption:
        "Python 版エンジン・話者学習・ASR タイムラインに必要です。Python 本体・MeCab・トークナイザーなどの土台は Rust 版も使うので消えません。消すと、新しいモデルの追加（Rust 版用の plan を作る）や TensorRT の更新で、PyTorch の入れ直しが必要になります。",
      sizeText: torch.installed
        ? formatBytes(torch.bytes)
        : `入れると約 ${formatBytes(torch.approxInstallBytes)}`,
      installed: torch.installed,
      canInstall: torch.canInstall,
      removeBlocked:
        backend.value === "python"
          ? "使っているエンジンに必要です。先に Rust 版へ切り替えてください"
          : undefined,
      install: () =>
        void act(() =>
          performComponentAction(store, {
            title: "PyTorch を入れる",
            message: `PyTorch を入れます（約 ${formatBytes(torch.approxInstallBytes)}。数分から十数分かかります）。`,
            confirmText: "入れる",
            request: { action: "install", component: "pytorch" },
            busyText: "PyTorch を入れています",
            doneText: () => "PyTorch を入れました。",
          }),
        ),
      remove: () =>
        void act(() =>
          performComponentAction(store, {
            title: "PyTorch を消す",
            message:
              "PyTorch の部品を消して容量を空けます。話者学習と ASR タイムラインは使えなくなります。Python 版に切り替えるとき、その場で入れ直します。消すと、新しいモデルの追加や TensorRT の更新でも、PyTorch の入れ直しが必要になります。",
            lines: [`消す量: ${formatBytes(torch.bytes)}`],
            confirmText: "消す",
            danger: true,
            purgeChoice:
              "uv のキャッシュに残った PyTorch の wheel も消す（残すと入れ直しが速い）",
            request: { action: "remove", component: "pytorch" },
            busyText: "PyTorch を消しています",
            doneText: (bytes) =>
              `${formatBytes(bytes ?? torch.bytes)} を空けました。`,
          }),
        ),
    });
  }
  const trt = component("trt-python");
  if (trt) {
    result.push({
      key: "trt-python",
      label: "Python 用 TensorRT",
      caption:
        "Python 版の TensorRT（高速化）用です。Rust 版が入っているときは、消す前に Rust 版用の DLL を別に取得します。",
      sizeText: trt.installed
        ? formatBytes(trt.bytes)
        : `入れると約 ${formatBytes(trt.approxInstallBytes)}`,
      installed: trt.installed,
      canInstall: trt.canInstall,
      install: () =>
        void act(() =>
          performComponentAction(store, {
            title: "TensorRT を入れる",
            message: `Python 版を NVIDIA の TensorRT で高速に動かすための部品を入れます（約 ${formatBytes(trt.approxInstallBytes)}）。入れたあと、この GPU 用の plan を作るので数分かかり、エンジンを再起動します。`,
            confirmText: "入れる",
            request: { action: "install", component: "trt-python" },
            busyText: "TensorRT を入れています",
            doneText: () =>
              "TensorRT を入れました。設定の「Python 版の計算方法」で NVIDIA / TensorRT を選べます。",
          }),
        ),
      remove: () =>
        void act(() =>
          performComponentAction(store, {
            title: "Python 用 TensorRT を消す",
            message:
              "Python 用の TensorRT を消します。Python 版の「NVIDIA / TensorRT」は、入れ直すまで使えません。",
            lines: [`消す量: ${formatBytes(trt.bytes)}`],
            confirmText: "消す",
            danger: true,
            request: { action: "remove", component: "trt-python" },
            busyText: "TensorRT を消しています",
            doneText: (bytes) =>
              `${formatBytes(bytes ?? trt.bytes)} を空けました。`,
          }),
        ),
    });
  }
  const rust = component("rust");
  if (rust) {
    result.push({
      key: "rust",
      label: "Rust 版エンジン本体",
      caption: rust.installed
        ? `kataribe-rs と TensorRT の DLL${l.rustVersion?.version ? `（版 ${l.rustVersion.version}）` : ""}。plan は下に分けて出しています。`
        : rust.canInstall
          ? "Rust 版エンジンを導入します（plan を含む）。"
          : "配布物がまだ公開されていないため、導入できません。",
      sizeText: rust.installed
        ? formatBytes(rust.bytes)
        : rust.approxInstallBytes > 0
          ? `plan 込みで約 ${formatBytes(rust.approxInstallBytes)}`
          : "—",
      installed: rust.installed,
      canInstall: rust.canInstall,
      update: rust.canInstall
        ? () => void act(() => updateRustEngine(store))
        : undefined,
      removeBlocked:
        backend.value === "rust"
          ? "使っているエンジンです。先に Python 版へ切り替えてください"
          : undefined,
      install: () =>
        void act(() =>
          performComponentAction(store, {
            title: "Rust 版エンジンを導入",
            message: `Rust 版エンジンを導入します（約 ${formatBytes(rust.approxInstallBytes)}）。切り替えは設定の「使うエンジン」から行います。`,
            confirmText: "導入する",
            request: { action: "install", component: "rust" },
            busyText: "Rust 版エンジンを導入しています",
            doneText: () => "導入しました。",
          }),
        ),
      remove: () =>
        void act(() =>
          performComponentAction(store, {
            title: "Rust 版エンジンを消す",
            message:
              "Rust 版エンジン本体と TensorRT の DLL を消します。plan は別に残ります。",
            lines: [`消す量: ${formatBytes(rust.bytes)}`],
            confirmText: "消す",
            danger: true,
            request: { action: "remove", component: "rust" },
            busyText: "Rust 版エンジンを消しています",
            doneText: (bytes) =>
              `${formatBytes(bytes ?? rust.bytes)} を空けました。`,
          }),
        ),
    });
  }
  for (const plan of l.rustPlans) {
    const shared = plan.id === "shared";
    result.push({
      key: `plan-${plan.id}`,
      label: shared
        ? "Rust 版の plan（共通）"
        : `Rust 版の plan: ${plan.label}`,
      caption: shared
        ? "コーデックなど、全モデルで使う plan です。"
        : "このモデル用の TensorRT plan です。消すと、このモデルは Rust 版で使えなくなります。",
      sizeText: formatBytes(plan.bytes),
      installed: true,
      removeBlocked:
        shared && backend.value === "rust"
          ? "使っているエンジンの共通 plan は消せません"
          : undefined,
      remove: () =>
        void act(() =>
          performComponentAction(store, {
            title: "plan を消す",
            message: `${shared ? "共通の plan" : `モデル「${plan.label}」の plan`}を消します。${shared ? "" : "使っているモデルなら、エンジンを起動し直します。"}`,
            lines: [`消す量: ${formatBytes(plan.bytes)}`],
            confirmText: "消す",
            danger: true,
            request: {
              action: "remove",
              component: "rust-plan",
              name: plan.id,
            },
            busyText: "plan を消しています",
            doneText: (bytes) =>
              `${formatBytes(bytes ?? plan.bytes)} を空けました。`,
          }),
        ),
    });
  }
  result.push({
    key: "uv-cache",
    label: "uv のキャッシュ",
    caption:
      "導入に使ったパッケージの控えです。消すと容量が空きますが、入れ直すときに取り直します。",
    sizeText: formatBytes(l.uvCacheBytes),
    installed: l.uvCacheBytes > 0,
    remove: () =>
      void act(() =>
        performComponentAction(store, {
          title: "uv のキャッシュを消す",
          message: "uv のキャッシュをすべて消します。",
          lines: [`消す量: ${formatBytes(l.uvCacheBytes)}`],
          confirmText: "消す",
          danger: true,
          request: { action: "remove", component: "uv-cache" },
          busyText: "キャッシュを消しています",
          doneText: (bytes) =>
            `${formatBytes(bytes ?? l.uvCacheBytes)} を空けました。`,
        }),
      ),
  });
  return result;
});
</script>

<style scoped lang="scss">
.entry-label {
  word-break: break-all;
}
</style>
