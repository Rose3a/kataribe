<!--
  コンポーネント（PyTorch・Python 用 TensorRT・Rust 版エンジン・Rust 版の plan・uv キャッシュ）の一覧。
  容量を確認して、インストール／削除する（処理は tools\components.ps1）。
-->
<template>
  <div class="components" data-testid="component-manager">
    <div class="row items-center q-gutter-x-sm q-mb-sm">
      <div class="text-caption col">
        <template v-if="list">
          合計容量 {{ formatBytes(totalBytes) }} · 使用中のエンジン:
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
        aria-label="一覧を更新"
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
            :label="item.installed ? 'インストール済み' : '未インストール'"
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
            label="削除"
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
            label="インストール"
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
    error.value = `コンポーネント一覧の取得に失敗しました: ${String(e)}`;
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
        "Python 版エンジン・話者学習・ASR タイムラインに必要です。Python 本体や MeCab などの共通環境は残りますが、削除すると新しいモデルの追加（Rust 版 plan の生成）や TensorRT 更新時に再インストールが必要になります。",
      sizeText: torch.installed
        ? formatBytes(torch.bytes)
        : `必要容量: 約 ${formatBytes(torch.approxInstallBytes)}`,
      installed: torch.installed,
      canInstall: torch.canInstall,
      removeBlocked:
        backend.value === "python"
          ? "現在使用中のエンジンに必要なため削除できません。先に Rust 版へ切り替えてください。"
          : undefined,
      install: () =>
        void act(() =>
          performComponentAction(store, {
            title: "PyTorch をインストール",
            message: `PyTorch をインストールします（約 ${formatBytes(torch.approxInstallBytes)}。数分から十数分かかります）。`,
            confirmText: "インストール",
            request: { action: "install", component: "pytorch" },
            busyText: "PyTorch をインストールしています",
            doneText: () => "PyTorch をインストールしました。",
          }),
        ),
      remove: () =>
        void act(() =>
          performComponentAction(store, {
            title: "PyTorch を削除",
            message:
              "PyTorch を削除して空き容量を増やします。話者学習と ASR タイムラインは使えなくなります。Python 版に切り替えるときは、その場で再インストールします。新しいモデルの追加や TensorRT の更新の際にも、PyTorch の再インストールが必要になります。",
            lines: [`削除される容量: ${formatBytes(torch.bytes)}`],
            confirmText: "削除",
            danger: true,
            purgeChoice:
              "uv のキャッシュに残っている PyTorch の wheel も削除する（残すと再インストールが速くなります）",
            request: { action: "remove", component: "pytorch" },
            busyText: "PyTorch を削除しています",
            doneText: (bytes) =>
              `${formatBytes(bytes ?? torch.bytes)} を解放しました。`,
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
        "Python 版の TensorRT（高速化）用です。Rust 版がインストールされている場合は、削除する前に Rust 版用の DLL を別途取得します。",
      sizeText: trt.installed
        ? formatBytes(trt.bytes)
        : `必要容量: 約 ${formatBytes(trt.approxInstallBytes)}`,
      installed: trt.installed,
      canInstall: trt.canInstall,
      install: () =>
        void act(() =>
          performComponentAction(store, {
            title: "TensorRT をインストール",
            message: `Python 版を NVIDIA の TensorRT で高速に推論するためのランタイムをインストールします（約 ${formatBytes(trt.approxInstallBytes)}）。インストール後にこの GPU 用の plan を生成するため数分かかり、エンジンを再起動します。`,
            confirmText: "インストール",
            request: { action: "install", component: "trt-python" },
            busyText: "TensorRT をインストールしています",
            doneText: () =>
              "TensorRT をインストールしました。設定の「Python 版の実行バックエンド」で NVIDIA / TensorRT を選べます。",
          }),
        ),
      remove: () =>
        void act(() =>
          performComponentAction(store, {
            title: "Python 用 TensorRT を削除",
            message:
              "Python 用の TensorRT を削除します。Python 版の「NVIDIA / TensorRT」は、再インストールするまで使えません。",
            lines: [`削除される容量: ${formatBytes(trt.bytes)}`],
            confirmText: "削除",
            danger: true,
            request: { action: "remove", component: "trt-python" },
            busyText: "TensorRT を削除しています",
            doneText: (bytes) =>
              `${formatBytes(bytes ?? trt.bytes)} を解放しました。`,
          }),
        ),
    });
  }
  const triton = component("triton-windows");
  if (triton) {
    result.push({
      key: "triton-windows",
      label: "Windows 用 Triton（win-triton）",
      caption:
        triton.note === "cuda-only"
          ? "NVIDIA CUDA 環境専用です。RTX 30 系以降で TensorRT の plan 変換なしに v5 モデル（特に W8A8）を高速推論するためのコンパイラです（MIT ライセンス）。"
          : "NVIDIA RTX 30 系以降で TensorRT の plan 変換なしに v5 モデル（特に W8A8）を高速推論するためのコンパイラです（MIT ライセンス）。導入すると「NVIDIA / CUDA (win-triton)」を選べます。",
      sizeText: triton.installed
        ? formatBytes(triton.bytes)
        : `必要容量: 約 ${formatBytes(triton.approxInstallBytes)}`,
      installed: triton.installed,
      canInstall: triton.canInstall,
      install: () =>
        void act(() =>
          performComponentAction(store, {
            title: "win-triton をインストール",
            message: `NVIDIA RTX 30 系以降で TensorRT の plan 変換なしに v5 モデル（特に W8A8）を高速推論するための triton-windows をインストールします（約 ${formatBytes(triton.approxInstallBytes)}、MIT ライセンス）。`,
            confirmText: "インストール",
            request: { action: "install", component: "triton-windows" },
            busyText: "win-triton をインストールしています",
            doneText: () =>
              "win-triton をインストールしました。設定の「Python 版の実行バックエンド」で NVIDIA / CUDA (win-triton) を選べます。",
          }),
        ),
      remove: () =>
        void act(() =>
          performComponentAction(store, {
            title: "win-triton を削除",
            message:
              "win-triton（triton-windows）とコンパイルキャッシュを削除します。Python 版の「NVIDIA / CUDA (win-triton)」は、再インストールするまで使えません。",
            lines: [`削除される容量: ${formatBytes(triton.bytes)}`],
            confirmText: "削除",
            danger: true,
            request: { action: "remove", component: "triton-windows" },
            busyText: "win-triton を削除しています",
            doneText: (bytes) =>
              `${formatBytes(bytes ?? triton.bytes)} を解放しました。`,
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
        ? `kataribe-rs 本体と TensorRT DLL${l.rustVersion?.version ? `（v${l.rustVersion.version}）` : ""}。plan ファイルは下の項目で個別に管理しています。`
        : rust.canInstall
          ? "Rust 版エンジン本体と TensorRT plan をインストールします。"
          : rust.note === "pytorch-required"
            ? "インストールには PyTorch が必要です（先に PyTorch をインストールしてください）。"
            : "リリースファイルがまだ公開されていないため、インストールできません。",
      sizeText: rust.installed
        ? formatBytes(rust.bytes)
        : rust.approxInstallBytes > 0
          ? `約 ${formatBytes(rust.approxInstallBytes)}（plan 含む）`
          : "—",
      installed: rust.installed,
      canInstall: rust.canInstall,
      update:
        rust.canInstall || rust.note === "pytorch-required"
          ? () => void act(() => updateRustEngine(store))
          : undefined,
      removeBlocked:
        backend.value === "rust"
          ? "現在使用中のエンジンのため削除できません。先に Python 版へ切り替えてください。"
          : undefined,
      install: () =>
        void act(() =>
          performComponentAction(store, {
            title: "Rust 版エンジンをインストール",
            message: `Rust 版エンジンをインストールします（約 ${formatBytes(rust.approxInstallBytes)}）。切り替えは設定の「使用エンジン」から行います。`,
            confirmText: "インストール",
            request: { action: "install", component: "rust" },
            busyText: "Rust 版エンジンをインストールしています",
            doneText: () => "インストールしました。",
          }),
        ),
      remove: () =>
        void act(() =>
          performComponentAction(store, {
            title: "Rust 版エンジンを削除",
            message:
              "Rust 版エンジン本体と TensorRT DLL を削除します。plan ファイルは削除されずに残ります。",
            lines: [`削除される容量: ${formatBytes(rust.bytes)}`],
            confirmText: "削除",
            danger: true,
            request: { action: "remove", component: "rust" },
            busyText: "Rust 版エンジンを削除しています",
            doneText: (bytes) =>
              `${formatBytes(bytes ?? rust.bytes)} を解放しました。`,
          }),
        ),
    });
  }
  const modelPlanCount = l.rustPlans.filter((p) => p.id !== "shared").length;
  for (const plan of l.rustPlans) {
    const shared = plan.id === "shared";
    result.push({
      key: `plan-${plan.id}`,
      label: shared
        ? "Rust 版の plan（共通）"
        : `Rust 版の plan: ${plan.label}`,
      caption: shared
        ? "コーデックなど、全モデルで共通して使う plan です。"
        : "このモデル用の TensorRT plan です。削除すると、このモデルは Rust 版で使えなくなります。",
      sizeText: formatBytes(plan.bytes),
      installed: true,
      removeBlocked:
        shared && backend.value === "rust"
          ? "使用中のエンジンの共通 plan は削除できません。"
          : !shared && backend.value === "rust" && modelPlanCount <= 1
            ? "Rust 版エンジンで使用できるモデル plan が他にないため削除できません。先に Python 版へ切り替えてください。"
            : undefined,
      remove: () =>
        void act(() =>
          performComponentAction(store, {
            title: "plan を削除",
            message: `${shared ? "共通の plan" : `モデル「${plan.label}」の plan`}を削除します。${backend.value === "rust" ? "削除後にエンジンを再起動します。" : ""}`,
            lines: [`削除される容量: ${formatBytes(plan.bytes)}`],
            confirmText: "削除",
            danger: true,
            request: {
              action: "remove",
              component: "rust-plan",
              name: plan.id,
            },
            busyText: "plan を削除しています",
            doneText: (bytes) =>
              `${formatBytes(bytes ?? plan.bytes)} を解放しました。`,
          }),
        ),
    });
  }
  result.push({
    key: "uv-cache",
    label: "uv のキャッシュ",
    caption:
      "インストール時にダウンロードしたパッケージのキャッシュです。削除すると空き容量が増えますが、再インストール時に再ダウンロードされます。",
    sizeText: formatBytes(l.uvCacheBytes),
    installed: l.uvCacheBytes > 0,
    remove: () =>
      void act(() =>
        performComponentAction(store, {
          title: "uv のキャッシュを削除",
          message: "uv のキャッシュをすべて削除します。",
          lines: [`削除される容量: ${formatBytes(l.uvCacheBytes)}`],
          confirmText: "削除",
          danger: true,
          request: { action: "remove", component: "uv-cache" },
          busyText: "キャッシュを削除しています",
          doneText: (bytes) =>
            `${formatBytes(bytes ?? l.uvCacheBytes)} を解放しました。`,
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
