/**
 * エンジンの切り替え（Python 版 / Rust 版）と、コンポーネント（PyTorch・TensorRT・Rust 版）のインストール・削除を案内する。
 * 1 つのダイアログ（EngineFlowDialog）の中で、確認 → 進捗 → 結果 の順に進める。
 *
 * 仕様：
 * - Rust 版が未インストールなら、確認のうえその場でインストールし、切り替えて動作確認（種別確認とテスト合成）を行う。
 * - PyTorch を削除した状態で Python 版へ戻すときは、その場で再インストールする。
 * - 動作確認に失敗した場合、PyTorch が残っていれば Python 版へ戻す。
 * - NVIDIA TensorRT の利用・ダウンロード前には、使用許諾へのリンクとチェックボックスで同意を得る。
 */
import { Dialog } from "quasar";
import EngineFlowDialog from "./EngineFlowDialog.vue";
import {
  activeFlowView,
  createFlowView,
  type EngineFlowView,
} from "./flowView";
import { irodoriBackendInfo, isEngineOutdated } from "@/domain/irodori";
import { showAlertDialog } from "@/components/Dialog/Dialog";
import type { Store } from "@/store";
import type {
  ComponentActionRequest,
  ComponentJobResult,
  ComponentRow,
  ComponentsList,
} from "@/type/preload";

export function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(0)} MB`;
  return `${Math.round(bytes / 1e3)} KB`;
}

/** 容量が分からない（0）ときは「約」を付けずに伝える。 */
function approx(bytes: number): string {
  return bytes > 0 ? `約 ${formatBytes(bytes)}` : "数 GB";
}

const ERROR_TEXT: Record<string, string> = {
  "rust-source-missing":
    "Rust 版のリリースファイルがまだ公開されていないため、インストールできません。",
  "rust-plans-missing":
    "このバージョンでは Rust 版用の plan（TensorRT 最適化ファイル）が用意されていないため、インストールできません。",
  "engine-running":
    "エンジンが起動中のため処理できませんでした。少し待ってからもう一度お試しください。",
  "uv-missing": "パッケージ管理ツール（uv）を用意できませんでした。",
  "venv-missing":
    "Python の環境が見つかりません。kataribe.exe から初回セットアップをやり直してください。",
  "trt-fetch-unsupported":
    "この Rust 版エンジンは TensorRT ランタイムを取得できません。",
  "trt-fetch-failed": "TensorRT ランタイムの取得に失敗しました。",
  "pytorch-required":
    "Rust 版のインストールには PyTorch が必要です（この PC でモデルを変換し、GPU 用の最適化ファイルを作成するため）。先に「モデル・キャッシュの容量とコンポーネント管理」から PyTorch をインストールしてください。",
  "cuda-required": "Rust 版には NVIDIA GPU と CUDA 版の PyTorch が必要です。",
  "trt-license-required":
    "NVIDIA TensorRT の使用許諾への同意が必要です。もう一度操作して、同意してください。",
  "remove-failed": "削除できないファイルがありました。",
  "install-failed": "処理に失敗しました。",
  "bad-argument": "指定が正しくありません。",
};

export function describeComponentError(result: ComponentJobResult): string {
  const base = ERROR_TEXT[result.errorCode ?? ""] ?? "処理に失敗しました。";
  return result.errorMessage ? `${base}\n詳細: ${result.errorMessage}` : base;
}

/** すでに案内のダイアログが開いているときは、重ねて開かない。 */
function flowBusy(): boolean {
  return activeFlowView.value != undefined;
}

function openFlow(view: EngineFlowView) {
  activeFlowView.value = view;
  const api = Dialog.create({ component: EngineFlowDialog });
  return {
    hide: () => {
      api.hide();
      if (activeFlowView.value === view) activeFlowView.value = undefined;
    },
  };
}

/** ボタンを出して、押されたボタンの番号を返す。 */
function ask(
  view: EngineFlowView,
  buttons: EngineFlowView["buttons"],
): Promise<number> {
  return new Promise<number>((resolve) => {
    view.progress = undefined;
    view.buttons = buttons;
    view.resolve = (index) => {
      view.buttons = [];
      view.resolve = undefined;
      resolve(index);
    };
  });
}

function showBusy(view: EngineFlowView, text: string) {
  view.buttons = [];
  view.progress = { percent: 0, text, log: "" };
}

function row(list: ComponentsList, id: ComponentRow["id"]): ComponentRow {
  const found = list.components.find((c) => c.id === id);
  if (found == undefined)
    throw new Error(`コンポーネント一覧に ${id} がありません`);
  return found;
}

async function restartEngines(store: Store) {
  await store.actions.RESTART_ENGINES({ engineIds: store.state.engineIds });
}

/**
 * tools\components.ps1 の進捗（PowerShell 5.1 の文字コードを避けて英語で出している）を日本語にする。
 * 表にないもの（エクスポートの STEP や TensorRT 取得の進捗など、元から日本語のもの）はそのまま出す。
 */
const PROGRESS_TEXT: Record<string, string> = {
  "Installing uv": "uv をインストールしています",
  "Downloading and installing packages":
    "パッケージをダウンロード・インストールしています",
  "Downloading the model": "モデルをダウンロードしています",
  "Collecting runtime notices": "ライセンス情報を集めています",
  "Checking torch": "PyTorch の動作を確認しています",
  "Removing PyTorch packages": "PyTorch を削除しています",
  "Deleting the downloaded wheels from the uv cache":
    "uv のキャッシュから wheel を削除しています",
  "Installing TensorRT for Python":
    "Python 用 TensorRT をインストールしています",
  "Building the TensorRT plans for this GPU":
    "この GPU 用の TensorRT plan を生成しています",
  "Fetching the TensorRT DLLs for the Rust engine":
    "Rust 版エンジン用の TensorRT DLL を取得しています",
  "Removing TensorRT packages": "TensorRT を削除しています",
  "Fetching the tokenizer": "トークナイザーを取得しています",
  "Checking the model": "モデルを確認しています",
  "Exporting the model parts": "モデルをエクスポートしています",
  "Exporting the DiT": "DiT をエクスポートしています",
  "Exporting the audio decoder": "音声デコーダをエクスポートしています",
  "Exporting the reference audio encoder":
    "参照音声エンコーダをエクスポートしています",
  "Exporting the watermark": "電子透かしをエクスポートしています",
  "Converting voice latents": "声づくりで保存した音声データを変換しています",
  "Placing the plans": "plan を配置しています",
  "Downloading the Rust engine": "Rust 版エンジンをダウンロードしています",
  "Copying the engine": "エンジンをコピーしています",
  "TensorRT DLLs are already available (shared)":
    "TensorRT DLL はインストール済みのものを共有します",
  "Fetching the TensorRT DLLs": "TensorRT DLL を取得しています",
  "The existing plans are compatible; they are kept":
    "現在の plan はそのまま利用できます",
  "Removing the Rust engine": "Rust 版エンジンを削除しています",
  "Cleaning the uv cache": "uv のキャッシュを削除しています",
  Done: "完了しました",
};
function localizeProgress(text: string): string {
  const exact = PROGRESS_TEXT[text];
  if (exact != undefined) return exact;
  const torch = /^Installing PyTorch \((.+)\)$/.exec(text);
  if (torch != null) return `PyTorch（${torch[1]}）をインストールしています`;
  return text;
}

/** 部品の処理を走らせ、進み具合をダイアログに映す。エンジンを止めた場合は終わってから起動し直す。 */
async function runJob(
  store: Store,
  view: EngineFlowView,
  request: ComponentActionRequest,
  text: string,
): Promise<ComponentJobResult> {
  showBusy(view, text);
  const timer = setInterval(() => {
    void window.backend
      .getComponentJob()
      .then((job) => {
        if (!job.running || view.progress == undefined) return;
        view.progress = {
          percent: job.percent,
          text: localizeProgress(job.text) || text,
          log: job.log,
        };
      })
      .catch(() => undefined);
  }, 700);
  let result: ComponentJobResult;
  try {
    result = await window.backend.runComponentAction(request);
  } finally {
    clearInterval(timer);
  }
  if (result.engineStopped) {
    showBusy(view, "エンジンを再起動しています");
    await restartEngines(store);
  }
  return result;
}

function rustMismatchMessage(version?: string): string {
  const appVersion = import.meta.env.VITE_APP_VERSION;
  const rustVer = version ? `（v${version.replace(/^v/i, "")}）` : "";
  const editorVer = appVersion ? `（v${appVersion}）` : "";
  return `Rust 版エンジン${rustVer}はバージョンが異なるため、このバージョンのエディタ${editorVer}では使用できません。Python 版エンジンを使用してください。`;
}

/** 使うエンジンの種類と、短い合成 1 回で動作を確かめる。 */
async function verifyEngine(
  store: Store,
  backend: "python" | "rust",
): Promise<string | undefined> {
  const engineId = store.state.engineIds[0];
  if (store.state.engineStates[engineId] !== "READY")
    return "エンジンが起動しませんでした。";
  if (irodoriBackendInfo.value.backend !== backend)
    return "起動したエンジンが選択したものと一致しませんでした。";
  if (isEngineOutdated(irodoriBackendInfo.value))
    return rustMismatchMessage(irodoriBackendInfo.value.version);
  try {
    const instance = await store.actions.INSTANTIATE_ENGINE_CONNECTOR({
      engineId,
    });
    const speakers = await instance.invoke("speakers")({});
    const styleId = speakers[0]?.styles[0]?.id;
    if (styleId == undefined)
      return "話者一覧を取得できませんでした（一覧が空です）。";
    const audioQuery = await instance.invoke("audioQuery")({
      text: "こんにちは",
      speaker: styleId,
    });
    const blob = await instance.invoke("synthesis")({
      audioQuery,
      speaker: styleId,
    });
    if (blob.size < 1000) return "テスト合成の音声データが空でした。";
  } catch (e) {
    return `テスト合成に失敗しました: ${e instanceof Error ? e.message : String(e)}`;
  }
  return undefined;
}

/** TensorRT をダウンロードする前に、NVIDIA の使用許諾（リンク先の原文）への同意をもらう。同意したら true。 */
async function askTrtConsent(
  view: EngineFlowView,
  list: ComponentsList,
  downloadBytes: number,
): Promise<boolean> {
  view.message =
    downloadBytes > 0
      ? `NVIDIA TensorRT を NVIDIA の公式サーバーから約 ${formatBytes(downloadBytes)} ダウンロードします。ライセンスの正式な内容は、リンク先の原文をご確認ください。`
      : `Rust 版エンジンは NVIDIA TensorRT を使用します（この PC にインストール済みの Python 版 TensorRT を共有するため、追加のダウンロードは行いません）。ライセンスの正式な内容は、リンク先の原文をご確認ください。`;
  view.lines = [];
  view.links = [
    {
      text: `NVIDIA TensorRT のライセンス契約（原文・英語）`,
      url: list.trtLicense.url,
    },
  ];
  view.checkbox = {
    label: "NVIDIA TensorRT の使用許諾に同意します",
    checked: false,
  };
  const answer = await ask(view, [
    { text: "キャンセル" },
    {
      text: downloadBytes > 0 ? "ダウンロードして続ける" : "同意して続ける",
      variant: "primary",
      needsCheck: true,
    },
  ]);
  const agreed = answer === 1 && view.checkbox.checked;
  view.links = undefined;
  view.checkbox = undefined;
  return agreed;
}

/** この操作が TensorRT のダウンロードを伴い、まだ同意していないか。伴うなら、おおよそのダウンロード量（バイト）。 */
function trtConsentNeeded(
  list: ComponentsList,
  request: ComponentActionRequest,
): number | undefined {
  if (list.trtLicense.accepted) return undefined;
  if (request.action === "install" && request.component === "trt-python")
    return row(list, "trt-python").approxInstallBytes;
  // 使用許諾は使うことにもかかる：Python 版の DLL を共有してダウンロードしないときも聞く（0 バイト）
  if (request.action === "install" && request.component === "rust")
    return list.rustNeedsTrtDownload ? 550e6 : 0;
  if (request.action === "remove" && request.component === "trt-python")
    return row(list, "rust").installed && list.rustOwnTrtMissing
      ? 550e6
      : undefined;
  return undefined;
}

/** 結果を見せて閉じるボタンだけを出す。 */
async function say(view: EngineFlowView, title: string, message: string) {
  view.title = title;
  view.message = message;
  view.lines = [];
  view.checkbox = undefined;
  await ask(view, [{ text: "閉じる", variant: "primary" }]);
}

/** Python 版へ。PyTorch が無ければ、確認してその場で入れ直す。成功したら true。 */
async function switchToPythonIn(
  store: Store,
  view: EngineFlowView,
): Promise<boolean> {
  view.title = "Python 版エンジンに切り替え";
  view.lines = [];
  view.checkbox = undefined;
  const list = await window.backend.listComponents();
  const torch = row(list, "pytorch");
  if (!torch.installed) {
    view.message = `Python 版には PyTorch が必要です。再インストールしてから切り替えます（ダウンロードと空き容量が${approx(torch.approxInstallBytes)}必要です。所要時間は数分〜十数分です）。`;
    const answer = await ask(view, [
      { text: "キャンセル" },
      { text: "再インストールして切り替える", variant: "primary" },
    ]);
    if (answer !== 1) return false;
    const result = await runJob(
      store,
      view,
      { action: "install", component: "pytorch" },
      "PyTorch をインストールしています",
    );
    if (!result.ok) {
      await say(
        view,
        "PyTorch の再インストールに失敗しました",
        describeComponentError(result),
      );
      return false;
    }
  }
  showBusy(view, "Python 版エンジンを起動しています");
  await window.backend.setEngineBackend("python");
  await restartEngines(store);
  const problem = await verifyEngine(store, "python");
  if (problem != undefined) {
    await say(view, "Python 版エンジンに切り替えられませんでした", problem);
    return false;
  }
  return true;
}

/** Python 版に切り替える（設定・理由の「Python 版に切り替える」ボタンから）。 */
export async function switchToPython(store: Store): Promise<boolean> {
  if (flowBusy()) return false;
  const view = createFlowView("Python 版エンジンに切り替え");
  const flow = openFlow(view);
  showBusy(view, "コンポーネントの状態を確認しています");
  try {
    const ok = await switchToPythonIn(store, view);
    if (ok)
      await say(
        view,
        "Python 版エンジンに切り替えました",
        "動作を確認しました。",
      );
    return ok;
  } catch (e) {
    await say(view, "切り替えられませんでした", String(e));
    return false;
  } finally {
    flow.hide();
  }
}

/** Rust 版に切り替える。未導入なら導入から。成功したら true。 */
export async function switchToRust(store: Store): Promise<boolean> {
  if (flowBusy()) return false;
  const view = createFlowView("Rust 版エンジンに切り替え");
  const flow = openFlow(view);
  showBusy(view, "コンポーネントの状態を確認しています");
  try {
    const info = await window.backend.getEngineBackend();
    if (!info.rustAvailable) {
      const list = await window.backend.listComponents();
      const rust = row(list, "rust");
      if (!rust.canInstall) {
        await say(
          view,
          "Rust 版エンジンをインストールできません",
          rust.note === "pytorch-required"
            ? ERROR_TEXT["pytorch-required"]
            : ERROR_TEXT["rust-source-missing"],
        );
        return false;
      }
      if (
        list.rustSourceVersion != null &&
        isEngineOutdated({
          backend: "rust",
          compat: list.rustSourceVersion.compat,
        })
      ) {
        await say(
          view,
          "Rust 版エンジンを使用できません",
          rustMismatchMessage(list.rustSourceVersion.version),
        );
        return false;
      }
      view.message =
        "Rust 版エンジン（Nightly 版）をインストールして切り替えます。";
      view.lines = [
        "この PC の PyTorch で使用中のモデルを変換し、GPU 用の TensorRT plan を生成します（所要時間: 約 10 分）。",
        `一時ファイルを含め、約 ${formatBytes(rust.approxInstallBytes)} の空き容量が必要です。`,
        "インストール後も、Python 版エンジンはそのまま残ります。",
      ];
      const answer = await ask(view, [
        { text: "キャンセル" },
        { text: "インストールして切り替える", variant: "primary" },
      ]);
      view.lines = [];
      if (answer !== 1) return false;
      const needsConsent = trtConsentNeeded(list, {
        action: "install",
        component: "rust",
      });
      if (needsConsent != undefined) {
        if (!(await askTrtConsent(view, list, needsConsent))) return false;
      }
      const result = await runJob(
        store,
        view,
        {
          action: "install",
          component: "rust",
          acceptTrtLicense: needsConsent != undefined || undefined,
        },
        "Rust 版エンジンをインストールしています",
      );
      if (!result.ok) {
        await say(
          view,
          "Rust 版エンジンのインストールに失敗しました",
          describeComponentError(result),
        );
        return false;
      }
    }
    if (info.rustAvailable) {
      const list = await window.backend.listComponents();
      if (
        list.rustVersion != null &&
        isEngineOutdated({
          backend: "rust",
          compat: list.rustVersion.compat,
        })
      ) {
        await say(
          view,
          "Rust 版エンジンを使用できません",
          rustMismatchMessage(list.rustVersion.version),
        );
        return false;
      }
      // 前の版で同意を聞かずに導入された Rust 版：使う前に一度だけ聞いて記録する
      if (!list.trtLicense.accepted) {
        if (!(await askTrtConsent(view, list, 0))) return false;
        await window.backend.runComponentAction({
          action: "accept-trt-license",
          component: "rust",
        });
      }
    }
    showBusy(view, "Rust 版エンジンを起動しています");
    await window.backend.setEngineBackend("rust");
    await restartEngines(store);
    // 起動直後にクラッシュして main / 制御サーバー側がフォールバック通知を残していたら、ここで回収して二重ダイアログを防ぐ
    const afterStart = await window.backend.getEngineBackend();
    if (afterStart.fallbackNotice != undefined) {
      const notice = afterStart.fallbackNotice;
      await window.backend.ackEngineFallback();
      if (notice.switchedToPython) {
        showBusy(view, "Python 版エンジンに戻しています");
        const engineIds = store.state.engineIds;
        if (engineIds.some((id) => store.state.engineStates[id] !== "READY")) {
          await store.actions.PULL_ENGINE_INFOS({ engineIds });
          for (const engineId of engineIds)
            store.mutations.SET_ENGINE_STATE({
              engineId,
              engineState: "STARTING",
            });
          await store.actions.POST_ENGINE_START({ engineIds });
        }
        await say(
          view,
          "Rust 版エンジンを使用できませんでした",
          `${notice.reason}\nPython 版に戻しました。`,
        );
      } else {
        await say(
          view,
          "Rust 版エンジンを使用できませんでした",
          `${notice.reason}\nPyTorch が未インストールのため Python 版へ戻せません。設定の「使用エンジン」から再インストールしてください。`,
        );
      }
      return false;
    }
    const problem = await verifyEngine(store, "rust");
    if (problem != undefined) {
      const after = await window.backend.getEngineBackend();
      if (after.pytorchPresent) {
        showBusy(view, "Python 版エンジンに戻しています");
        await window.backend.setEngineBackend("python");
        await restartEngines(store);
        await say(
          view,
          "Rust 版エンジンを使用できませんでした",
          `${problem}\nPython 版に戻しました。`,
        );
      } else {
        await say(
          view,
          "Rust 版エンジンを使用できませんでした",
          `${problem}\nPyTorch が未インストールのため Python 版へ戻せません。設定の「使用エンジン」から再インストールしてください。`,
        );
      }
      return false;
    }
    await say(view, "Rust 版エンジンに切り替えました", "動作を確認しました。");
    return true;
  } catch (e) {
    await say(view, "切り替えられませんでした", String(e));
    return false;
  } finally {
    flow.hide();
  }
}

export type ComponentActionOptions = {
  title: string;
  /** 確認の文。 */
  message: string;
  lines?: string[];
  confirmText: string;
  danger?: boolean;
  /** 消すとき、uv のキャッシュも消すか選ばせる（PyTorch）。 */
  purgeChoice?: string;
  request: ComponentActionRequest;
  busyText: string;
  doneText: (bytes: number | undefined) => string;
};

/** 容量の画面から、1 つの部品を確認つきで入れる／消す。 */
export async function performComponentAction(
  store: Store,
  options: ComponentActionOptions,
): Promise<boolean> {
  if (flowBusy()) return false;
  const view = createFlowView(options.title);
  view.message = options.message;
  view.lines = options.lines ?? [];
  if (options.purgeChoice != undefined)
    view.checkbox = { label: options.purgeChoice, checked: false };
  const flow = openFlow(view);
  try {
    const answer = await ask(view, [
      { text: "キャンセル", variant: options.danger ? "primary" : "default" },
      {
        text: options.confirmText,
        variant: options.danger ? "danger" : "primary",
      },
    ]);
    if (answer !== 1) return false;
    const request: ComponentActionRequest = {
      ...options.request,
      purgeCache: view.checkbox?.checked === true || undefined,
    };
    view.checkbox = undefined;
    view.lines = [];
    // TensorRT をダウンロードする操作は、NVIDIA の使用許諾に同意してから
    const list = await window.backend.listComponents();
    const needsConsent = trtConsentNeeded(list, request);
    if (needsConsent != undefined) {
      if (!(await askTrtConsent(view, list, needsConsent))) return false;
      request.acceptTrtLicense = true;
    }
    const result = await runJob(store, view, request, options.busyText);
    if (!result.ok) {
      await say(
        view,
        `${options.title}に失敗しました`,
        describeComponentError(result),
      );
      return false;
    }
    await say(view, options.title, options.doneText(result.bytes));
    return true;
  } catch (e) {
    await say(view, "処理できませんでした", String(e));
    return false;
  } finally {
    flow.hide();
  }
}

/**
 * Rust 版が起動に失敗したときの知らせ（main が残した fallbackNotice）を見せる。
 * PyTorch が残っていれば Python 版へ自動で戻っているので、エンジンを起動し直す。
 * 無いときは「PyTorch を入れ直して戻す」を出す。
 */
export async function handleEngineFallback(store: Store): Promise<boolean> {
  // 切り替え・更新などのフローダイアログがすでに開いている場合はそちらで処理する
  if (flowBusy()) return false;
  const info = await window.backend.getEngineBackend();
  const notice = info.fallbackNotice;
  if (notice == undefined) return false;
  await window.backend.ackEngineFallback();
  const view = createFlowView("Rust 版エンジンを起動できませんでした");
  const flow = openFlow(view);
  try {
    if (notice.switchedToPython) {
      view.message = "Python 版エンジンに戻しています。";
      view.lines = [`理由: ${notice.reason}`];
      showBusy(view, "Python 版エンジンを起動しています");
      // 起動し直しは main がやっている。起動するのを待つだけ（起動済みなら何もしない）
      const engineIds = store.state.engineIds;
      if (engineIds.some((id) => store.state.engineStates[id] !== "READY")) {
        await store.actions.PULL_ENGINE_INFOS({ engineIds });
        for (const engineId of engineIds)
          store.mutations.SET_ENGINE_STATE({
            engineId,
            engineState: "STARTING",
          });
        await store.actions.POST_ENGINE_START({ engineIds });
      }
      view.message =
        "Rust 版エンジンを起動できなかったため、Python 版に戻しました。設定の「使用エンジン」から、もう一度 Rust 版を選べます。";
      await ask(view, [{ text: "閉じる", variant: "primary" }]);
    } else {
      view.message =
        "PyTorch が削除されているため、Python 版へ自動で戻せませんでした。PyTorch を再インストールすると Python 版に戻せます。";
      view.lines = [`理由: ${notice.reason}`];
      const answer = await ask(view, [
        { text: "閉じる" },
        { text: "PyTorch を再インストールして戻す", variant: "primary" },
      ]);
      if (answer === 1) {
        view.lines = [];
        await switchToPythonIn(store, view);
      }
    }
    return true;
  } finally {
    flow.hide();
  }
}

/**
 * Rust 版エンジンを更新する。plan の形式・エクスポート版・TensorRT が変わっていれば plan も
 * 再生成する（約 10 分、PyTorch が必要。未インストールなら再インストールしてから実行）。互換な plan と DLL は残す。
 */
export async function updateRustEngine(store: Store): Promise<boolean> {
  if (flowBusy()) return false;
  const view = createFlowView("Rust 版エンジンを更新");
  const flow = openFlow(view);
  showBusy(view, "コンポーネントの状態を確認しています");
  try {
    const list = await window.backend.listComponents();
    const rust = row(list, "rust");
    const torch = row(list, "pytorch");
    if (!rust.canInstall && rust.note !== "pytorch-required") {
      await say(view, "更新できません", ERROR_TEXT["rust-source-missing"]);
      return false;
    }
    if (
      list.rustSourceVersion != null &&
      isEngineOutdated({
        backend: "rust",
        compat: list.rustSourceVersion.compat,
      })
    ) {
      await say(
        view,
        "更新できません",
        rustMismatchMessage(list.rustSourceVersion.version),
      );
      return false;
    }
    const stale = list.rustPlansStale;
    view.message = stale
      ? `Rust 版エンジンを更新します。互換性の変更により TensorRT plan の再生成が必要です（所要時間: 約 10 分${torch.installed ? "" : "。PyTorch が未インストールのため、先に PyTorch を再インストールします"}）。`
      : "Rust 版エンジン本体を更新します。現在の TensorRT plan はそのまま利用できるため、再生成は不要です。";
    const answer = await ask(view, [
      { text: "キャンセル" },
      { text: "更新する", variant: "primary" },
    ]);
    if (answer !== 1) return false;
    const needsConsent = trtConsentNeeded(list, {
      action: "install",
      component: "rust",
    });
    if (needsConsent != undefined) {
      if (!(await askTrtConsent(view, list, needsConsent))) return false;
    }
    if (stale && !torch.installed) {
      const r = await runJob(
        store,
        view,
        { action: "install", component: "pytorch" },
        "PyTorch を再インストールしています",
      );
      if (!r.ok) {
        await say(
          view,
          "PyTorch の再インストールに失敗しました",
          describeComponentError(r),
        );
        return false;
      }
    }
    const result = await runJob(
      store,
      view,
      {
        action: "install",
        component: "rust",
        acceptTrtLicense: needsConsent != undefined || undefined,
      },
      "Rust 版エンジンを更新しています",
    );
    if (!result.ok) {
      await say(view, "更新できませんでした", describeComponentError(result));
      return false;
    }
    await say(
      view,
      "Rust 版エンジンを更新しました",
      stale ? "plan も再生成しました。" : "実行ファイル（exe）を更新しました。",
    );
    return true;
  } catch (e) {
    await say(view, "更新できませんでした", String(e));
    return false;
  } finally {
    flow.hide();
  }
}

/**
 * 接続した Rust 版エンジンが、このエディタより古い互換番号なら使用させず Python 版へ戻す（Python 版には出さない）。
 * 互換なエンジンで続行できるなら true、戻せなければ false。
 */
export async function checkEngineCompat(store: Store): Promise<boolean> {
  if (!isEngineOutdated(irodoriBackendInfo.value)) return true;
  await showAlertDialog({
    title: "Rust 版エンジンのバージョンが合いません",
    message: `${rustMismatchMessage(irodoriBackendInfo.value.version)}\nPython 版エンジンに切り替えます。`,
    ok: "Python 版に切り替える",
  });
  return await switchToPython(store);
}
