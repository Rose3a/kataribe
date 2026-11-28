/**
 * エンジンの切り替え（Python 版 / Rust 版）と、部品（PyTorch・TensorRT・Rust 版）の導入・削除の案内。
 * 1 つのダイアログ（EngineFlowDialog）の中で、確認 → 進捗 → 結果 と進める。
 *
 * 流れの約束：
 * - Rust 版が未導入なら、確認のうえその場で導入し、切り替えて動作確認（種類と短い合成）をする。
 *   動いたら、PyTorch を消して容量を空けるか聞く（既定は消さない）。
 * - PyTorch を消してある状態で Python 版に戻す・学習を使うときは、その場で入れ直す。
 * - 動作確認に失敗したら、PyTorch が残っていれば Python 版に戻す。
 * - 初回（どちらのエンジンも未導入）は、起動を試みる前に使うエンジンを選んでもらい、選んだ方だけ導入する。
 * - NVIDIA の TensorRT をダウンロードする前には、使用許諾へのリンクとチェックボックスで同意をもらう。
 */
import { Dialog } from "quasar";
import EngineFlowDialog from "./EngineFlowDialog.vue";
import {
  activeFlowView,
  createFlowView,
  type EngineFlowView,
} from "./flowView";
import { irodoriBackendInfo } from "@/domain/irodori";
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
    "Rust 版の配布物がまだ公開されていないため、導入できません。",
  "rust-plans-missing":
    "この版では Rust 版用の plan（TensorRT の実行計画）が用意されていないため、導入できません。",
  "engine-running":
    "エンジンがまだ動いているため処理できませんでした。少し待ってからもう一度お試しください。",
  "uv-missing": "パッケージ管理ツール（uv）を用意できませんでした。",
  "venv-missing":
    "Python の環境が見つかりません。kataribe.exe から初回セットアップをやり直してください。",
  "trt-fetch-unsupported":
    "この Rust 版エンジンは TensorRT の部品を取得できません。",
  "trt-fetch-failed": "TensorRT の部品を取得できませんでした。",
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
  if (found == undefined) throw new Error(`部品の一覧に ${id} がありません`);
  return found;
}

async function restartEngines(store: Store) {
  await store.actions.RESTART_ENGINES({ engineIds: store.state.engineIds });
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
          text: job.text || text,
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
    showBusy(view, "エンジンを起動し直しています");
    await restartEngines(store);
  }
  return result;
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
    return "起動したエンジンの種類が選んだものと違います。";
  try {
    const instance = await store.actions.INSTANTIATE_ENGINE_CONNECTOR({
      engineId,
    });
    const speakers = await instance.invoke("speakers")({});
    const styleId = speakers[0]?.styles[0]?.id;
    if (styleId == undefined) return "話者の一覧が空でした。";
    const audioQuery = await instance.invoke("audioQuery")({
      text: "こんにちは",
      speaker: styleId,
    });
    const blob = await instance.invoke("synthesis")({
      audioQuery,
      speaker: styleId,
    });
    if (blob.size < 1000) return "合成した音声が空でした。";
  } catch (e) {
    return `短い合成に失敗しました: ${e instanceof Error ? e.message : String(e)}`;
  }
  return undefined;
}

/** TensorRT をダウンロードする前に、NVIDIA の使用許諾（リンク先の原文）への同意をもらう。同意したら true。 */
async function askTrtConsent(
  view: EngineFlowView,
  list: ComponentsList,
  downloadBytes: number,
): Promise<boolean> {
  view.message = `NVIDIA TensorRT を NVIDIA の公式サーバーから${downloadBytes > 0 ? `約 ${formatBytes(downloadBytes)} ` : ""}ダウンロードします。正式な内容はリンク先の原文です。`;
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
    { text: "やめる" },
    { text: "ダウンロードして続ける", variant: "primary", needsCheck: true },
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
  if (request.action === "install" && request.component === "rust")
    return list.rustNeedsTrtDownload ? 550e6 : undefined;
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
    view.message = `Python 版には PyTorch の部品が必要です。入れ直して切り替えます（${approx(torch.approxInstallBytes)}のダウンロードとディスク容量。数分から十数分かかります）。`;
    const answer = await ask(view, [
      { text: "やめる" },
      { text: "入れ直して切り替える", variant: "primary" },
    ]);
    if (answer !== 1) return false;
    const result = await runJob(
      store,
      view,
      { action: "install", component: "pytorch" },
      "PyTorch を入れています",
    );
    if (!result.ok) {
      await say(
        view,
        "PyTorch を入れ直せませんでした",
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
  const view = createFlowView("Python 版エンジンに切り替え");
  const flow = openFlow(view);
  showBusy(view, "部品の状態を確認しています");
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
  const view = createFlowView("Rust 版エンジンに切り替え");
  const flow = openFlow(view);
  showBusy(view, "部品の状態を確認しています");
  try {
    const info = await window.backend.getEngineBackend();
    if (!info.rustAvailable) {
      const list = await window.backend.listComponents();
      const rust = row(list, "rust");
      if (!rust.canInstall) {
        await say(
          view,
          "Rust 版エンジンを導入できません",
          ERROR_TEXT["rust-source-missing"],
        );
        return false;
      }
      view.message = `Rust 版エンジン（Nightly 版）を導入して切り替えます。${approx(rust.approxInstallBytes)}のディスク容量を使い、数分かかることがあります。導入しても、今の Python 版は消えません。`;
      const answer = await ask(view, [
        { text: "やめる" },
        { text: "導入して切り替える", variant: "primary" },
      ]);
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
        "Rust 版エンジンを導入しています",
      );
      if (!result.ok) {
        await say(
          view,
          "Rust 版エンジンを導入できませんでした",
          describeComponentError(result),
        );
        return false;
      }
    }
    showBusy(view, "Rust 版エンジンを起動しています");
    await window.backend.setEngineBackend("rust");
    await restartEngines(store);
    // 起動に失敗して自動で Python 版に戻された場合は、戻した旨を知らせる流れ（handleEngineFallback）に任せる
    const problem = await verifyEngine(store, "rust");
    if (problem != undefined) {
      const after = await window.backend.getEngineBackend();
      if (after.pytorchPresent) {
        showBusy(view, "Python 版に戻しています");
        await window.backend.setEngineBackend("python");
        await restartEngines(store);
        await say(
          view,
          "Rust 版エンジンを使えませんでした",
          `${problem}\nPython 版に戻しました。`,
        );
      } else {
        await say(
          view,
          "Rust 版エンジンを使えませんでした",
          `${problem}\nPyTorch が無いので Python 版には戻せません。設定の「エンジン」から入れ直して戻せます。`,
        );
      }
      return false;
    }
    await offerPytorchRemoval(store, view);
    return true;
  } catch (e) {
    await say(view, "切り替えられませんでした", String(e));
    return false;
  } finally {
    flow.hide();
  }
}

/** 切り替えが動いたあと、PyTorch を消して容量を空けるか聞く（既定は消さない）。 */
async function offerPytorchRemoval(store: Store, view: EngineFlowView) {
  const list = await window.backend.listComponents();
  const torch = row(list, "pytorch");
  view.title = "Rust 版エンジンに切り替えました";
  if (!torch.installed) {
    await say(view, view.title, "動作を確認しました。");
    return;
  }
  view.message =
    "動作を確認しました。PyTorch の部品を消して容量を空けますか？話者学習と ASR タイムラインは使えなくなります（Python 版に切り替えるとき、その場で入れ直します）。";
  view.lines = [
    `消す部品: PyTorch 一式（${formatBytes(torch.bytes)}）`,
    `uv のキャッシュ全体: ${formatBytes(list.uvCacheBytes)}（PyTorch の wheel が残っていると、消しても容量が空きません）`,
  ];
  view.checkbox = {
    label:
      "uv のキャッシュに残った PyTorch の wheel も消す（残すと入れ直しが速い）",
    checked: false,
  };
  const answer = await ask(view, [
    { text: "いいえ（残す）", variant: "primary" },
    { text: "消す", variant: "danger" },
  ]);
  const purge = view.checkbox.checked;
  view.checkbox = undefined;
  view.lines = [];
  if (answer !== 1) return;
  const result = await runJob(
    store,
    view,
    { action: "remove", component: "pytorch", purgeCache: purge },
    "PyTorch を消しています",
  );
  if (!result.ok) {
    await say(
      view,
      "PyTorch を消せませんでした",
      describeComponentError(result),
    );
    return;
  }
  await say(
    view,
    "PyTorch を消しました",
    `${formatBytes(result.bytes ?? torch.bytes)} を空けました。`,
  );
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
  const view = createFlowView(options.title);
  view.message = options.message;
  view.lines = options.lines ?? [];
  if (options.purgeChoice != undefined)
    view.checkbox = { label: options.purgeChoice, checked: false };
  const flow = openFlow(view);
  try {
    const answer = await ask(view, [
      { text: "やめる", variant: options.danger ? "primary" : "default" },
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
export async function handleEngineFallback(store: Store): Promise<void> {
  const info = await window.backend.getEngineBackend();
  const notice = info.fallbackNotice;
  if (notice == undefined) return;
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
        "Rust 版エンジンを起動できなかったため、Python 版に戻しました。設定の「エンジン」から、もう一度 Rust 版を選べます。";
      await ask(view, [{ text: "閉じる", variant: "primary" }]);
    } else {
      view.message =
        "PyTorch の部品を消してあるため、Python 版には自動で戻せませんでした。PyTorch を入れ直して Python 版に戻せます。";
      view.lines = [`理由: ${notice.reason}`];
      const answer = await ask(view, [
        { text: "閉じる" },
        { text: "PyTorch を入れ直して戻す", variant: "primary" },
      ]);
      if (answer === 1) {
        view.lines = [];
        await switchToPythonIn(store, view);
      }
    }
  } finally {
    flow.hide();
  }
}

/**
 * 初回（PyTorch も Rust 版も未導入）に、使うエンジンを選んでもらい、選んだ方だけ導入して起動する。
 * NVIDIA GPU が無ければ Rust 版は出さない。Rust 版の配布物が無いときも出さない。
 * エンジンの起動は main が止めてあるので、導入のあと restartEngine で起動する。
 */
export async function chooseEngineIfNeeded(store: Store): Promise<void> {
  const info = await window.backend.getEngineBackend();
  if (!info.needsChoice) return;
  const view = createFlowView("使うエンジンを選んでください");
  const flow = openFlow(view);
  showBusy(view, "このPCを確認しています");
  try {
    const list = await window.backend.listComponents();
    const torch = row(list, "pytorch");
    const rust = row(list, "rust");
    const rustOffered = list.nvidiaGpu && rust.canInstall;
    // PyTorch 版は PyTorch 本体と、Python 版のモデル（約 3 GB）を取得する
    const torchBytes = torch.approxInstallBytes + 4.3e9 - 0.5e9;
    const torchLine = `PyTorch 版（全機能）: 話者学習・ASR タイムラインが使えます。${list.nvidiaGpu ? "NVIDIA GPU（CUDA）で動かします。" : "CPU で動かします（遅めです）。"}約 ${formatBytes(torchBytes)}。`;
    const rustLine = `Rust 版（軽い・速い）: NVIDIA GPU 専用の Nightly 版です。話者学習・ASR タイムラインは使えません。約 ${formatBytes(rust.approxInstallBytes)}。`;
    view.lines = rustOffered ? [rustLine, torchLine] : [torchLine];
    view.message = rustOffered
      ? "kataribe の音声合成エンジンを 1 つ導入します。あとから設定で、もう一方を追加・不要な方を削除できます。NVIDIA GPU が見つかったので、軽くて速い Rust 版をおすすめします（話者学習が要るなら PyTorch 版）。"
      : `kataribe の音声合成エンジン（PyTorch 版）を導入します。${list.nvidiaGpu ? "Rust 版は配布物がまだ公開されていないため、今は選べません。" : "NVIDIA GPU が見つからないため、Rust 版は選べません。"}`;
    const index = await ask(
      view,
      rustOffered
        ? [
            { text: "PyTorch 版を入れる" },
            { text: "Rust 版を入れる（おすすめ）", variant: "primary" },
          ]
        : [{ text: "PyTorch 版を入れる", variant: "primary" }],
    );
    const choice: "python" | "rust" =
      rustOffered && index === 1 ? "rust" : "python";
    view.lines = [];
    let request: ComponentActionRequest;
    if (choice === "rust") {
      const needsConsent = trtConsentNeeded(list, {
        action: "install",
        component: "rust",
      });
      if (needsConsent != undefined) {
        if (!(await askTrtConsent(view, list, needsConsent))) {
          // 同意しなければ導入できない。もう一度選んでもらう
          flow.hide();
          return chooseEngineIfNeeded(store);
        }
      }
      request = {
        action: "install",
        component: "rust",
        acceptTrtLicense: needsConsent != undefined || undefined,
      };
    } else {
      request = { action: "install", component: "pytorch" };
    }
    const result = await runJob(
      store,
      view,
      request,
      choice === "rust"
        ? "Rust 版エンジンを導入しています"
        : "PyTorch 版を導入しています",
    );
    if (!result.ok) {
      await say(view, "導入できませんでした", describeComponentError(result));
      flow.hide();
      return chooseEngineIfNeeded(store);
    }
    showBusy(view, "エンジンを起動しています");
    await window.backend.setEngineBackend(choice);
    // main が止めていたエンジンを起動する。起動したら、あとの起動処理（POST_ENGINE_START）が待つ
    for (const engineId of store.state.engineIds)
      await window.backend.restartEngine(engineId);
  } finally {
    flow.hide();
  }
}
