<template>
  <QDialog
    v-model="dialogOpened"
    maximized
    allowFocusOutside
    transitionShow="jump-up"
    transitionHide="jump-down"
    class="setting-dialog transparent-backdrop"
  >
    <QLayout container view="hHh Lpr fFf" class="bg-background">
      <QPageContainer class="root">
        <QHeader class="q-pa-sm">
          <QToolbar>
            <QToolbarTitle class="text-display"
              >設定 / オプション</QToolbarTitle
            >
            <QSpace />
            <!-- close button -->
            <QBtn
              round
              flat
              icon="close"
              color="display"
              aria-label="設定を閉じる"
              @click="dialogOpened = false"
            />
          </QToolbar>
        </QHeader>
        <QPage>
          <div class="container">
            <nav class="section-nav" aria-label="設定の項目">
              <button
                v-for="name in SECTIONS"
                :key="name"
                type="button"
                @click="scrollToSection(name)"
              >
                {{ name }}
              </button>
            </nav>
            <BaseScrollArea class="section-body">
              <!-- Irodori runtime card -->
              <div class="setting-card">
                <h5 class="headline">モデルと生成</h5>
                <ButtonToggleCell
                  v-model="irodoriAutoRetakeCountComputed"
                  title="自動リテイク回数"
                  description="セリフを生成したあと、シードをずらした別テイクを裏で自動生成してセリフの下に並べます。1 でオフ（既定）、最大 5 テイクまで。連続再生中は次の行の先読みを優先し、再生後に順番に生成します。"
                  :options="irodoriAutoRetakeCountOptions"
                />
                <IrodoriGlobalSettings
                  v-for="engineId in store.state.engineIds"
                  :key="engineId"
                  :engineId
                />
              </div>
              <!-- エンジンの種類 -->
              <div class="setting-card">
                <h5 class="headline">使用エンジン（Python 版 / Rust 版）</h5>
                <SelectCell
                  v-model="engineBackendComputed"
                  title="使用エンジン"
                  :description="engineBackendDescription"
                  :disable="engineBackendBusy"
                  :options="engineBackendOptions"
                />
                <ToggleCell
                  v-if="isElectron"
                  title="デバッグコンソールを表示"
                  description="エンジンのログ（1 行ごとの生成時間と内訳、GPU メモリ使用量）を別のコンソールウィンドウに表示します。ウィンドウを閉じてもエンジンは停止しません。切り替えるとエンジンを再起動します。"
                  :modelValue="debugConsole"
                  :disable="engineBackendBusy"
                  @update:modelValue="changeDebugConsole"
                />
              </div>
              <!-- Preservation Setting -->
              <div class="setting-card">
                <h5 class="headline">操作</h5>
                <ToggleCell
                  title="プリセット機能"
                  description="ONの場合、プリセット機能を有効にします。パラメータを登録したり適用したりできます。"
                  :modelValue="enablePreset"
                  @update:modelValue="changeEnablePreset"
                />
                <QSlideTransition>
                  <!-- q-slide-transitionはheightだけをアニメーションするのでdivで囲う -->
                  <div v-show="enablePreset" class="transition-container">
                    <ToggleCell
                      title="スタイル変更時にデフォルトプリセットを適用"
                      description="ONの場合、キャラやスタイルの変更時にデフォルトプリセットが自動的に適用されます。"
                      class="in-slide-transition-workaround"
                      :modelValue="shouldApplyDefaultPresetOnVoiceChanged"
                      @update:modelValue="
                        changeShouldApplyDefaultPresetOnVoiceChanged($event)
                      "
                    />
                  </div>
                </QSlideTransition>
                <ToggleCell
                  title="パラメータの引き継ぎ"
                  description="ONの場合、テキスト欄追加の際に、現在の話速等のパラメータが引き継がれます。"
                  :modelValue="inheritAudioInfoMode"
                  @update:modelValue="changeinheritAudioInfo"
                />
                <ButtonToggleCell
                  v-model="activePointScrollMode"
                  title="再生位置を追従"
                  description="音声再生中の、詳細調整欄の自動スクロールのモードを選べます。"
                  :options="[
                    {
                      label: '連続',
                      value: 'CONTINUOUSLY',
                      description: '現在の再生位置を真ん中に表示します。',
                    },
                    {
                      label: 'ページめくり',
                      value: 'PAGE',
                      description:
                        '現在の再生位置が表示範囲外にある場合にスクロールします。',
                    },
                    {
                      label: 'オフ',
                      value: 'OFF',
                      description: '自動でスクロールしません。',
                    },
                  ]"
                />
                <ButtonToggleCell
                  title="テキスト自動分割"
                  description="テキスト貼り付けの際のテキストの分割箇所を選べます。"
                  :modelValue="splitTextWhenPaste"
                  :options="[
                    {
                      label: '句点と改行',
                      value: 'PERIOD_AND_NEW_LINE',
                      description: '句点と改行を基にテキストを分割します。',
                    },
                    {
                      label: '改行',
                      value: 'NEW_LINE',
                      description: '改行のみを基にテキストを分割します。',
                    },
                    {
                      label: 'オフ',
                      value: 'OFF',
                      description: '分割を行いません。',
                    },
                  ]"
                  @update:modelValue="
                    changeSplitTextWhenPaste(
                      $event as RootMiscSettingType['splitTextWhenPaste'],
                    )
                  "
                />
                <ToggleCell
                  title="メモ機能"
                  description="ONの場合、テキストを [] で囲むことで、テキスト中にメモを書けます。"
                  :modelValue="enableMemoNotation"
                  @update:modelValue="changeEnableMemoNotation"
                />
                <ToggleCell
                  title="ルビ機能"
                  description="ONの場合、テキストに {ルビ対象|よみかた} と書くことで、テキストの読み方を変えられます。"
                  :modelValue="enableRubyNotation"
                  @update:modelValue="changeEnableRubyNotation"
                />
                <BaseRowCard
                  title="非表示にしたヒントを全て再表示"
                  description="過去に非表示にしたヒントを全て再表示できます。"
                >
                  <BaseButton
                    label="再表示する"
                    :disabled="isDefaultConfirmedTips"
                    @click="
                      () => {
                        store.actions.RESET_CONFIRMED_TIPS();
                        hasResetConfirmedTips = true;
                      }
                    "
                  />
                </BaseRowCard>
                <ToggleCell
                  title="複数選択"
                  description="ONの場合、複数のテキスト欄を選択できるようにします。"
                  :modelValue="enableMultiSelect"
                  @update:modelValue="setEnableMultiSelect($event)"
                />
              </div>
              <!-- Saving Card -->
              <div class="setting-card">
                <h5 class="headline">保存</h5>
                <ToggleCell
                  title="書き出し先を固定"
                  description="ONの場合、書き出す際のフォルダをあらかじめ指定できます。"
                  :modelValue="savingSetting.fixedExportEnabled"
                  @update:modelValue="
                    handleSavingSettingChange('fixedExportEnabled', $event)
                  "
                >
                </ToggleCell>
                <QSlideTransition>
                  <!-- q-slide-transitionはheightだけをアニメーションするのでdivで囲う -->
                  <div
                    v-show="savingSetting.fixedExportEnabled"
                    class="transition-container"
                  >
                    <BaseRowCard title="書き出し先のフォルダ">
                      {{ savingSetting.fixedExportDir }}
                      <BaseButton
                        icon="folder_open"
                        label="フォルダ選択"
                        @click="selectFixedExportDir()"
                      >
                      </BaseButton>
                    </BaseRowCard>
                  </div>
                </QSlideTransition>

                <FileNameTemplateDialog
                  v-model:dialogOpened="showAudioFilePatternEditDialog"
                  :savedTemplate="audioFileNamePattern"
                  :defaultTemplate="DEFAULT_AUDIO_FILE_NAME_TEMPLATE"
                  :availableTags="[
                    'index',
                    'characterName',
                    'styleName',
                    'text',
                    'date',
                    'projectName',
                  ]"
                  :fileNameBuilder="buildAudioFileNameFromRawData"
                  extension=".wav"
                  @update:template="
                    handleSavingSettingChange('fileNamePattern', $event)
                  "
                />
                <FileNameTemplateDialog
                  v-model:dialogOpened="showSongTrackAudioFilePatternEditDialog"
                  :savedTemplate="songTrackFileNamePattern"
                  :defaultTemplate="DEFAULT_SONG_AUDIO_FILE_NAME_TEMPLATE"
                  :availableTags="[
                    'index',
                    'characterName',
                    'styleName',
                    'trackName',
                    'date',
                    'projectName',
                  ]"
                  :fileNameBuilder="buildSongTrackAudioFileNameFromRawData"
                  extension=".wav"
                  @update:template="
                    handleSavingSettingChange(
                      'songTrackFileNamePattern',
                      $event,
                    )
                  "
                />

                <EditButtonCell
                  title="トーク：書き出しファイル名パターン"
                  description="書き出す際のファイル名のパターンをカスタマイズできます。"
                  :currentValue="audioFileNamePatternWithExt"
                  @buttonClick="showAudioFilePatternEditDialog = true"
                />

                <ToggleCell
                  title="上書き防止"
                  description="ONの場合、書き出す際に同名ファイルが既にあったとき、ファイル名に連番を付けて別名で保存されます。"
                  :modelValue="savingSetting.avoidOverwrite"
                  @update:modelValue="
                    handleSavingSettingChange('avoidOverwrite', $event)
                  "
                />
                <ButtonToggleCell
                  title="文字コード"
                  description="テキストファイルを書き出す際の文字コードを選べます。"
                  :modelValue="savingSetting.fileEncoding"
                  :options="[
                    { label: 'UTF-8', value: 'UTF-8' },
                    { label: 'Shift_JIS', value: 'Shift_JIS' },
                  ]"
                  @update:modelValue="
                    handleSavingSettingChange('fileEncoding', $event as string)
                  "
                />
                <ToggleCell
                  title="txtファイルを書き出し"
                  description="ONの場合、音声書き出しの際にテキストがtxtファイルとして書き出されます。"
                  :modelValue="savingSetting.exportText"
                  @update:modelValue="
                    handleSavingSettingChange('exportText', $event)
                  "
                />
                <ToggleCell
                  title="labファイルを書き出し"
                  description="ONの場合、音声書き出しの際にリップシンク用のlabファイルが書き出されます。"
                  :modelValue="savingSetting.exportLab"
                  @update:modelValue="
                    handleSavingSettingChange('exportLab', $event)
                  "
                />

                <EditButtonCell
                  title="ソング：トラックファイル名パターン"
                  description="書き出す際のファイル名のパターンをカスタマイズできます。"
                  :currentValue="songTrackFileNamePatternWithExt"
                  @buttonClick="showSongTrackAudioFilePatternEditDialog = true"
                />
              </div>
              <!-- Theme Card -->
              <div class="setting-card">
                <h5 class="headline">外観</h5>
                <ButtonToggleCell
                  v-model="currentThemeNameComputed"
                  title="テーマ"
                  description="エディタの色を選べます。"
                  :options="availableThemeNameComputed"
                />
                <ButtonToggleCell
                  title="フォント"
                  description="エディタのフォントを選べます。"
                  :modelValue="editorFont"
                  :options="[
                    { label: 'デフォルト', value: 'default' },
                    { label: 'OS標準', value: 'os' },
                  ]"
                  @update:modelValue="
                    changeEditorFont($event as EditorFontType)
                  "
                />
                <ToggleCell
                  title="行番号の表示"
                  description="ONの場合、テキスト欄の左側に行番号が表示されます。"
                  :modelValue="showTextLineNumber"
                  @update:modelValue="changeShowTextLineNumber"
                />
                <ToggleCell
                  title="音声の長さの表示"
                  description="ONの場合、テキスト欄の右側に音声の長さが表示されます。"
                  :modelValue="showAudioLength"
                  @update:modelValue="changeShowAudioLength"
                />
                <ToggleCell
                  title="再生中のセリフを文字ごとに表示"
                  description="ONの場合、再生中のセリフを発話に合わせて1文字ずつ濃くし、話している文字に印を付けます。時刻は生成した音声から測ります（エンジン側にASRモデルが必要。測れるまでは文字数から推定します）。立ち絵の口パクも同じ時刻に合わせます。"
                  :modelValue="showPlaybackTextFollow"
                  @update:modelValue="changeShowPlaybackTextFollow"
                />
                <ToggleCell
                  title="テキスト追加ボタンの表示"
                  description="OFFの場合、右下にテキスト追加ボタンが表示されません。（テキスト欄は Shift + Enter で追加できます）"
                  :modelValue="showAddAudioItemButton"
                  @update:modelValue="changeShowAddAudioItemButton"
                />
              </div>

              <!-- 立ち絵と口パク -->
              <div class="setting-card">
                <h5 class="headline">立ち絵と口パク</h5>
                <SelectCell
                  v-model="lipSyncModeComputed"
                  title="口パク"
                  description="「開閉のみ（標準）」は声の大きさに合わせて口閉じ・口開けだけで動かします。「母音（あいうえお）」を選ぶと、『あいうえお』の口がある立ち絵でセリフの母音にも合わせます。"
                  :options="lipSyncModeOptions"
                />
                <SelectCell
                  v-model="lipSyncSpeedComputed"
                  title="口の動きの速さ"
                  description="速いほど 1 音ごとに細かく開け閉めします。"
                  :disable="lipSyncModeComputed === 'off'"
                  :options="lipSyncSpeedOptions"
                />
                <SelectCell
                  v-model="lipSyncBlinkComputed"
                  title="瞬き"
                  description="立ち絵の瞬きの頻度です。話している間も瞬きします。"
                  :options="lipSyncBlinkOptions"
                />
                <SelectCell
                  v-model="lipSyncTimelineComputed"
                  title="口の形の時刻の決め方"
                  :description="
                    lipSyncTimelineDescription +
                    'ASRは、生成した音声から文字ごとの発話時刻を測り、口の形や開き具合を合わせます（ASRモデルが必要です）。推定は「母音（あいうえお）」のときだけ使い、セリフの文字数から時刻を割り振ります。'
                  "
                  :disable="
                    lipSyncModeComputed === 'off' || showPlaybackTextFollow
                  "
                  :options="lipSyncTimelineOptions"
                />
                <div v-if="!timelineAvailable" class="q-px-md q-pb-sm">
                  <SwitchToPythonButton />
                </div>
                <BaseRowCard
                  title="立ち絵の用意"
                  description="配布されている PSD の立ち絵を、メニューの「設定」→「立ち絵・アイコン」から付けられます。1 枚ずつの画像を使うときは、話者フォルダに『&lt;名前&gt;_open.png』（開いた口）や『&lt;名前&gt;_mouth_a.png』〜『_mouth_o.png』を置きます。"
                />
              </div>
              <!-- Irodori compatibility notice -->
              <div class="setting-card">
                <h5 class="headline">互換機能</h5>
                <BaseRowCard
                  title="本家エディタ向け機能"
                  description="アクセント辞書、モーフィング、歌唱、マルチエンジン、利用状況データ送信は、この kataribe では利用しません。"
                />
              </div>
              <!-- Original upstream settings are intentionally hidden in kataribe. -->
              <div v-show="false" class="setting-card">
                <h5 class="headline">高度な設定</h5>
                <ToggleCell
                  title="マルチエンジン機能"
                  description="ONの場合、複数のVOICEVOX準拠エンジンを利用可能にします。"
                  :modelValue="enableMultiEngine"
                  @update:modelValue="setEnableMultiEngine"
                />
                <ToggleCell
                  title="音声をステレオ化"
                  description="ONの場合、音声データがモノラルからステレオに変換されてから再生・保存が行われます。"
                  :modelValue="savingSetting.outputStereo"
                  @update:modelValue="
                    handleSavingSettingChange('outputStereo', $event)
                  "
                />
                <BaseTooltip
                  label="この機能はお使いの環境でサポートされていないため、使用できません。"
                  :disabled="canSetAudioOutputDevice"
                >
                  <SelectCell
                    v-model="currentAudioOutputDeviceComputed"
                    title="再生デバイス"
                    description="音声の再生デバイスを変更できます。"
                    :disable="!canSetAudioOutputDevice"
                    :options="
                      availableAudioOutputDevices
                        ? availableAudioOutputDevices.map((option) => {
                            return { value: option.key, label: option.label };
                          })
                        : []
                    "
                  >
                  </SelectCell>
                </BaseTooltip>
                <BaseTooltip
                  :label="enableKatakanaEnglish.tooltip.value"
                  :disabled="
                    enableKatakanaEnglish.availableEngines.value === 'all'
                  "
                >
                  <ToggleCell
                    v-model="enableKatakanaEnglish.enabled.value"
                    title="未知の英単語をカタカナ読みに変換"
                    description="ONの場合、エンジンが対応している場合は、未知の英単語をカタカナ読みに変換します。"
                  />
                </BaseTooltip>
                <ButtonToggleCell
                  v-model="defaultLyricModeComputed"
                  title="ソング：デフォルト歌詞"
                  description="歌詞が未設定の音符に対してデフォルトで設定される歌詞を設定できます。"
                  :options="[
                    { label: 'ドレミ（階名）', value: 'doremi' },
                    { label: 'ら（固定）', value: 'la' },
                  ]"
                />
                <BaseRowCard
                  title="ソング：元に戻すトラック操作"
                  description="「元に戻す」機能の対象とするトラック操作を指定します。"
                >
                  <div class="checkbox-list">
                    <BaseCheckbox
                      v-for="(value, key) in undoableTrackOperations"
                      :key
                      :checked="value"
                      :label="
                        undoableTrackOperationsLabels[
                          key as keyof typeof undoableTrackOperationsLabels
                        ]
                      "
                      @update:checked="
                        (newValue) =>
                          (undoableTrackOperations = {
                            ...undoableTrackOperations,
                            [key]: newValue,
                          })
                      "
                    />
                  </div>
                </BaseRowCard>
              </div>

              <!-- Experimental Card -->
              <div v-show="false" class="setting-card">
                <h5 class="headline">実験的機能</h5>
                <!-- 今後実験的機能を追加する場合はここに追加 -->
                <ToggleCell
                  title="疑問文を自動調整"
                  description="ONの場合、疑問文の語尾の音高が自動的に上げられます。"
                  :modelValue="experimentalSetting.enableInterrogativeUpspeak"
                  @update:modelValue="
                    changeExperimentalSetting(
                      'enableInterrogativeUpspeak',
                      $event,
                    )
                  "
                />
                <ToggleCell
                  title="モーフィング機能"
                  description="ONの場合、モーフィング機能を有効にします。2つの音声混ぜられるようになります。"
                  :modelValue="experimentalSetting.enableMorphing"
                  @update:modelValue="
                    changeExperimentalSetting('enableMorphing', $event)
                  "
                />
                <ToggleCell
                  v-if="!isProduction"
                  title="[開発時のみ機能] 調整結果の保持"
                  description="ONの場合、テキスト変更時、同じ読みのアクセント区間内の調整結果を保持します。"
                  :modelValue="experimentalSetting.shouldKeepTuningOnTextChange"
                  @update:modelValue="
                    changeExperimentalSetting(
                      'shouldKeepTuningOnTextChange',
                      $event,
                    )
                  "
                />
                <ToggleCell
                  title="ソング：パラメーターパネルの表示"
                  description="ONの場合、ソングエディタでパラメーターパネルが表示されます。"
                  :modelValue="experimentalSetting.showSongParameterPanel"
                  @update:modelValue="
                    changeExperimentalSetting('showSongParameterPanel', $event)
                  "
                />
              </div>
              <div v-show="false" class="setting-card">
                <h5 class="headline">データ収集</h5>
                <ToggleCell
                  title="ソフトウェア利用状況のデータ収集を許可"
                  description="ONの場合、各UIの利用率などのデータが送信され、VOICEVOXの改善に役立てられます。テキストデータや音声データは送信されません。"
                  :modelValue="acceptRetrieveTelemetryComputed"
                  @update:modelValue="acceptRetrieveTelemetryComputed = $event"
                />
              </div>
            </BaseScrollArea>
          </div>
        </QPage>
      </QPageContainer>
    </QLayout>
  </QDialog>
</template>

<script setup lang="ts">
import { computed, ref, watch, watchEffect } from "vue";
import FileNameTemplateDialog from "./FileNameTemplateDialog.vue";
import ToggleCell from "./ToggleCell.vue";
import ButtonToggleCell from "./ButtonToggleCell.vue";
import EditButtonCell from "./EditButtonCell.vue";
import SelectCell from "./SelectCell.vue";
import IrodoriGlobalSettings from "@/components/Talk/IrodoriGlobalSettings.vue";
import BaseRowCard from "@/components/Base/BaseRowCard.vue";
import BaseButton from "@/components/Base/BaseButton.vue";
import BaseScrollArea from "@/components/Base/BaseScrollArea.vue";
import BaseCheckbox from "@/components/Base/BaseCheckbox.vue";
import BaseTooltip from "@/components/Base/BaseTooltip.vue";
import { useStore } from "@/store";
import {
  DEFAULT_AUDIO_FILE_NAME_TEMPLATE,
  DEFAULT_SONG_AUDIO_FILE_NAME_TEMPLATE,
  buildAudioFileNameFromRawData,
  buildSongTrackAudioFileNameFromRawData,
} from "@/store/utility";
import type {
  SavingSetting,
  ExperimentalSettingType,
  ActivePointScrollMode,
  RootMiscSettingType,
  EditorFontType,
  EngineBackend,
} from "@/type/preload";
import { createLogger } from "@/helpers/log";
import SwitchToPythonButton from "@/components/Dialog/EngineFlow/SwitchToPythonButton.vue";
import {
  hideAllLoadingScreen,
  showAlertDialog,
  showLoadingScreen,
} from "@/components/Dialog/Dialog";
import {
  switchToPython,
  switchToRust,
} from "@/components/Dialog/EngineFlow/flows";
import { clampAutoRetakeCount, irodoriBackendInfo } from "@/domain/irodori";
import { usesAsrLipSync } from "@/helpers/portraitLipSync";
import { useRootMiscSetting } from "@/composables/useRootMiscSetting";
import { isElectron, isProduction } from "@/helpers/platform";
import { ExhaustiveError } from "@/type/utility";

const dialogOpened = defineModel<boolean>("dialogOpened");

const store = useStore();
const { warn } = createLogger("SettingDialog");

// 使用エンジン（Python 版 / Rust 版）。選択はファイルに保存され、エンジンの再起動で反映される。
// Rust 版が未インストールなら選択時にインストールから案内する（EngineFlow/flows.ts）。
const engineBackend = ref<EngineBackend>("python");
const rustAvailable = ref(false);
const pytorchPresent = ref(true);
const engineBackendBusy = ref(false);
const debugConsole = ref(false);
const loadEngineBackend = async () => {
  try {
    const info = await window.backend.getEngineBackend();
    engineBackend.value = info.backend;
    rustAvailable.value = info.rustAvailable;
    pytorchPresent.value = info.pytorchPresent;
    debugConsole.value = info.debugConsole;
  } catch (e) {
    warn(`Failed to read the engine backend: ${String(e)}`);
  }
};
void loadEngineBackend();
// 「Python 版に切り替える」ボタンなど、この画面の外でエンジンが切り替わっても、表示を合わせる
watch(
  () => irodoriBackendInfo.value.backend,
  () => void loadEngineBackend(),
);
const changeDebugConsole = async (value: boolean) => {
  if (engineBackendBusy.value) return;
  engineBackendBusy.value = true;
  showLoadingScreen({ message: "エンジンを再起動しています" });
  try {
    await window.backend.setDebugConsole(value);
    debugConsole.value = value;
    await store.actions.RESTART_ENGINES({ engineIds: store.state.engineIds });
  } catch (e) {
    warn(`Failed to change the debug console: ${String(e)}`);
    await showAlertDialog({
      title: "デバッグコンソールを切り替えられませんでした",
      message: String(e),
    });
  } finally {
    hideAllLoadingScreen();
    engineBackendBusy.value = false;
    await loadEngineBackend();
  }
};
const engineBackendOptions = computed(() => [
  {
    label: pytorchPresent.value
      ? "Python（安定版）"
      : "Python（安定版・PyTorch 未インストール）",
    value: "python",
  },
  {
    label: rustAvailable.value
      ? "Rust（Nightly 版）"
      : "Rust（Nightly 版・未インストール）",
    value: "rust",
  },
]);
const engineBackendDescription = computed(
  () =>
    "Rust（Nightly 版）は開発中の高速エンジンです。話者学習・ASR タイムラインなど一部の機能には未対応です。切り替えるとエンジンを再起動します。" +
    (rustAvailable.value
      ? ""
      : "未インストールの場合は、選択時にインストール確認が表示されます。") +
    (pytorchPresent.value
      ? ""
      : "Python 版へ戻す際は、PyTorch を再インストールします。"),
);
const engineBackendComputed = computed({
  get: () => engineBackend.value,
  set: (value: string) => {
    void changeEngineBackend(value as EngineBackend);
  },
});
const changeEngineBackend = async (value: EngineBackend) => {
  if (value === engineBackend.value || engineBackendBusy.value) return;
  engineBackendBusy.value = true;
  try {
    if (value === "rust") await switchToRust(store);
    else await switchToPython(store);
  } catch (e) {
    warn(`Failed to change the engine backend: ${String(e)}`);
    await showAlertDialog({
      title: "エンジンを切り替えられませんでした",
      message: String(e),
    });
  } finally {
    engineBackendBusy.value = false;
    await loadEngineBackend();
  }
};

const engineIds = computed(() => store.state.engineIds);
const engineManifests = computed(() => store.state.engineManifests);
const inheritAudioInfoMode = computed(() => store.state.inheritAudioInfo);
const activePointScrollMode = computed({
  get: () => store.state.activePointScrollMode,
  set: (activePointScrollMode: ActivePointScrollMode) => {
    void store.actions.SET_ACTIVE_POINT_SCROLL_MODE({
      activePointScrollMode,
    });
  },
});
const experimentalSetting = computed(() => store.state.experimentalSetting);

const handleSavingSettingChange = (
  key: keyof SavingSetting,
  data: string | boolean | number,
) => {
  void store.actions.SET_SAVING_SETTING({
    data: { ...savingSetting.value, [key]: data },
  });
};

// 非表示にしたヒントの再表示
const hasResetConfirmedTips = ref(false);
const isDefaultConfirmedTips = computed(() => {
  const confirmedTips = store.state.confirmedTips;
  // すべて false (= 初期値) かどうか確認
  return Object.values(confirmedTips).every((v) => !v);
});

// ソング：元に戻すトラック操作
const undoableTrackOperationsLabels = {
  soloAndMute: "ミュート・ソロ",
  panAndGain: "パン・音量",
};
const undoableTrackOperations = computed({
  get: () => store.state.undoableTrackOperations,
  set: (undoableTrackOperations) => {
    void store.actions.SET_ROOT_MISC_SETTING({
      key: "undoableTrackOperations",
      value: undoableTrackOperations,
    });
  },
});

// 外観
const currentThemeNameComputed = computed({
  get: () => store.state.currentTheme,
  set: (currentTheme: string) => {
    void store.actions.SET_CURRENT_THEME_SETTING({ currentTheme });
  },
});

const availableThemeNameComputed = computed(() => {
  return [...store.state.availableThemes]
    .sort((a, b) => a.order - b.order)
    .map((theme) => {
      return { label: theme.displayName, value: theme.name };
    });
});

const [editorFont, changeEditorFont] = useRootMiscSetting(store, "editorFont");

const [enableMultiEngine, setEnableMultiEngine] = useRootMiscSetting(
  store,
  "enableMultiEngine",
);

const [showTextLineNumber, changeShowTextLineNumber] = useRootMiscSetting(
  store,
  "showTextLineNumber",
);

const [showAudioLength, changeShowAudioLength] = useRootMiscSetting(
  store,
  "showAudioLength",
);

const [showPlaybackTextFollow, changeShowPlaybackTextFollow] =
  useRootMiscSetting(store, "showPlaybackTextFollow");

const [_enableKatakanaEnglish, setEnableKatakanaEnglish] = useRootMiscSetting(
  store,
  "enableKatakanaEnglish",
);
const enableKatakanaEnglish = {
  enabled: computed({
    get: () => _enableKatakanaEnglish.value,
    set: (enableKatakanaEnglish: boolean) => {
      setEnableKatakanaEnglish(enableKatakanaEnglish);
    },
  }),
  availableEngines: computed(() => {
    const supportedEngines = engineIds.value.filter(
      (engineId) =>
        engineManifests.value[engineId].supportedFeatures.applyKatakanaEnglish,
    );
    if (supportedEngines.length === 0) {
      return "none";
    }
    if (supportedEngines.length === store.state.engineIds.length) {
      return "all";
    }

    return "some";
  }),
  tooltip: computed(() => {
    switch (enableKatakanaEnglish.availableEngines.value) {
      case "none":
        return "この機能を利用できるエンジンがありません。";
      case "some":
        return "一部のエンジンではこの機能を利用できません。";
      case "all":
        // この場合はツールチップを表示しない
        return "";
      default:
        throw new ExhaustiveError(enableKatakanaEnglish.availableEngines.value);
    }
  }),
};

const [showAddAudioItemButton, changeShowAddAudioItemButton] =
  useRootMiscSetting(store, "showAddAudioItemButton");

const [enableMemoNotation, changeEnableMemoNotation] = useRootMiscSetting(
  store,
  "enableMemoNotation",
);

const [enableRubyNotation, changeEnableRubyNotation] = useRootMiscSetting(
  store,
  "enableRubyNotation",
);

const [enablePreset, _changeEnablePreset] = useRootMiscSetting(
  store,
  "enablePreset",
);

const [
  shouldApplyDefaultPresetOnVoiceChanged,
  changeShouldApplyDefaultPresetOnVoiceChanged,
] = useRootMiscSetting(store, "shouldApplyDefaultPresetOnVoiceChanged");

const [enableMultiSelect, setEnableMultiSelect] = useRootMiscSetting(
  store,
  "enableMultiSelect",
);

const [defaultLyricMode, setDefaultLyricMode] = useRootMiscSetting(
  store,
  "defaultLyricMode",
);

// 左の目次。見出しと同じ順番で並べる
const SECTIONS = [
  "モデルと生成",
  "使用エンジン",
  "操作",
  "保存",
  "外観",
  "立ち絵と口パク",
  "互換機能",
  "高度な設定",
  "実験的機能",
  "データ収集",
] as const;
function scrollToSection(name: string) {
  const heading = [
    ...document.querySelectorAll(".setting-dialog .headline"),
  ].find((element) => element.textContent?.startsWith(name));
  heading?.scrollIntoView({ behavior: "smooth", block: "start" });
}

// 立ち絵の口パク設定
const [lipSyncMode, setLipSyncMode] = useRootMiscSetting(store, "lipSyncMode");
const [lipSyncSpeed, setLipSyncSpeed] = useRootMiscSetting(
  store,
  "lipSyncSpeed",
);
const [lipSyncBlink, setLipSyncBlink] = useRootMiscSetting(
  store,
  "lipSyncBlink",
);
const lipSyncModeOptions = [
  { label: "なし", value: "off" },
  { label: "開閉のみ（標準）", value: "simple" },
  { label: "母音（あいうえお）", value: "vowel" },
];
const lipSyncSpeedOptions = [
  { label: "ゆっくり", value: "slow" },
  { label: "標準", value: "normal" },
  { label: "速い", value: "fast" },
  { label: "最速", value: "max" },
];
const lipSyncBlinkOptions = [
  { label: "なし", value: "off" },
  { label: "標準", value: "normal" },
  { label: "多め", value: "often" },
];
const [lipSyncTimeline, setLipSyncTimeline] = useRootMiscSetting(
  store,
  "lipSyncTimeline",
);
const [irodoriAutoRetakeCount, setIrodoriAutoRetakeCount] = useRootMiscSetting(
  store,
  "irodoriAutoRetakeCount",
);
const irodoriAutoRetakeCountOptions = [
  { label: "1（オフ）", value: "1" },
  { label: "2", value: "2" },
  { label: "3", value: "3" },
  { label: "4", value: "4" },
  { label: "5", value: "5" },
];
const irodoriAutoRetakeCountComputed = computed({
  get: () => String(clampAutoRetakeCount(irodoriAutoRetakeCount.value)),
  set: (value: string) => {
    setIrodoriAutoRetakeCount(clampAutoRetakeCount(Number(value)));
  },
});
const timelineAvailable = computed(
  () => irodoriBackendInfo.value.features.timeline,
);
const lipSyncTimelineOptions = computed(() => [
  { label: "推定（文字数から）", value: "mora" },
  {
    label: timelineAvailable.value
      ? "ASR（発話時刻から）"
      : "ASR（Rust 版エンジンでは使えません）",
    value: "asr",
    disabled: !timelineAvailable.value,
  },
]);
const lipSyncTimelineDescription = computed(() =>
  timelineAvailable.value
    ? showPlaybackTextFollow.value
      ? "「再生中のセリフを文字ごとに表示」がオンの間は、同じ時刻（ASR）に合わせます。"
      : ""
    : "Rust 版エンジンでは ASR を利用できません（この画面の「使用エンジン」から Python 版に切り替えてください）。",
);
const lipSyncTimelineComputed = computed({
  // 使えないエンジンでは、保存されている値が asr でも推定として扱う
  get: () =>
    timelineAvailable.value &&
    usesAsrLipSync({
      lipSyncTimeline: lipSyncTimeline.value,
      showPlaybackTextFollow: showPlaybackTextFollow.value,
    })
      ? "asr"
      : "mora",
  set: (value: string) => setLipSyncTimeline(value as "mora" | "asr"),
});
const lipSyncModeComputed = computed({
  get: () => lipSyncMode.value,
  set: (value: string) => setLipSyncMode(value as "off" | "simple" | "vowel"),
});
const lipSyncSpeedComputed = computed({
  get: () => lipSyncSpeed.value,
  set: (value: string) =>
    setLipSyncSpeed(value as "slow" | "normal" | "fast" | "max"),
});
const lipSyncBlinkComputed = computed({
  get: () => lipSyncBlink.value,
  set: (value: string) => setLipSyncBlink(value as "off" | "normal" | "often"),
});

const defaultLyricModeComputed = computed({
  get: () => defaultLyricMode.value,
  set: (value: "doremi" | "la") => {
    setDefaultLyricMode(value);
  },
});

const canSetAudioOutputDevice = computed(() => {
  return !!HTMLAudioElement.prototype.setSinkId;
});
const currentAudioOutputDeviceComputed = computed<string | undefined>({
  get: () => {
    // 再生デバイスが見つからなかったらデフォルト値に戻す
    // FIXME: watchなどにしてgetter内で操作しないようにする
    const device = availableAudioOutputDevices.value?.find(
      (device) => device.key === store.state.savingSetting.audioOutputDevice,
    );
    if (device) {
      return device.key;
    } else if (store.state.savingSetting.audioOutputDevice !== "default") {
      handleSavingSettingChange("audioOutputDevice", "default");
    }
    return undefined;
  },
  set: (device) => {
    if (device) {
      handleSavingSettingChange("audioOutputDevice", device);
    }
  },
});

const availableAudioOutputDevices = ref<{ key: string; label: string }[]>();
const updateAudioOutputDevices = async () => {
  const devices = await navigator.mediaDevices.enumerateDevices();
  availableAudioOutputDevices.value = devices
    // ブラウザ版では権限が無いと deviceId が空文字になる。空の value は
    // SelectItem が受け付けず ErrorBoundary に落ちるので除く。
    .filter((device) => device.kind === "audiooutput" && device.deviceId !== "")
    .map((device) => {
      return { label: device.label, key: device.deviceId };
    });
};
if (navigator.mediaDevices) {
  navigator.mediaDevices.addEventListener(
    "devicechange",
    updateAudioOutputDevices,
  );
  void updateAudioOutputDevices();
} else {
  warn("navigator.mediaDevices is not available.");
}

const acceptRetrieveTelemetryComputed = computed({
  get: () => store.state.acceptRetrieveTelemetry == "Accepted",
  set: (acceptRetrieveTelemetry: boolean) => {
    void store.actions.SET_ACCEPT_RETRIEVE_TELEMETRY({
      acceptRetrieveTelemetry: acceptRetrieveTelemetry ? "Accepted" : "Refused",
    });

    if (acceptRetrieveTelemetry) {
      return;
    }

    void store.actions.SHOW_ALERT_DIALOG({
      title: "ソフトウェア利用状況のデータ収集の無効化",
      message:
        "ソフトウェア利用状況のデータ収集を完全に無効にするには、VOICEVOXを再起動する必要があります",
      ok: "OK",
    });
  },
});

const changeinheritAudioInfo = async (inheritAudioInfo: boolean) => {
  if (store.state.inheritAudioInfo === inheritAudioInfo) return;
  void store.actions.SET_INHERIT_AUDIOINFO({ inheritAudioInfo });
};

const changeEnablePreset = (value: boolean) => {
  if (value) {
    // プリセット機能をONにしたときは「デフォルトプリセットを自動で適用」もONにする
    _changeEnablePreset(true);
    changeShouldApplyDefaultPresetOnVoiceChanged(true);
  } else {
    _changeEnablePreset(false);
    changeShouldApplyDefaultPresetOnVoiceChanged(false);
  }
};

const changeExperimentalSetting = async (
  key: keyof ExperimentalSettingType,
  data: boolean,
) => {
  void store.actions.SET_EXPERIMENTAL_SETTING({
    experimentalSetting: { ...experimentalSetting.value, [key]: data },
  });
};

const savingSetting = computed(() => store.state.savingSetting);

const audioFileNamePattern = computed(
  () => store.state.savingSetting.fileNamePattern,
);
const songTrackFileNamePattern = computed(
  () => store.state.savingSetting.songTrackFileNamePattern,
);
const audioFileNamePatternWithExt = computed(() =>
  audioFileNamePattern.value ? audioFileNamePattern.value + ".wav" : "",
);
const songTrackFileNamePatternWithExt = computed(() =>
  songTrackFileNamePattern.value ? songTrackFileNamePattern.value + ".wav" : "",
);

const openFileExplore = () => {
  return window.backend.showSaveDirectoryDialog({
    title: "書き出し先のフォルダを選択",
  });
};

const selectFixedExportDir = async () => {
  const path = await openFileExplore();
  if (path != undefined) {
    handleSavingSettingChange("fixedExportDir", path);
  }
};

// 書き出し先を固定を有効にしたときに書き出し先が未選択の場合は自動的にダイアログを表示する
watchEffect(async () => {
  if (
    savingSetting.value.fixedExportEnabled &&
    savingSetting.value.fixedExportDir === ""
  ) {
    const path = await openFileExplore();
    if (path != undefined) {
      handleSavingSettingChange("fixedExportDir", path);
    } else {
      // キャンセルした場合書き出し先の固定を無効化する
      handleSavingSettingChange("fixedExportEnabled", false);
    }
  }
});

const [splitTextWhenPaste, changeSplitTextWhenPaste] = useRootMiscSetting(
  store,
  "splitTextWhenPaste",
);

const showAudioFilePatternEditDialog = ref(false);
const showSongTrackAudioFilePatternEditDialog = ref(false);
</script>

<style scoped lang="scss">
@use "@/styles/visually-hidden" as visually-hidden;
@use "@/styles/colors" as colors;
@use "@/styles/v2/colors" as colors-v2;
@use "@/styles/v2/variables" as vars;
@use "@/styles/v2/mixin" as mixin;

.container {
  position: absolute;
  left: 0;
  right: 0;
  height: 100%;
  background-color: colors-v2.$background;
  display: grid;
  grid-template-columns: 190px minmax(0, 1fr);
}
.section-body {
  min-height: 0;
}
.section-nav {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: vars.$padding-2 8px;
  border-right: 1px solid colors-v2.$border;

  button {
    padding: 8px 12px;
    border: 0;
    border-radius: 6px;
    background: transparent;
    color: inherit;
    font: inherit;
    text-align: left;
    cursor: pointer;
  }
  button:hover {
    background: rgba(colors.$primary-rgb, 0.16);
  }
}

.headline {
  @include mixin.headline-2;
}

// NOTE: なぜか:globalしないと効かない
:global(.setting-dialog) {
  z-index: vars.$z-index-fullscreen-dialog !important;
}

.setting-card {
  margin: auto;
  max-width: 960px;
  padding: vars.$padding-2;
  display: flex;
  flex-direction: column;
  gap: vars.$gap-1;
}

.setting-dialog .q-layout-container :deep(.absolute-full) {
  right: 0 !important;
  .scroll {
    left: unset !important;
    right: unset !important;
    width: unset !important;
    max-height: unset;
  }
}

.transition-container {
  display: flex;
  flex-direction: column;
}

.title-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: vars.$gap-1;
}

.checkbox-list {
  display: flex;
  gap: vars.$gap-2;
}
</style>
