<template>
  <section class="irodori-settings q-pa-md">
    <div v-if="audioItem" class="settings-stack">
      <h2 class="settings-title">セリフの設定</h2>

      <QCard flat bordered class="settings-card">
        <div class="settings-card-heading">
          <span>話者と声質</span>
          <small>追加 {{ additionalSpeakersValue.length }}/3人</small>
        </div>
        <div class="settings-card-body">
          <div class="settings-label">基本の話者</div>
          <div class="primary-voice" data-tutorial-target="speaker-selector">
            <CharacterButton
              :selected-voice="audioItem.voice"
              :character-infos="store.state.characterInfos[engineId] ?? []"
              :show-label="true"
              :ui-locked="locked"
              @update:selected-voice="selectPrimaryVoice"
            />
          </div>
          <div class="strength-row primary-strength-row">
            <label>話者の強度</label>
            <QSlider
              v-model="speakerStrengthValue"
              dense
              snap
              color="primary"
              :min="0"
              :max="1"
              :step="0.01"
              :disable="locked || !!referenceAudioName"
              aria-label="基本の話者の強度"
              @change="saveStrength('speakerStrength', speakerStrengthValue)"
            />
            <QInput
              :model-value="speakerStrengthValue"
              type="number"
              dense
              outlined
              :min="0"
              :max="1"
              :step="0.01"
              :disable="locked || !!referenceAudioName"
              aria-label="基本の話者の強度の数値"
              @change="saveStrength('speakerStrength', Number($event))"
            />
          </div>
          <QSeparator spaced />
          <div class="settings-label">追加する話者</div>
          <div
            v-for="(entry, index) in additionalSpeakersValue"
            :key="`${entry.styleId}-${index}`"
            class="additional-speaker-row"
          >
            <CharacterButton
              :selected-voice="additionalVoice(entry.styleId)"
              :character-infos="additionalCharacterInfos(index)"
              :emptiable="true"
              :show-label="true"
              :ui-locked="locked || !!referenceAudioName"
              @update:selected-voice="selectAdditionalSpeaker(index, $event)"
            />
            <div class="additional-strength">
              <QSlider
                v-model="entry.strength"
                dense
                snap
                color="primary"
                :min="0"
                :max="1"
                :step="0.01"
                :disable="locked || !!referenceAudioName"
                :aria-label="`追加話者${index + 1}の強度`"
                @change="saveAdditionalStrength(index, entry.strength)"
              />
            </div>
            <QInput
              :model-value="entry.strength"
              type="number"
              dense
              outlined
              :min="0"
              :max="1"
              :step="0.01"
              :disable="locked || !!referenceAudioName"
              :aria-label="`追加話者${index + 1}の強度の数値`"
              @change="saveAdditionalStrength(index, Number($event))"
            />
            <QBtn
              flat
              round
              dense
              icon="close"
              :disable="locked"
              :aria-label="`追加話者${index + 1}を削除`"
              @click="selectAdditionalSpeaker(index, undefined)"
            />
          </div>
          <div
            v-if="additionalSpeakersValue.length < 3"
            class="add-speaker-row"
          >
            <CharacterButton
              :selected-voice="undefined"
              :character-infos="
                additionalCharacterInfos(additionalSpeakersValue.length)
              "
              :emptiable="true"
              :show-label="true"
              placeholder-label="話者を追加"
              :ui-locked="locked || !!referenceAudioName"
              @update:selected-voice="
                selectAdditionalSpeaker(additionalSpeakersValue.length, $event)
              "
            />
          </div>
          <p class="settings-hint">
            基本の話者と追加話者の強度は、このセリフにだけ適用されます。
          </p>
          <p v-if="referenceAudioName" class="settings-hint">
            音声参照を解除すると、話者の強度と追加話者を編集できます。
          </p>
          <template
            v-if="additionalSpeakersValue.length > 0 && !referenceAudioName"
          >
            <QSeparator spaced />
            <div class="settings-label">この組み合わせを話者として保存</div>
            <div class="row items-center no-wrap q-gutter-sm mix-save-row">
              <QInput
                v-model="mixSaveName"
                outlined
                dense
                :maxlength="32"
                placeholder="新しい話者の名前"
                class="col"
                aria-label="組み合わせた話者の名前"
                @keydown.enter="saveLineMix"
              />
              <QBtn
                color="primary"
                unelevated
                label="保存"
                :loading="mixSaving"
                :disable="locked || mixSaving || mixSaveName.trim() === ''"
                @click="saveLineMix"
              />
            </div>
            <QCheckbox
              v-model="mixSwitchAfterSave"
              dense
              label="保存したら、このセリフの話者にする"
            />
            <p class="settings-hint">
              基本の話者と追加話者を今の強度で足し合わせた声を保存します（組み合わせの値も一緒に保存）。保存した話者を強度
              1.00・追加話者なしで使うと、同じ声になります。
            </p>
            <p
              v-if="mixSaveStatus"
              class="settings-hint"
              :class="{ 'text-negative': mixSaveFailed }"
            >
              {{ mixSaveStatus }}
            </p>
          </template>
        </div>
      </QCard>

      <QCard flat bordered class="settings-card">
        <div class="settings-card-heading">話し方</div>
        <div class="settings-card-body">
          <div class="strength-row speed-row">
            <label>話速</label>
            <QSlider
              dense
              snap
              color="primary"
              :min="speedScaleSlider.qSliderProps.min.value"
              :max="speedScaleSlider.qSliderProps.max.value"
              :step="speedScaleSlider.qSliderProps.step.value"
              :disable="speedScaleSlider.qSliderProps.disable.value"
              :model-value="speedScaleSlider.qSliderProps.modelValue.value"
              @update:model-value="
                speedScaleSlider.qSliderProps['onUpdate:modelValue']
              "
              @change="speedScaleSlider.qSliderProps.onChange"
              @wheel="speedScaleSlider.qSliderProps.onWheel"
              @pan="speedScaleSlider.qSliderProps.onPan"
            />
            <QInput
              dense
              outlined
              :disable="speedScaleSlider.qSliderProps.disable.value"
              :model-value="
                speedScaleSlider.state.currentValue.value != undefined
                  ? speedScaleSlider.state.currentValue.value.toFixed(2)
                  : speedScaleSlider.qSliderProps.min.value.toFixed(2)
              "
              aria-label="話速の数値"
              @change="handleSpeedScaleChange"
            />
          </div>
          <p v-if="speedTargetCount > 1" class="settings-hint">
            話速は選択中の{{ speedTargetCount }}行すべてに適用されます。
          </p>
          <QFile
            v-model="referenceFile"
            outlined
            dense
            clearable
            accept="audio/*"
            label="音声参照（任意）"
            hint="この行の話者・声質の参考音声。最大10MB"
            :disable="locked || additionalSpeakersValue.length > 0"
            @update:model-value="handleReferenceFileChange"
          />
          <p v-if="additionalSpeakersValue.length > 0" class="settings-hint">
            音声参照は追加話者と同時に使えません。
          </p>
          <div v-if="referenceAudioName" class="row items-center q-gutter-sm">
            <span class="text-caption">適用中: {{ referenceAudioName }}</span>
            <QBtn
              flat
              dense
              label="解除"
              icon="clear"
              :disable="locked"
              @click="clearReferenceAudio"
            />
            <QBtn
              flat
              dense
              :label="referenceAudioPlaying ? '停止' : '再生'"
              :icon="referenceAudioPlaying ? 'stop' : 'play_arrow'"
              :aria-label="
                referenceAudioPlaying ? '音声参照を停止' : '音声参照を再生'
              "
              @click="
                referenceAudioPlaying
                  ? stopReferenceAudio()
                  : playReferenceAudio()
              "
            />
          </div>
          <div v-if="referenceAudioName" class="strength-row">
            <label>音声参照の強度</label>
            <QSlider
              v-model="referenceStrengthValue"
              dense
              snap
              color="primary"
              :min="0"
              :max="1"
              :step="0.1"
              :disable="locked"
              aria-label="音声参照の強度"
              @change="
                saveStrength('referenceStrength', referenceStrengthValue)
              "
            />
            <span class="strength-value">{{
              referenceStrengthValue.toFixed(1)
            }}</span>
          </div>
          <template v-if="isV5">
            <QInput
              v-model="styleCaptionText"
              outlined
              dense
              autogrow
              type="textarea"
              label="スタイルキャプション（話し方・感情・場面）"
              hint="話し方・感情・場面の指示。例: 楽しそうに弾む口調で、ゆっくり優しく。話者や声質キャプションと併用できます"
              :maxlength="2000"
              counter
              :disable="locked"
              @blur="saveStyleCaption"
              @change="saveStyleCaption"
            />
            <QInput
              v-model="voiceCaptionText"
              outlined
              dense
              autogrow
              type="textarea"
              label="声質キャプション（声の特徴・話者なし専用）"
              :hint="voiceCaptionHint"
              :maxlength="2000"
              counter
              :disable="
                locked || !voiceCaptionSupported || hasActiveSpeakerSource
              "
              @blur="saveVoiceCaption"
              @change="saveVoiceCaption"
            />
            <p
              v-if="hasActiveSpeakerSource && voiceCaptionText.trim()"
              class="settings-hint text-warning"
            >
              現在、話者・音声参照と声質キャプションが両方指定されています（v5
              では併用不可）。話者を「話者なし」にするか、声質キャプションを空欄にしてください。
            </p>
            <div
              v-if="
                captionText.trim() &&
                !voiceCaptionText.trim() &&
                !styleCaptionText.trim()
              "
              class="v5-legacy-caption-note"
            >
              <p class="settings-hint">
                旧キャプションが残っています（「{{
                  captionText.trim().slice(0, 40)
                }}{{ captionText.trim().length > 40 ? "…" : "" }}」）。
                このままでも話者あり時はスタイル、話者なし時は声質として使われます。
              </p>
              <div class="row q-gutter-xs">
                <QBtn
                  flat
                  dense
                  noCaps
                  size="sm"
                  color="primary"
                  label="スタイル欄へ移す"
                  :disable="locked"
                  @click="migrateLegacyCaption('style')"
                />
                <QBtn
                  flat
                  dense
                  noCaps
                  size="sm"
                  color="primary"
                  label="声質欄へ移す"
                  :disable="locked || hasActiveSpeakerSource"
                  @click="migrateLegacyCaption('voice')"
                />
              </div>
            </div>
            <QExpansionItem
              dense
              icon="sell"
              label="インライン演技タグを挿入（v5）"
              caption="セリフ文に <whisper> や [laughing] を追加（右クリックでも挿入可）"
              class="v5-tag-helper"
            >
              <div class="v5-tag-helper-body">
                <div class="v5-tag-group-title">
                  スコープタグ（セリフ全体を囲む・右クリックなら選択範囲を囲む）
                </div>
                <div class="v5-tag-chips">
                  <QBtn
                    v-for="tag in V5_SCOPED_TAGS"
                    :key="tag.name"
                    flat
                    dense
                    noCaps
                    size="0.75rem"
                    class="v5-bracket-chip"
                    :label="`<${tag.name}> ${tag.label}`"
                    :title="tag.description"
                    :disable="locked"
                    @click="
                      wrapLineWithScopedTag(`<${tag.name}>`, `</${tag.name}>`)
                    "
                  />
                </div>
                <div class="v5-tag-group-title q-mt-xs">
                  定番セット（スコープ＋演技でセリフ全体を囲む）
                </div>
                <div class="v5-tag-chips">
                  <QBtn
                    v-for="preset in V5_SCOPED_PRESETS"
                    :key="preset.open + preset.close"
                    flat
                    dense
                    noCaps
                    size="0.75rem"
                    class="v5-bracket-chip"
                    :label="preset.label"
                    :title="preset.description"
                    :disable="locked"
                    @click="wrapLineWithScopedTag(preset.open, preset.close)"
                  />
                </div>
                <div
                  v-for="group in V5_BRACKET_TAG_GROUPS"
                  :key="group.label"
                  class="q-mt-xs"
                >
                  <div class="v5-tag-group-title">{{ group.label }}</div>
                  <div class="v5-tag-chips">
                    <QBtn
                      v-for="item in group.items"
                      :key="item.tag"
                      flat
                      dense
                      noCaps
                      size="0.75rem"
                      class="v5-bracket-chip"
                      :label="`${item.tag} ${item.label}`"
                      :disable="locked"
                      @click="prependBracketTag(item.tag, item.kind)"
                    />
                  </div>
                </div>
              </div>
            </QExpansionItem>
          </template>
          <template v-else>
            <QInput
              v-model="captionText"
              outlined
              dense
              autogrow
              type="textarea"
              label="キャプション（任意）"
              hint="声の特徴・話し方など。例: 落ち着いた男性の声で、低めのトーンでゆっくり読み上げてください。空欄なら未指定"
              :maxlength="2000"
              counter
              :disable="locked"
              @blur="saveCaption"
              @change="saveCaption"
            />
            <div v-if="captionText.trim()" class="strength-row">
              <label>キャプションの強度</label>
              <QSlider
                v-model="captionStrengthValue"
                dense
                snap
                color="primary"
                :min="0"
                :max="1"
                :step="0.1"
                :disable="locked"
                aria-label="キャプションの強度"
                @change="saveStrength('captionStrength', captionStrengthValue)"
              />
              <span class="strength-value">{{
                captionStrengthValue.toFixed(1)
              }}</span>
            </div>
          </template>
          <QSeparator spaced />
          <IrodoriVoiceDesign :engineId :activeAudioKey />
          <QSeparator spaced />
          <IrodoriExternalStyle :engineId :activeAudioKey />
          <QSeparator spaced />
          <div class="settings-label">読み方</div>
          <QSelect
            v-model="englishReadingValue"
            outlined
            dense
            label="英単語・英文"
            :options="englishReadings"
            emit-value
            map-options
            hint="API → エーピーアイ、server → サーバー。ユーザー辞書の登録が優先です"
            :disable="locked"
            @update:model-value="saveEnglishReading"
          />
          <QSelect
            v-model="englishSpacingValue"
            outlined
            dense
            label="英単語の区切り"
            :options="englishSpacings"
            emit-value
            map-options
            :hint="
              englishReadingValue === 'off'
                ? '英字のまま読むときは使われません'
                : 'つなげると、語ごとに区切らず続けて読みます（アイ ラブ ユー → アイラブユー）'
            "
            :disable="locked || englishReadingValue === 'off'"
            @update:model-value="saveEnglishSpacing"
          />
          <QSelect
            v-model="kanaStyleValue"
            outlined
            dense
            label="文中のカタカナ語"
            :options="kanaStyles"
            emit-value
            map-options
            hint="カタカナ語で言いよどむときは、ひらがなにすると改善する場合があります"
            :disable="locked"
            @update:model-value="saveKanaStyle"
          />
          <QSelect
            v-model="tokenSplitValue"
            outlined
            dense
            label="語彙分割"
            :options="tokenSplits"
            emit-value
            map-options
            :hint="
              isV5
                ? 'v5 モデルでは使いません（分けなくても読める語が多く、分けると読みが変わる語があるため）'
                : '学習の少ない長いトークン（浦和レッズ など）を細かく分けて読ませます。境目は全体の設定で選べます'
            "
            :disable="locked"
            @update:model-value="saveTokenSplit"
          />
          <QSelect
            v-model="lengthCheckValue"
            outlined
            dense
            label="長さの測り直し"
            :options="lengthChecks"
            emit-value
            map-options
            :hint="
              isV5
                ? 'v5 モデルでは使いません'
                : '時間予測が長すぎたとき、読み終えた位置を測って短く作り直します（遅い話速で効きます。作り直すと TensorRT で約1.5倍、PyTorch で約1.7倍の時間。INT4・MeanFlow・Large では何もしません）'
            "
            :disable="locked || isV5"
            @update:model-value="saveLengthCheck"
          />
        </div>
      </QCard>

      <QExpansionItem
        v-model="advancedExpanded"
        label="詳細設定"
        caption="ステップ・Schedule・音声長・シード・CFG"
        icon="tune"
        header-class="advanced-heading"
        class="settings-card advanced-settings"
      >
        <div class="settings-card-body">
          <QInput
            v-model.number="stepsValue"
            outlined
            dense
            type="number"
            label="ステップ数 (1〜80)"
            :hint="
              showStepsQualityWarning
                ? `既定値 ${defaultSteps} より少ないため、音声の質が下がる場合があります`
                : `既定値: ${defaultSteps}（全行共通の設定）。多いほど高品質・低速`
            "
            :min="1"
            :max="80"
            :step="1"
            :disable="locked"
            class="irodori-number-input"
            @change="saveSteps"
          >
            <template #prepend>
              <QIcon
                v-if="showStepsQualityWarning"
                name="warning"
                color="negative"
                size="sm"
                role="img"
                aria-label="音声品質に関する警告"
              >
                <QTooltip
                  >ステップ数がデフォルト未満のため、音声の質が低い可能性があります。</QTooltip
                >
              </QIcon>
            </template>
            <template #append>
              <div
                class="irodori-number-stepper"
                role="group"
                aria-label="ステップ数を調整"
              >
                <QBtn
                  flat
                  dense
                  icon="expand_less"
                  aria-label="ステップ数を1増やす"
                  :disable="locked"
                  @click.stop="adjustSteps(1)"
                />
                <QBtn
                  flat
                  dense
                  icon="expand_more"
                  aria-label="ステップ数を1減らす"
                  :disable="locked"
                  @click.stop="adjustSteps(-1)"
                />
              </div>
            </template>
          </QInput>
          <QSelect
            v-model="scheduleValue"
            outlined
            dense
            label="Schedule"
            :options="scheduleModes"
            emit-value
            map-options
            :hint="
              meanflow
                ? 'MeanFlowモデルでは使われません'
                : 'ステップの刻み方。sway は生成の序盤を細かく刻む（既定）、linear は均等'
            "
            :disable="locked || meanflow"
            @update:model-value="saveSchedule"
          />
          <QSelect
            v-model="secondsValue"
            outlined
            dense
            label="音声長"
            :options="durations"
            emit-value
            map-options
            :disable="locked"
            @update:model-value="saveSeconds"
          />
          <QInput
            v-model="seedText"
            outlined
            dense
            label="シード（空欄＝ランダム）"
            type="number"
            min="0"
            :disable="locked"
            class="irodori-number-input"
            @change="saveSeed"
          >
            <template #append>
              <div
                class="irodori-number-stepper"
                role="group"
                aria-label="シードを調整"
              >
                <QBtn
                  flat
                  dense
                  icon="expand_less"
                  aria-label="シードを1増やす"
                  :disable="locked"
                  @click.stop="adjustSeed(1)"
                />
                <QBtn
                  flat
                  dense
                  icon="expand_more"
                  aria-label="シードを1減らす"
                  :disable="locked"
                  @click.stop="adjustSeed(-1)"
                />
              </div>
            </template>
          </QInput>
          <template v-if="isV5">
            <div class="row q-col-gutter-sm irodori-cfg-row">
              <QInput
                v-model="cfgTextText"
                outlined
                dense
                type="number"
                label="テキストCFG"
                hint="既定値: 3（0〜20）"
                inputmode="decimal"
                :min="0"
                :max="20"
                :step="0.5"
                :disable="locked || meanflow"
                class="col-4 irodori-number-input"
                @change="saveLineCfg('cfgText', cfgTextText)"
              />
              <QInput
                v-model="cfgSpeakerText"
                outlined
                dense
                type="number"
                label="スピーカーCFG"
                hint="v5既定: 5（0〜20）"
                inputmode="decimal"
                :min="0"
                :max="20"
                :step="0.5"
                :disable="locked || meanflow"
                class="col-4 irodori-number-input"
                @change="saveLineCfg('cfgSpeaker', cfgSpeakerText)"
              />
              <QInput
                v-model="cfgTagText"
                outlined
                dense
                type="number"
                label="タグCFG"
                hint="v5既定: 5（0〜20）"
                inputmode="decimal"
                :min="0"
                :max="20"
                :step="0.5"
                :disable="locked || meanflow"
                class="col-4 irodori-number-input"
                @change="saveLineCfg('cfgTag', cfgTagText)"
              />
            </div>
            <div class="row q-col-gutter-sm irodori-cfg-row">
              <QInput
                v-model="cfgVoiceText"
                outlined
                dense
                type="number"
                label="声質CFG"
                hint="既定値: 3（0〜20）"
                inputmode="decimal"
                :min="0"
                :max="20"
                :step="0.5"
                :disable="locked || meanflow"
                class="col-6 irodori-number-input"
                @change="saveLineCfg('cfgVoice', cfgVoiceText)"
              />
              <QInput
                v-model="cfgStyleText"
                outlined
                dense
                type="number"
                label="スタイルCFG"
                hint="v5既定: 5（0〜20）"
                inputmode="decimal"
                :min="0"
                :max="20"
                :step="0.5"
                :disable="locked || meanflow"
                class="col-6 irodori-number-input"
                @change="saveLineCfg('cfgStyle', cfgStyleText)"
              />
            </div>
          </template>
          <div v-else class="row q-col-gutter-sm irodori-cfg-row">
            <QInput
              v-model="cfgTextText"
              outlined
              dense
              type="number"
              label="テキストCFG"
              hint="既定値: 3（0〜20）"
              inputmode="decimal"
              :min="0"
              :max="20"
              :step="0.5"
              :disable="locked || meanflow"
              class="col-4 irodori-number-input"
              @change="saveLineCfg('cfgText', cfgTextText)"
            />
            <QInput
              v-model="cfgCaptionText"
              outlined
              dense
              type="number"
              label="キャプションCFG"
              hint="既定値: 3（0〜20）"
              inputmode="decimal"
              :min="0"
              :max="20"
              :step="0.5"
              :disable="locked || meanflow"
              class="col-4 irodori-number-input"
              @change="saveLineCfg('cfgCaption', cfgCaptionText)"
            />
            <QInput
              v-model="cfgSpeakerText"
              outlined
              dense
              type="number"
              label="スピーカーCFG"
              hint="既定値: 3、続きの行は2（0〜20）"
              inputmode="decimal"
              :min="0"
              :max="20"
              :step="0.5"
              :disable="locked || meanflow"
              class="col-4 irodori-number-input"
              @change="saveLineCfg('cfgSpeaker', cfgSpeakerText)"
            />
          </div>
          <div class="strength-row">
            <label>CFGの範囲</label>
            <QSlider
              v-model="cfgRangeValue"
              dense
              snap
              color="primary"
              :min="0"
              :max="1"
              :step="0.05"
              :disable="locked || meanflow"
              aria-label="CFGの範囲"
              @change="saveCfgRange(cfgRangeValue)"
            />
            <span class="strength-value">{{ cfgRangeValue.toFixed(2) }}</span>
          </div>
          <p class="settings-hint">
            <template v-if="meanflow">
              MeanFlowモデルではCFGは使われません。
            </template>
            <template v-else>
              CFGは、テキスト・キャプション・話者にどれだけ忠実に従うかの強さです。
              上げるほど指定に沿いますが、上げすぎると不自然になることがあります。
              CFGの範囲は、CFGをかけるステップの多さです（既定
              {{ isV5 ? "1" : "0.75" }}）。
              下げると生成の序盤だけにかかって速くなり、0 で CFG を使いません。
            </template>
          </p>
        </div>
      </QExpansionItem>

      <div v-if="error" role="alert" class="text-negative text-caption">
        {{ error }}
      </div>
      <div v-if="!canPlayActiveLine" class="text-caption">
        セリフを入力すると、この行を生成できます
      </div>
      <div v-if="linePlaying" class="text-caption">
        この行を生成中。停止は上のボタンから
      </div>
      <div class="settings-action" data-tutorial-target="play-active-line">
        <!-- 欄の下の方に出すとスクロールしないと見えないので、ボタンのすぐ上に出す -->
        <div v-if="lineError" role="alert" class="line-error">
          <QIcon name="error_outline" size="18px" />
          <span>{{ lineError }}</span>
        </div>
        <QBtn
          color="primary"
          icon="play_arrow"
          label="この行を生成して再生"
          :loading="linePlaying"
          :disable="locked || !canPlayActiveLine"
          class="full-width"
          @click="playActiveLine"
        />
      </div>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { useStore } from "@/store";
import CharacterButton from "@/components/CharacterButton.vue";
import IrodoriExternalStyle from "@/components/Talk/IrodoriExternalStyle.vue";
import IrodoriVoiceDesign from "@/components/Talk/IrodoriVoiceDesign.vue";
import { createEngineUrl } from "@/domain/url";
import {
  fetchIrodoriStatusQuietly,
  irodoriRequest,
} from "@/helpers/irodoriEngine";
import { describeEngineError } from "@/helpers/irodoriError";
import { commitLineTextDrafts, lineTextDraft } from "@/helpers/lineTextDraft";
import {
  clearAudioCache,
  handlePossiblyNotMorphableError,
} from "@/store/audioGenerate";
import {
  IRODORI_DEFAULT_CFG_CAPTION,
  IRODORI_DEFAULT_CFG_VOICE,
  IRODORI_DEFAULT_CFG_STYLE,
  IRODORI_DEFAULT_CFG_TAG,
  IRODORI_DEFAULT_CFG_TEXT,
  IRODORI_DEFAULT_CAPTION_STRENGTH,
  IRODORI_DEFAULT_REFERENCE_STRENGTH,
  IRODORI_DEFAULT_SPEAKER_STRENGTH,
  IRODORI_DEFAULT_SEED,
  IRODORI_DEFAULT_SCHEDULE,
  IRODORI_DEFAULT_KANA_STYLE,
  IRODORI_DEFAULT_ENGLISH_SPACING,
  IRODORI_DEFAULT_LENGTH_CHECK,
  IRODORI_DEFAULT_TOKEN_SPLIT,
  type IrodoriEnglishReading,
  type IrodoriEnglishSpacing,
  type IrodoriKanaStyle,
  type IrodoriLengthCheck,
  type IrodoriTokenSplit,
  irodoriDefaultCfgRange,
  irodoriDefaultCfgSpeaker,
  irodoriDefaultEnglishReading,
  irodoriDefaultSteps,
  irodoriMeanflow,
  irodoriV5,
  irodoriMaxTextChars,
  IRODORI_DEFAULT_STEPS,
  irodoriBlockwise,
  irodoriBlockwiseFromStatus,
  irodoriBlockwiseLookahead,
  irodoriBlockwiseLookaheadSupported,
  irodoriBlockwiseLookaheadSupportedFromModelInfo,
} from "@/domain/irodori";
import {
  applyV5BracketTag,
  type V5BracketTagKind,
  V5_BRACKET_TAG_GROUPS,
  V5_SCOPED_PRESETS,
  V5_SCOPED_TAGS,
} from "@/domain/v5InlineTags";
import {
  previewSliderHelper,
  type PreviewSliderHelper,
} from "@/helpers/previewSliderHelper";
import type { EngineManifest } from "@/openapi";
import { SLIDER_PARAMETERS } from "@/store/utility";
import type { AudioKey, EngineId, Voice } from "@/type/preload";

const props = defineProps<{ engineId: EngineId; activeAudioKey: AudioKey }>();
const store = useStore();
const error = ref("");
const audioItem = computed(() => store.state.audioItems[props.activeAudioKey]);
const query = computed(() => audioItem.value?.query);
const supportedFeatures = computed(
  () =>
    (store.state.engineIds.some(
      (id) => id === audioItem.value?.voice.engineId,
    ) &&
      audioItem.value != undefined &&
      store.state.engineManifests[audioItem.value.voice.engineId]
        .supportedFeatures) as EngineManifest["supportedFeatures"] | undefined,
);
const selectedAudioKeys = computed(() =>
  store.state.enableMultiSelect
    ? store.getters.SELECTED_AUDIO_KEYS
    : [props.activeAudioKey],
);
// 選択中モデルの既定ステップ数（MeanFlow は4、RF は8）とモデル世代。エンジンの modelInfo から更新する。
// irodori より先に定義する（irodori と immediate watch が init 時にこれらの値を参照するため）。
const defaultSteps = computed(() => irodoriDefaultSteps.value);
// MeanFlow モデルでは Schedule と CFG がエンジン側で無効化される。
const meanflow = computed(() => irodoriMeanflow.value);
// PDD も Schedule と CFG は使わないが、声質キャプションは使える。使えないのは MeanFlow だけ。
const voiceCaptionSupported = ref(true);
const isV5 = computed(() => irodoriV5.value);
watch(
  defaultSteps,
  (value, previous) => {
    irodoriDefaultSteps.value = value;
    if (previous == undefined || value === previous) return;
    // モデルを切り替えたら、既定のままにしていたセリフのステップ数を追随させる。
    for (const audioKey of Object.keys(store.state.audioItems)) {
      const item = store.state.audioItems[audioKey as AudioKey];
      const steps = item?.irodori?.steps;
      if (steps != undefined && steps !== previous) continue;
      void store.actions.COMMAND_SET_IRODORI_SETTINGS({
        audioKey: audioKey as AudioKey,
        irodori: { ...item?.irodori, steps: value },
      });
    }
    clearAudioCache();
  },
  { immediate: true },
);
watch(
  () => props.engineId,
  async (engineId, _previous, onCleanup) => {
    let cancelled = false;
    onCleanup(() => {
      cancelled = true;
    });
    const info = store.state.engineInfos[engineId];
    if (!info) return;
    const status = await fetchIrodoriStatusQuietly(
      createEngineUrl({
        ...info,
        port: store.state.altPortInfos[engineId] ?? info.defaultPort,
      }),
    );
    if (cancelled || status == undefined) return;
    // 設定画面を開かなくても、前のセリフから続けて生成する設定を反映する
    irodoriBlockwise.value = irodoriBlockwiseFromStatus(status);
    irodoriBlockwiseLookahead.value =
      status.settings.blockwise_lookahead === true;
    const modelInfo = status.modelInfo;
    if (modelInfo == undefined) return;
    irodoriDefaultSteps.value = modelInfo.defaultSteps;
    irodoriMeanflow.value = modelInfo.meanflow || modelInfo.pdd === true;
    voiceCaptionSupported.value = !modelInfo.meanflow;
    irodoriV5.value = modelInfo.v5 === true;
    irodoriMaxTextChars.value =
      modelInfo.maxTextChars ?? (modelInfo.v5 ? 1024 : 256);
    irodoriBlockwiseLookaheadSupported.value =
      irodoriBlockwiseLookaheadSupportedFromModelInfo(modelInfo);
  },
  { immediate: true },
);
const irodori = computed(() => {
  const value = audioItem.value?.irodori;
  return {
    ...(value ?? { seed: IRODORI_DEFAULT_SEED }),
    steps: value?.steps ?? defaultSteps.value,
    schedule: value?.schedule ?? IRODORI_DEFAULT_SCHEDULE,
    englishReading:
      value?.englishReading ?? irodoriDefaultEnglishReading(isV5.value),
    kanaStyle: value?.kanaStyle ?? IRODORI_DEFAULT_KANA_STYLE,
    englishSpacing: value?.englishSpacing ?? IRODORI_DEFAULT_ENGLISH_SPACING,
    tokenSplit: value?.tokenSplit ?? IRODORI_DEFAULT_TOKEN_SPLIT,
    lengthCheck: value?.lengthCheck ?? IRODORI_DEFAULT_LENGTH_CHECK,
    seconds: value?.seconds ?? null,
    cfgText: value?.cfgText ?? IRODORI_DEFAULT_CFG_TEXT,
    cfgCaption: value?.cfgCaption ?? IRODORI_DEFAULT_CFG_CAPTION,
    cfgSpeaker: value?.cfgSpeaker ?? irodoriDefaultCfgSpeaker(isV5.value),
    cfgVoice: value?.cfgVoice ?? IRODORI_DEFAULT_CFG_VOICE,
    cfgStyle: value?.cfgStyle ?? IRODORI_DEFAULT_CFG_STYLE,
    cfgTag: value?.cfgTag ?? IRODORI_DEFAULT_CFG_TAG,
    cfgRange: value?.cfgRange ?? irodoriDefaultCfgRange(isV5.value),
    captionStrength: value?.captionStrength ?? IRODORI_DEFAULT_CAPTION_STRENGTH,
    referenceStrength:
      value?.referenceStrength ?? IRODORI_DEFAULT_REFERENCE_STRENGTH,
    speakerStrength: value?.speakerStrength ?? IRODORI_DEFAULT_SPEAKER_STRENGTH,
    additionalSpeakers:
      value?.additionalSpeakers ??
      (value?.secondarySpeakerStyleId != null
        ? [
            {
              styleId: value.secondarySpeakerStyleId,
              strength: value.secondarySpeakerStrength ?? 0.5,
            },
          ]
        : []),
  };
});
type AdditionalSpeaker = { styleId: number; strength: number };
const additionalSpeakersValue = ref<AdditionalSpeaker[]>([]);
async function selectPrimaryVoice(voice: Voice | undefined) {
  if (!voice) return;
  if (
    audioItem.value?.voice.engineId === voice.engineId &&
    audioItem.value.voice.styleId === voice.styleId
  )
    return;
  try {
    await store.actions.COMMAND_MULTI_CHANGE_VOICE({
      audioKeys: [props.activeAudioKey],
      voice,
    });
    error.value = "";
    const remaining = additionalSpeakersValue.value.filter(
      (entry) => entry.styleId !== voice.styleId,
    );
    if (remaining.length !== additionalSpeakersValue.value.length) {
      saveAdditionalSpeakers(remaining);
    }
  } catch (cause) {
    error.value = cause instanceof Error ? cause.message : String(cause);
  }
}
function additionalCharacterInfos(index: number) {
  const selectedElsewhere = new Set(
    additionalSpeakersValue.value
      .filter((_, entryIndex) => entryIndex !== index)
      .map((entry) => entry.styleId),
  );
  return (store.state.characterInfos[props.engineId] ?? []).filter(
    (character) =>
      character.metas.speakerName !== "話者なし" &&
      character.metas.styles.some(
        (style) =>
          style.styleId !== audioItem.value?.voice.styleId &&
          !selectedElsewhere.has(style.styleId),
      ),
  );
}
function additionalVoice(styleId: number): Voice | undefined {
  const character = (store.state.characterInfos[props.engineId] ?? []).find(
    (item) => item.metas.styles.some((style) => style.styleId === styleId),
  );
  const style = character?.metas.styles.find(
    (item) => item.styleId === styleId,
  );
  if (!character || !style) return undefined;
  return {
    engineId: props.engineId,
    speakerId: character.metas.speakerUuid,
    styleId: style.styleId,
  };
}
const seedText = ref("");
const stepsValue = ref(IRODORI_DEFAULT_STEPS);
const scheduleValue = ref<"linear" | "sway">(IRODORI_DEFAULT_SCHEDULE);
const englishReadingValue = ref<IrodoriEnglishReading>(
  irodoriDefaultEnglishReading(),
);
const kanaStyleValue = ref<IrodoriKanaStyle>(IRODORI_DEFAULT_KANA_STYLE);
const englishSpacingValue = ref<IrodoriEnglishSpacing>(
  IRODORI_DEFAULT_ENGLISH_SPACING,
);
const tokenSplitValue = ref<IrodoriTokenSplit>(IRODORI_DEFAULT_TOKEN_SPLIT);
const lengthCheckValue = ref<IrodoriLengthCheck>(IRODORI_DEFAULT_LENGTH_CHECK);
const secondsValue = ref<number | null>(null);
const captionText = ref("");
const voiceCaptionText = ref("");
const styleCaptionText = ref("");
const cfgTextText = ref("");
const cfgCaptionText = ref("");
const cfgSpeakerText = ref("");
const cfgVoiceText = ref("");
const cfgStyleText = ref("");
const cfgTagText = ref("");
const cfgRangeValue = ref(irodoriDefaultCfgRange());
const captionStrengthValue = ref(IRODORI_DEFAULT_CAPTION_STRENGTH);
const referenceStrengthValue = ref(IRODORI_DEFAULT_REFERENCE_STRENGTH);
const speakerStrengthValue = ref(IRODORI_DEFAULT_SPEAKER_STRENGTH);
const advancedExpanded = ref(false);
watch(
  irodori,
  (value) => {
    seedText.value = value.seed == null ? "" : String(value.seed);
    stepsValue.value = value.steps;
    scheduleValue.value = value.schedule;
    englishReadingValue.value = value.englishReading;
    kanaStyleValue.value = value.kanaStyle;
    englishSpacingValue.value = value.englishSpacing;
    tokenSplitValue.value = value.tokenSplit;
    lengthCheckValue.value = value.lengthCheck;
    secondsValue.value = value.seconds;
    captionText.value = value.caption ?? "";
    voiceCaptionText.value = value.voiceCaption ?? "";
    styleCaptionText.value = value.styleCaption ?? "";
    cfgTextText.value = String(value.cfgText);
    cfgCaptionText.value = String(value.cfgCaption);
    cfgSpeakerText.value = String(value.cfgSpeaker);
    cfgVoiceText.value = String(value.cfgVoice);
    cfgStyleText.value = String(value.cfgStyle);
    cfgTagText.value = String(value.cfgTag);
    cfgRangeValue.value = value.cfgRange;
    captionStrengthValue.value = value.captionStrength;
    referenceStrengthValue.value = value.referenceStrength;
    speakerStrengthValue.value = value.speakerStrength;
    additionalSpeakersValue.value = value.additionalSpeakers.map((entry) => ({
      ...entry,
    }));
  },
  { immediate: true, deep: true },
);
const referenceFile = ref<File | null>(null);
const referenceAudioName = computed(
  () => irodori.value.referenceAudio?.name ?? "",
);
const referenceAudioPlaying = ref(false);
const referenceAudio = ref<HTMLAudioElement | null>(null);
watch(
  () => props.activeAudioKey,
  () => {
    stopReferenceAudio();
    referenceFile.value = null;
  },
  { immediate: true },
);
type LineCfgKey =
  | "cfgText"
  | "cfgCaption"
  | "cfgSpeaker"
  | "cfgVoice"
  | "cfgStyle"
  | "cfgTag";
function lineCfgDefault(key: LineCfgKey): number {
  if (key === "cfgSpeaker") return irodoriDefaultCfgSpeaker(isV5.value);
  if (key === "cfgText") return IRODORI_DEFAULT_CFG_TEXT;
  if (key === "cfgCaption") return IRODORI_DEFAULT_CFG_CAPTION;
  if (key === "cfgVoice") return IRODORI_DEFAULT_CFG_VOICE;
  if (key === "cfgStyle") return IRODORI_DEFAULT_CFG_STYLE;
  return IRODORI_DEFAULT_CFG_TAG;
}
// エラー表示では内部のキー名ではなく、画面の欄名を使う。
const lineCfgLabels: Record<LineCfgKey, string> = {
  cfgText: "テキストCFG",
  cfgCaption: "キャプションCFG",
  cfgSpeaker: "スピーカーCFG",
  cfgVoice: "声質CFG",
  cfgStyle: "スタイルCFG",
  cfgTag: "タグCFG",
};
function saveSteps(input: string | number | null = stepsValue.value) {
  const value = Number(input);
  if (!Number.isInteger(value) || value < 1 || value > 80) {
    error.value = "ステップ数は1〜80の整数だけ入力してください";
    stepsValue.value = irodori.value.steps;
    return;
  }
  error.value = "";
  stepsValue.value = value;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, steps: value },
  });
}
function adjustSteps(direction: 1 | -1) {
  saveSteps(Math.min(80, Math.max(1, stepsValue.value + direction)));
}
function saveSchedule(value: "linear" | "sway" | null) {
  if (value !== "linear" && value !== "sway") return;
  scheduleValue.value = value;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, schedule: value },
  });
}
function saveEnglishReading(value: IrodoriEnglishReading | null) {
  if (value == null || !englishReadings.some((o) => o.value === value)) return;
  englishReadingValue.value = value;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, englishReading: value },
  });
}
function saveEnglishSpacing(value: IrodoriEnglishSpacing | null) {
  if (value == null || !englishSpacings.some((o) => o.value === value)) return;
  englishSpacingValue.value = value;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, englishSpacing: value },
  });
}
function saveKanaStyle(value: IrodoriKanaStyle | null) {
  if (value == null || !kanaStyles.some((o) => o.value === value)) return;
  kanaStyleValue.value = value;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, kanaStyle: value },
  });
}
function saveTokenSplit(value: IrodoriTokenSplit | null) {
  if (value == null || !tokenSplits.some((o) => o.value === value)) return;
  tokenSplitValue.value = value;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, tokenSplit: value },
  });
}
function saveLengthCheck(value: IrodoriLengthCheck | null) {
  if (value == null || !lengthChecks.some((o) => o.value === value)) return;
  lengthCheckValue.value = value;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, lengthCheck: value },
  });
}
function saveSeconds(value: number | null) {
  if (value != null && (!Number.isFinite(value) || value < 0.1 || value > 60)) {
    error.value = "音声長は自動または0.1〜60秒で指定してください";
    secondsValue.value = irodori.value.seconds;
    return;
  }
  error.value = "";
  secondsValue.value = value;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, seconds: value },
  });
}
function setCfgInputText(key: LineCfgKey, text: string) {
  if (key === "cfgText") cfgTextText.value = text;
  else if (key === "cfgCaption") cfgCaptionText.value = text;
  else if (key === "cfgSpeaker") cfgSpeakerText.value = text;
  else if (key === "cfgVoice") cfgVoiceText.value = text;
  else if (key === "cfgStyle") cfgStyleText.value = text;
  else cfgTagText.value = text;
}
function saveLineCfg(key: LineCfgKey, input: string | number | null) {
  const raw = String(input ?? "").trim();
  if (raw === "") {
    const defaultValue = lineCfgDefault(key);
    setCfgInputText(key, String(defaultValue));
    saveLineCfg(key, defaultValue);
    return;
  }
  const value = Number(raw);
  if (!Number.isFinite(value) || value < 0 || value > 20) {
    error.value = `${lineCfgLabels[key]}は0〜20の数値だけ入力してください`;
    setCfgInputText(key, String(irodori.value[key]));
    return;
  }
  error.value = "";
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, [key]: Number(value.toFixed(4)) },
  });
}
function saveCfgRange(input: number | null) {
  const value = Number(input);
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    error.value = "CFGの範囲は0〜1の数値だけ指定できます";
    cfgRangeValue.value = irodori.value.cfgRange;
    return;
  }
  error.value = "";
  const normalized = Number(value.toFixed(2));
  cfgRangeValue.value = normalized;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, cfgRange: normalized },
  });
}
// 入力確定時（@change）にだけ保存し、1文字ごとに元に戻す履歴を積まない。
function saveSeed() {
  const raw = seedText.value.trim();
  const seed = raw === "" ? null : Number(raw);
  // エンジンは負のシードを 422 で拒否する。
  if (seed != null && !(Number.isSafeInteger(seed) && seed >= 0)) {
    error.value = "シードは0以上の整数で入力するか、空欄にしてください";
    seedText.value =
      irodori.value.seed == null ? "" : String(irodori.value.seed);
    return;
  }
  error.value = "";
  if (seed === irodori.value.seed) return;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, seed },
  });
}
function saveCaption() {
  const value = captionText.value.trim();
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, caption: value || undefined },
  });
}
function saveVoiceCaption() {
  const value = voiceCaptionText.value.trim();
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, voiceCaption: value || undefined },
  });
}
function saveStyleCaption() {
  const value = styleCaptionText.value.trim();
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, styleCaption: value || undefined },
  });
}
function migrateLegacyCaption(target: "style" | "voice") {
  const value = captionText.value.trim();
  if (!value) return;
  if (target === "style") {
    styleCaptionText.value = value;
  } else {
    voiceCaptionText.value = value;
  }
  captionText.value = "";
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: {
      ...irodori.value,
      caption: undefined,
      ...(target === "style"
        ? { styleCaption: value }
        : { voiceCaption: value }),
    },
  });
}
async function prependBracketTag(tag: string, kind: V5BracketTagKind) {
  await commitLineTextDrafts();
  const item = audioItem.value;
  if (!item || locked.value) return;
  const current = item.text;
  // 行頭に既存の [...] があるときに delivery タグを追加したらカンマ結合する
  const leading = kind === "delivery" ? current.match(/^\[[^[\]]+\]/) : null;
  const cursor = leading ? leading[0].length : 0;
  const { text: next } = applyV5BracketTag(current, cursor, tag, kind);
  if (next === current) return;
  void store.actions.COMMAND_CHANGE_AUDIO_TEXT({
    audioKey: props.activeAudioKey,
    text: next,
  });
}
async function wrapLineWithScopedTag(open: string, close: string) {
  await commitLineTextDrafts();
  const item = audioItem.value;
  if (!item || locked.value) return;
  const current = item.text;
  const next =
    current.startsWith(open) && current.endsWith(close)
      ? current.slice(open.length, current.length - close.length)
      : `${open}${current}${close}`;
  void store.actions.COMMAND_CHANGE_AUDIO_TEXT({
    audioKey: props.activeAudioKey,
    text: next,
  });
}
type StrengthKey = "captionStrength" | "referenceStrength" | "speakerStrength";
function saveAdditionalSpeakers(entries: AdditionalSpeaker[]) {
  if (
    entries.length > 3 ||
    new Set(entries.map((entry) => entry.styleId)).size !== entries.length ||
    entries.some((entry) => entry.styleId === audioItem.value?.voice.styleId)
  ) {
    error.value = "追加話者は重複なしで最大3人までです";
    return;
  }
  additionalSpeakersValue.value = entries;
  error.value = "";
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: {
      ...irodori.value,
      additionalSpeakers: entries,
      secondarySpeakerStyleId: null,
    },
  });
}
function selectAdditionalSpeaker(index: number, voice: Voice | undefined) {
  const entries = additionalSpeakersValue.value.map((entry) => ({ ...entry }));
  if (!voice) {
    if (index < entries.length) entries.splice(index, 1);
  } else if (index === entries.length && entries.length < 3) {
    entries.push({ styleId: voice.styleId, strength: 0.5 });
  } else if (index < entries.length) {
    entries[index].styleId = voice.styleId;
  }
  saveAdditionalSpeakers(entries);
}
function saveAdditionalStrength(index: number, input: number | null) {
  const strength = Number(input);
  if (!Number.isFinite(strength) || strength < 0 || strength > 1) {
    error.value = "強度は0〜1の数値だけ指定できます";
    additionalSpeakersValue.value = irodori.value.additionalSpeakers.map(
      (entry) => ({ ...entry }),
    );
    return;
  }
  const entries = additionalSpeakersValue.value.map((entry) => ({ ...entry }));
  if (!entries[index]) return;
  entries[index].strength = Number(strength.toFixed(2));
  saveAdditionalSpeakers(entries);
}
function saveStrength(key: StrengthKey, input: number | null) {
  const value = Number(input);
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    error.value = "強度は0〜1の数値だけ指定できます";
    if (key === "captionStrength") {
      captionStrengthValue.value = irodori.value.captionStrength;
    } else if (key === "referenceStrength") {
      referenceStrengthValue.value = irodori.value.referenceStrength;
    } else {
      speakerStrengthValue.value = irodori.value.speakerStrength;
    }
    return;
  }
  error.value = "";
  const normalized = Number(value.toFixed(key === "speakerStrength" ? 2 : 1));
  if (key === "captionStrength") captionStrengthValue.value = normalized;
  else if (key === "referenceStrength")
    referenceStrengthValue.value = normalized;
  else speakerStrengthValue.value = normalized;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, [key]: normalized },
  });
}
// 「基本の話者＋追加話者」を足し合わせた埋め込みと組み合わせの値を、エンジンに話者として保存する。
const mixSaveName = ref("");
const mixSwitchAfterSave = ref(true);
const mixSaving = ref(false);
const mixSaveStatus = ref("");
const mixSaveFailed = ref(false);
watch(
  () => props.activeAudioKey,
  () => {
    mixSaveStatus.value = "";
  },
);
function engineEndpoint() {
  const info = store.state.engineInfos[props.engineId];
  if (!info) return undefined;
  return createEngineUrl({
    ...info,
    port: store.state.altPortInfos[props.engineId] ?? info.defaultPort,
  });
}
async function saveLineMix() {
  const item = audioItem.value;
  const endpoint = engineEndpoint();
  const name = mixSaveName.value.trim();
  if (!item || !endpoint || !name || mixSaving.value || locked.value) return;
  mixSaving.value = true;
  mixSaveFailed.value = false;
  mixSaveStatus.value = "保存中…";
  const audioKey = props.activeAudioKey;
  try {
    const response = await irodoriRequest(endpoint, "/irodori/line-mix/save", {
      method: "POST",
      body: {
        name,
        speakerStyleId: item.voice.styleId,
        speakerStrength: irodori.value.speakerStrength,
        additionalSpeakers: irodori.value.additionalSpeakers,
      },
      timeoutMs: 60000,
    });
    if (!response.ok) {
      let detail = `通信エラー (${response.status})`;
      try {
        detail =
          ((await response.json()) as { detail?: string }).detail ?? detail;
      } catch {
        // 本文が JSON でなければ状態コードだけ出す
      }
      throw new Error(detail);
    }
    const result = (await response.json()) as { speakerUuid?: string };
    mixSaveName.value = "";
    // 話者一覧はエンジンが保存のときに作り直しているので、ここでは読み込むだけでよい
    await store.actions.LOAD_CHARACTER({ engineId: props.engineId });
    const character = (store.state.characterInfos[props.engineId] ?? []).find(
      (info) => info.metas.speakerUuid === result.speakerUuid,
    );
    const style = character?.metas.styles[0];
    if (mixSwitchAfterSave.value && character && style) {
      await store.actions.COMMAND_MULTI_CHANGE_VOICE({
        audioKeys: [audioKey],
        voice: {
          engineId: props.engineId,
          speakerId: character.metas.speakerUuid,
          styleId: style.styleId,
        },
      });
      // 足し合わせ済みなので、強度 1・追加話者なしにすると同じ声になる
      const current = store.state.audioItems[audioKey]?.irodori;
      await store.actions.COMMAND_SET_IRODORI_SETTINGS({
        audioKey,
        irodori: {
          ...current,
          speakerStrength: 1,
          additionalSpeakers: [],
          secondarySpeakerStyleId: null,
        },
      });
    }
    mixSaveStatus.value = `「${name}」を話者として保存しました`;
  } catch (cause) {
    mixSaveFailed.value = true;
    mixSaveStatus.value =
      cause instanceof Error ? cause.message : "保存に失敗しました";
  } finally {
    mixSaving.value = false;
  }
}
function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") resolve(reader.result);
      else reject(new Error("音声リファレンスを読み込めませんでした"));
    };
    reader.onerror = () =>
      reject(
        reader.error ?? new Error("音声リファレンスを読み込めませんでした"),
      );
    reader.readAsDataURL(file);
  });
}
async function handleReferenceFileChange(value: File | File[] | null) {
  const file = Array.isArray(value) ? value[0] : value;
  error.value = "";
  if (file == null) {
    clearReferenceAudio();
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    referenceFile.value = null;
    error.value = "音声リファレンスは10MB以下にしてください";
    return;
  }
  if (file.type && !file.type.startsWith("audio/")) {
    referenceFile.value = null;
    error.value = "音声ファイルを選択してください";
    return;
  }
  try {
    const dataUrl = await readFileAsDataUrl(file);
    void store.actions.COMMAND_SET_IRODORI_SETTINGS({
      audioKey: props.activeAudioKey,
      irodori: {
        ...irodori.value,
        referenceAudio: {
          dataUrl,
          mime: file.type || "audio/wav",
          name: file.name,
        },
      },
    });
  } catch (cause) {
    referenceFile.value = null;
    error.value = cause instanceof Error ? cause.message : String(cause);
  }
}
function clearReferenceAudio() {
  stopReferenceAudio();
  error.value = "";
  referenceFile.value = null;
  void store.actions.COMMAND_SET_IRODORI_SETTINGS({
    audioKey: props.activeAudioKey,
    irodori: { ...irodori.value, referenceAudio: undefined },
  });
}
async function playReferenceAudio() {
  const dataUrl = irodori.value.referenceAudio?.dataUrl;
  if (dataUrl == undefined) return;
  stopReferenceAudio();
  const audio = new Audio(dataUrl);
  referenceAudio.value = audio;
  audio.addEventListener("ended", () => {
    if (referenceAudio.value !== audio) return;
    referenceAudioPlaying.value = false;
    referenceAudio.value = null;
  });
  audio.addEventListener("error", () => {
    if (referenceAudio.value !== audio) return;
    referenceAudioPlaying.value = false;
    referenceAudio.value = null;
    error.value = "音声リファレンスを再生できませんでした";
  });
  try {
    await audio.play();
    referenceAudioPlaying.value = true;
  } catch {
    if (referenceAudio.value === audio) {
      referenceAudio.value = null;
      error.value = "音声リファレンスを再生できませんでした";
    }
  }
}
function stopReferenceAudio() {
  const audio = referenceAudio.value;
  if (audio == null) {
    referenceAudioPlaying.value = false;
    return;
  }
  audio.pause();
  audio.currentTime = 0;
  referenceAudio.value = null;
  referenceAudioPlaying.value = false;
}
onBeforeUnmount(stopReferenceAudio);
function adjustSeed(delta: number) {
  const current = Number(seedText.value);
  // 0 から「1減らす」を押しても負にしない。
  seedText.value = String(
    Math.max(0, (Number.isFinite(current) ? current : 0) + delta),
  );
  saveSeed();
}
// セリフ1行だけの音声生成と再生。連続再生と違い、対象は選択中の行のみ。
// 停止はツールバーの既存ボタンに任せる。
const linePlaying = ref(false);
const lineFailure = ref<{ audioKey: AudioKey; message: string }>();
// 失敗した行を選んでいるときだけ出す。ほかの行に移ったら、その行の失敗に見えないよう隠す
const lineError = computed(() =>
  lineFailure.value?.audioKey === props.activeAudioKey
    ? lineFailure.value.message
    : "",
);
// 原因になった文字や参照音声などを直したら、前の失敗は消す
watch(
  () => lineFailure.value && store.state.audioItems[lineFailure.value.audioKey],
  (item, before) => {
    if (before != undefined && item != undefined) lineFailure.value = undefined;
  },
  { deep: true },
);
// 打っている途中（まだ確定していない文字）でも押せるようにする
const canPlayActiveLine = computed(() => {
  const text = lineTextDraft(props.activeAudioKey) ?? audioItem.value?.text;
  return (text ?? "").trim().length > 0;
});
async function playActiveLine() {
  if (linePlaying.value || locked.value) return;
  if (!canPlayActiveLine.value) {
    return;
  }
  const audioKey = props.activeAudioKey;
  linePlaying.value = true;
  lineFailure.value = undefined;
  try {
    await commitLineTextDrafts();
    if (store.state.audioItems[audioKey]?.text.trim() === "") return;
    await store.actions.PLAY_AUDIO({ audioKey });
  } catch (cause) {
    const message =
      handlePossiblyNotMorphableError(cause) ??
      (await describeEngineError(cause));
    lineFailure.value = { audioKey, message };
  } finally {
    linePlaying.value = false;
  }
}
const speedScaleSlider: PreviewSliderHelper = previewSliderHelper({
  modelValue: () => query.value?.speedScale ?? null,
  disable: () => locked.value || !supportedFeatures.value?.adjustSpeedScale,
  max: SLIDER_PARAMETERS.speedScale.max,
  min: SLIDER_PARAMETERS.speedScale.min,
  step: SLIDER_PARAMETERS.speedScale.step,
  scrollStep: SLIDER_PARAMETERS.speedScale.scrollStep,
  scrollMinStep: SLIDER_PARAMETERS.speedScale.scrollMinStep,
  onChange: (speedScale: number) =>
    store.actions.COMMAND_MULTI_SET_AUDIO_SPEED_SCALE({
      audioKeys: selectedAudioKeys.value,
      speedScale,
    }),
});
const handleSpeedScaleChange = (inputValue: string | number | null) => {
  if (inputValue == null) throw new Error("inputValue is null");
  const speedScale = adjustSliderValue(
    inputValue.toString(),
    SLIDER_PARAMETERS.speedScale.min(),
    SLIDER_PARAMETERS.speedScale.max(),
  );
  return speedScaleSlider.qSliderProps.onChange(speedScale);
};
const adjustSliderValue = (
  inputStr: string,
  minimalVal: number,
  maximamVal: number,
) => {
  const inputNum = Number(convertFullWidthNumbers(inputStr));
  if (Number.isNaN(inputNum)) return minimalVal;
  return Math.min(Math.max(inputNum, minimalVal), maximamVal);
};
const convertFullWidthNumbers = (inputStr: string) => {
  const numberConversionMap = [
    ["０", "0"],
    ["１", "1"],
    ["２", "2"],
    ["３", "3"],
    ["４", "4"],
    ["５", "5"],
    ["６", "6"],
    ["７", "7"],
    ["８", "8"],
    ["９", "9"],
    ["．", "."],
    ["・", "."],
    ["－", "-"],
  ];
  let convertedInputStr = inputStr;
  for (const [pattern, replacement] of numberConversionMap) {
    convertedInputStr = convertedInputStr.replace(
      new RegExp(pattern, "g"),
      replacement,
    );
  }
  return convertedInputStr;
};
const durations = computed(() => [
  { label: "自動", value: null },
  ...(isV5.value ? [3, 5, 10, 15, 30, 45, 60] : [3, 5, 10, 15, 30]).map(
    (value) => ({ label: `${value}秒`, value }),
  ),
]);
const scheduleModes = [
  { label: "sway", value: "sway" },
  { label: "linear", value: "linear" },
];
const englishReadings: { label: string; value: IrodoriEnglishReading }[] = [
  { label: "カタカナで読む", value: "katakana" },
  { label: "ひらがなで読む", value: "hiragana" },
  { label: "変換しない（英字のまま）", value: "off" },
];
const englishSpacings: { label: string; value: IrodoriEnglishSpacing }[] = [
  { label: "語ごとに区切る", value: "keep" },
  { label: "つなげて読む", value: "join" },
];
const kanaStyles: { label: string; value: IrodoriKanaStyle }[] = [
  { label: "カタカナのまま", value: "katakana" },
  { label: "ひらがなにする", value: "hiragana" },
];
const tokenSplits: { label: string; value: IrodoriTokenSplit }[] = [
  { label: "使う", value: "on" },
  { label: "使わない", value: "off" },
];
const lengthChecks: { label: string; value: IrodoriLengthCheck }[] = [
  { label: "測り直す", value: "on" },
  { label: "測り直さない", value: "off" },
];
const locked = computed(() => store.getters.UI_LOCKED);
const showStepsQualityWarning = computed(
  () => stepsValue.value < defaultSteps.value,
);
const primaryCharacter = computed(() =>
  (store.state.characterInfos[props.engineId] ?? []).find(
    (character) =>
      character.metas.speakerUuid === audioItem.value?.voice.speakerId &&
      character.metas.styles.some(
        (style) => style.styleId === audioItem.value?.voice.styleId,
      ),
  ),
);
const hasActiveSpeakerSource = computed(
  () =>
    Boolean(referenceAudioName.value) ||
    additionalSpeakersValue.value.length > 0 ||
    (primaryCharacter.value != undefined &&
      primaryCharacter.value.metas.speakerName !== "話者なし" &&
      speakerStrengthValue.value > 0),
);
const voiceCaptionHint = computed(() => {
  if (!voiceCaptionSupported.value) {
    return "いまのモデル（MeanFlow）では使えません。PDD か通常の v5 モデルで使えます";
  }
  if (hasActiveSpeakerSource.value) {
    return "話者・音声参照と声質キャプションは併用できません。使うときは話者を「話者なし」にしてください";
  }
  return "声質・人物像の指示。例: 明るく透明感のある若い女性の声。空欄ならランダムな声質";
});
// 話速だけは VOICEVOX 本体と同じく、複数選択中の全行に適用される。
const speedTargetCount = computed(() => selectedAudioKeys.value.length);
</script>

<style scoped>
.irodori-settings {
  border-left: 3px solid var(--color-primary);
  background: var(--color-background);
  color: var(--color-display);
  /* 幅はウィンドウではなくスプリッターで決まるので、狭いレイアウトへの
     切り替えはこのパネル自身の幅（@container）で判定する。 */
  container-type: inline-size;
}
.settings-stack {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.settings-title {
  margin: 0;
  font-size: 1.1rem;
  font-weight: 700;
  line-height: 1.4;
}
.settings-card {
  overflow: hidden;
  border: 1px solid rgba(var(--color-display-rgb), 0.16);
  border-radius: 10px;
  background: var(--color-surface);
  color: var(--color-display);
}
.settings-card-heading {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 12px 14px;
  background: rgba(var(--color-primary-rgb), 0.07);
  font-weight: 700;
}
.settings-card-heading small,
.settings-hint {
  color: rgba(var(--color-display-rgb), 0.65);
  font-size: 0.75rem;
  font-weight: 400;
}
.settings-card-body {
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 14px;
}
.settings-label {
  font-size: 0.85rem;
  font-weight: 700;
}
.primary-voice {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  font-weight: 600;
}
.primary-voice img {
  width: 32px;
  height: 32px;
  object-fit: cover;
  border-radius: 5px;
}
.strength-row,
.additional-speaker-row {
  display: grid;
  grid-template-columns: minmax(112px, 1fr) minmax(88px, 1.3fr) 74px 28px;
  align-items: center;
  gap: 8px;
  min-width: 0;
}
.strength-row label {
  font-size: 0.83rem;
}
.strength-row > :deep(.q-slider) {
  min-width: 0;
}
.strength-row > :deep(.q-field),
.additional-speaker-row > :deep(.q-field) {
  width: 74px;
  min-width: 0;
}
.strength-row :deep(.q-field__native),
.additional-speaker-row :deep(.q-field__native) {
  min-width: 0;
  text-align: center;
  font-variant-numeric: tabular-nums;
}
/* 幅が狭い欄なので、余白を詰めて上下ボタンを出さず、「0.58」が全部見えるようにする */
.strength-row :deep(.q-field__control),
.additional-speaker-row :deep(.q-field__control) {
  padding: 0 6px;
}
.strength-row :deep(input[type="number"]),
.additional-speaker-row :deep(input[type="number"]) {
  appearance: textfield;
}
.strength-row :deep(input[type="number"]::-webkit-inner-spin-button),
.additional-speaker-row :deep(input[type="number"]::-webkit-inner-spin-button) {
  appearance: none;
  margin: 0;
}
.primary-strength-row,
.speed-row {
  grid-template-columns: minmax(112px, 1fr) minmax(88px, 1.3fr) 74px;
}
.additional-strength {
  min-width: 0;
}
.additional-speaker-row > :deep(.character-button) {
  width: 100%;
}
.add-speaker-row > :deep(.character-button) {
  width: 100%;
  border-style: dashed;
}
.settings-hint {
  margin: 0;
}
.mix-save-row {
  margin-left: 0;
}
.strength-value {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.advanced-settings {
  border: 1px solid rgba(var(--color-display-rgb), 0.16);
}
.advanced-settings :deep(.q-item) {
  background: rgba(var(--color-primary-rgb), 0.06);
  color: var(--color-display);
}
.settings-action {
  /* パネルの余白の分も覆い、下の欄の文字がボタンのまわりに見えないようにする */
  position: sticky;
  bottom: -16px;
  z-index: 2;
  margin: 0 -16px -16px;
  padding: 10px 16px 14px;
  border-top: 1px solid rgba(var(--color-display-rgb), 0.16);
  background: var(--color-background);
}
.line-error {
  display: flex;
  gap: 6px;
  margin-bottom: 8px;
  color: var(--q-negative, #c10015);
  font-size: 0.8rem;
  line-height: 1.5;
}
/* 空白の無い長い文でも、右端で切れずに折り返す */
.line-error span {
  min-width: 0;
  overflow-wrap: anywhere;
}
.settings-action :deep(.q-btn) {
  min-height: 44px;
}
@container (max-width: 360px) {
  .strength-row,
  .additional-speaker-row {
    grid-template-columns: minmax(90px, 1fr) minmax(70px, 1fr) 64px 24px;
    gap: 5px;
  }
  .primary-strength-row,
  .speed-row {
    grid-template-columns: minmax(90px, 1fr) minmax(70px, 1fr) 64px;
  }
  .strength-row > :deep(.q-field),
  .additional-speaker-row > :deep(.q-field) {
    width: 64px;
  }
}
/* さらに狭いと 3 列が収まらず数値欄がはみ出すので、ラベル（追加話者は
   話者ボタン）を 1 行目に出し、2 行目にスライダーと数値を並べる。 */
@container (max-width: 295px) {
  .strength-row,
  .additional-speaker-row {
    grid-template-columns: minmax(0, 1fr) 64px 24px;
    row-gap: 2px;
  }
  .primary-strength-row,
  .speed-row {
    grid-template-columns: minmax(0, 1fr) 64px;
  }
  /* QInput の根要素も <label class="q-field"> なので除く。 */
  .strength-row > label:not(.q-field),
  .additional-speaker-row > :deep(.character-button) {
    grid-column: 1 / -1;
  }
}
.irodori-settings :deep(.irodori-number-input .q-field__control) {
  padding-right: 0;
}
/*
 * Quasarはヒント用に固定の20pxを確保し（.q-field--with-bottom の padding-bottom）、
 * さらに未フォーカス時に transform: translateY(100%) でヒントを下へずらす。
 * 3列に並ぶCFG欄は幅が狭くヒントが2行に折り返すため、予約された20pxをはみ出して
 * 次の行のラベルに重なっていた。ヒントを通常フローに戻し、フィールド自身が
 * ヒントの高さぶん伸びるようにして、折り返しても重ならないようにする。
 */
.irodori-settings :deep(.q-field--with-bottom) {
  padding-bottom: 0;
}
.irodori-settings :deep(.q-field .q-field__bottom) {
  position: static;
  transform: none;
  min-height: 0;
  padding: 3px 0 2px;
  line-height: 1.25;
  overflow: visible;
}
.irodori-settings :deep(.q-field .q-field__bottom .q-field__messages) {
  line-height: 1.25;
}
.irodori-settings :deep(.irodori-cfg-row .q-field__bottom) {
  padding: 3px 2px 2px;
}
.irodori-settings :deep(.irodori-cfg-row) {
  align-items: stretch;
}
.irodori-settings :deep(.irodori-number-input .q-field__native[type="number"]) {
  appearance: textfield;
  -moz-appearance: textfield;
  color-scheme: light;
}
.irodori-settings
  :deep(
    .irodori-number-input
      .q-field__native[type="number"]::-webkit-inner-spin-button
  ),
.irodori-settings
  :deep(
    .irodori-number-input
      .q-field__native[type="number"]::-webkit-outer-spin-button
  ) {
  appearance: none;
  -webkit-appearance: none;
  margin: 0;
}
.irodori-number-stepper {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 2px 0;
}
.irodori-number-stepper :deep(.q-btn) {
  width: 24px;
  min-width: 24px;
  height: 15px;
  min-height: 15px;
  padding: 0;
  border: 1px solid rgba(var(--color-primary-rgb), 0.42);
  border-radius: 4px;
  color: var(--color-primary);
  background: rgba(var(--color-primary-rgb), 0.08);
  transition:
    background-color 120ms ease,
    color 120ms ease,
    transform 120ms ease;
}
.irodori-number-stepper :deep(.q-btn:hover) {
  background: var(--color-primary);
  color: var(--color-display-on-primary);
}
.irodori-number-stepper :deep(.q-btn:active) {
  transform: scale(0.92);
}
.irodori-number-stepper :deep(.q-icon) {
  font-size: 13px;
}
:global(:root[is-dark-theme="true"])
  .irodori-settings
  :deep(.irodori-number-input .q-field__native[type="number"]) {
  color-scheme: dark;
}
:global(:root[is-dark-theme="true"]) .irodori-number-stepper :deep(.q-btn) {
  border-color: rgba(var(--color-primary-rgb), 0.58);
  color: var(--color-primary);
  background: rgba(var(--color-primary-rgb), 0.12);
}
:global(:root[is-dark-theme="true"])
  .irodori-number-stepper
  :deep(.q-btn:hover) {
  background: var(--color-primary);
  color: var(--color-display-on-primary);
}
.v5-legacy-caption-note {
  padding: 6px 8px;
  border-radius: 6px;
  border: 1px dashed rgba(var(--color-primary-rgb), 0.4);
}
.v5-tag-helper {
  border: 1px solid rgba(128, 128, 128, 0.25);
  border-radius: 6px;
}
.v5-tag-helper-body {
  padding: 6px 8px 10px;
}
.v5-tag-group-title {
  font-size: 0.72rem;
  opacity: 0.78;
  margin-bottom: 4px;
}
.v5-tag-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.v5-bracket-chip {
  border: 1px solid rgba(128, 128, 128, 0.3);
  border-radius: 4px;
  padding: 1px 6px;
}
</style>
