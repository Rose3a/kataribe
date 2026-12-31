<template>
  <div class="speaker-train-tutorial q-gutter-y-md">
    <!-- Quick TOC chips -->
    <div class="row items-center q-gutter-xs">
      <QChip
        v-for="item in tocItems"
        :key="item.id"
        clickable
        outline
        dense
        color="primary"
        :icon="item.icon"
        :label="item.label"
        class="toc-chip"
        @click="scrollToSection(item.id)"
      />
    </div>

    <!-- 0. Ethics / rules banner -->
    <QBanner rounded class="warning-callout">
      <template #avatar>
        <QIcon name="warning" color="warning" />
      </template>
      <div class="text-weight-bold q-mb-xs">最初に確認する大事なルール</div>
      <div class="text-body2">
        学習に使ってよいのは、<strong>「自分の声」</strong>または<strong>「音声合成の学習に使ってよいと本人・権利者から明示的な許可を得た音声」</strong>だけです。ネット上の動画・配信・アニメ・ゲームの音声や他人の声を無断で使ったり、なりすましに使ったりしないでください。
      </div>
    </QBanner>

    <!-- 1. Basics -->
    <section id="st-basics" class="section-block">
      <h3 class="section-title">
        <QIcon name="lightbulb" color="primary" size="sm" />
        1. そもそも「話者埋め込みの学習」って何？
      </h3>
      <p class="text-body2 q-mb-sm">
        話者埋め込みとは、その人の声の特徴（声の高さ・響き・話し方のクセなど）をぎゅっとまとめた<strong>「声のレシピカード」</strong>のような小さなファイル
        1 個のことです。
      </p>
      <p class="text-body2 q-mb-sm">
        kataribe の話者学習は、<strong
          >AI 本体（ベースモデル）を書き換えずに</strong
        >、このレシピカードだけを音声から作ります。そのため家庭用 PC
        でも数分（GPU なら VRAM 約 2 GB）で完了し、TensorRT でも plan
        の作り直しなしでそのまま使えます。
      </p>
      <div class="compare-grid">
        <QCard flat bordered class="q-pa-md info-card">
          <div class="row items-center q-gutter-x-xs q-mb-xs">
            <QIcon name="graphic_eq" color="blue-grey" />
            <span class="text-weight-bold">音声参照（ゼロショット）</span>
          </div>
          <div class="text-body2 tutorial-muted">
            短い音声 1
            本をその場で真似して話します。手軽ですが、渡した音声の調子や音質に結果が左右されやすいです。
          </div>
        </QCard>
        <QCard flat bordered class="q-pa-md info-card highlight-card">
          <div class="row items-center q-gutter-x-xs q-mb-xs">
            <QIcon name="school" color="primary" />
            <span class="text-weight-bold">話者埋め込みの学習（この機能）</span>
          </div>
          <div class="text-body2">
            たくさんの音声からその人らしい声・話し方・話速を覚えた専用ファイルを作ります。毎回参照音声を置かずに安定して話せます。
          </div>
        </QCard>
        <QCard flat bordered class="q-pa-md info-card">
          <div class="row items-center q-gutter-x-xs q-mb-xs">
            <QIcon name="memory" color="blue-grey" />
            <span class="text-weight-bold">モデル本体の追加学習</span>
          </div>
          <div class="text-body2 tutorial-muted">
            AI 本体を丸ごと作り直す大規模な作業です。高性能な GPU
            と長い時間が必要になります。話者学習はこれよりずっと軽くて安全です。
          </div>
        </QCard>
      </div>
    </section>

    <!-- 2. Preparation -->
    <section id="st-prep" class="section-block">
      <h3 class="section-title">
        <QIcon name="checklist" color="primary" size="sm" />
        2. 準備するもの（3 つだけ）
      </h3>
      <div class="prep-list q-gutter-y-sm">
        <QCard flat bordered class="q-pa-md info-card">
          <div class="row items-center q-gutter-x-xs q-mb-xs">
            <QBadge color="primary" label="1" />
            <span class="text-weight-bold">音声ファイルを入れたフォルダ</span>
          </div>
          <ul class="bullet-list text-body2 q-my-none">
            <li>
              対応形式は <code>.wav</code> / <code>.flac</code> /
              <code>.ogg</code> /
              <code>.mp3</code>（中のサブフォルダも自動で探します）。
            </li>
            <li>
              長さは <strong>1 本あたり 1〜30 秒</strong>（1 秒未満・30
              秒超えは自動で除外されます）。合計
              <strong>10 分以上</strong>
              あると安定しやすいですが、まずは 3〜5 分ほどで試すこともできます。
            </li>
            <li>
              BGM・効果音・別の人の声・強い反響が少ないクリアな話し声がおすすめです。会話や朗読など色々な抑揚があると表現力が上がります。前後の無音は自動で詰めるため、細かいカットは不要です。
            </li>
          </ul>
        </QCard>

        <QCard flat bordered class="q-pa-md info-card">
          <div class="row items-center q-gutter-x-xs q-mb-xs">
            <QBadge color="primary" label="2" />
            <span class="text-weight-bold"
              >セリフのテキスト（無くても OK！）</span
            >
          </div>
          <ul class="bullet-list text-body2 q-my-none">
            <li>
              テキスト無しでもそのまま始められます。内蔵の音声認識（Haas-ja-v1.5・CPU
              で動作）が自動で書き起こします（初回のみ約 682 MB を自動取得）。
            </li>
            <li>
              精度を上げたい場合は、音声と同じ名前の
              <code>.txt</code>（例: <code>voice01.wav</code> と
              <code>voice01.txt</code>）または Style-Bert-VITS2 形式の
              <code>*.list</code>（<code>esd.list</code>
              など）を同じフォルダに置きます。
            </li>
            <li>
              既定で「付属のテキストも書き起こしで確かめる」がオンになっているため、音声とズレたテキストが混ざっていても自動で書き起こしに置き換えます。
            </li>
          </ul>
        </QCard>

        <QCard flat bordered class="q-pa-md info-card">
          <div class="row items-center q-gutter-x-xs q-mb-xs">
            <QBadge color="primary" label="3" />
            <span class="text-weight-bold"
              >ベースモデル（ここが一番つまずきやすいポイント）</span
            >
          </div>
          <ul class="bullet-list text-body2 q-my-none">
            <li>
              最初から
              <strong>Irodori-TTS v5 Small</strong>
              が選ばれています。手元に無ければ、学習を始めるときに自動で取得します（約
              4.7GB）。
            </li>
            <li>
              ほかに選べるのは、手元にダウンロード済みの
              <strong
                >v5 Small 系 / v4.1 Small 系の通常モデル（bf16 / fp32）</strong
              >
              です。量子化版（INT4 / W8A8）や MeanFlow・Large
              は学習のベースには選べません。
            </li>
            <li>
              v4.1 Small など、別のモデルが一覧に見当たらないときは、先に「3.
              モデル選択」でダウンロードしてください。
            </li>
            <li>
              <strong>安心ポイント：</strong
              >フルモデルで学習して作った話者ファイル（v5 なら
              <code>.v5.speaker.safetensors</code>）は、そのあと
              <strong
                >PDD 2step / 4step・W8A8・INT4・TensorRT・win-triton</strong
              >
              でもそのまま使えます（TensorRT の plan 作り直し不要）。v5
              で作った話者は v5 系、v4 で作った話者は v4 系で使い、同じ名前でも
              v4 版と v5 版は共存できます。
            </li>
            <li>
              Rust 版エンジンでは話者学習を使えません。必要に応じて「設定 →
              オプション → 使用エンジン」で Python 版に切り替えてください。
            </li>
          </ul>
          <div class="q-mt-sm">
            <QBtn
              flat
              dense
              noCaps
              color="primary"
              icon="download"
              label="「3. モデル選択」へ移動してベースモデルを準備する"
              @click="emit('goToModelStep')"
            />
          </div>
        </QCard>
      </div>
    </section>

    <!-- 3. First 5 steps -->
    <section id="st-steps" class="section-block">
      <h3 class="section-title">
        <QIcon name="play_circle" color="primary" size="sm" />
        3. はじめての学習 5 ステップ（最初は既定のままで OK！）
      </h3>
      <div class="steps-list q-gutter-y-sm">
        <div
          v-for="(step, idx) in guideSteps"
          :key="step.title"
          class="step-row"
        >
          <div class="step-number">{{ idx + 1 }}</div>
          <div class="col min-width-0">
            <div class="text-weight-bold text-body2">{{ step.title }}</div>
            <div class="text-body2 tutorial-muted">{{ step.body }}</div>
          </div>
        </div>
      </div>
    </section>

    <!-- 4. Charts & jargon -->
    <section id="st-charts" class="section-block">
      <h3 class="section-title">
        <QIcon name="insights" color="primary" size="sm" />
        4. グラフと専門用語のかんたん見方
      </h3>
      <QBanner rounded class="tutorial-callout q-mb-sm">
        <template #avatar>
          <QIcon name="star" color="primary" />
        </template>
        <div class="text-weight-bold q-mb-xs">
          まず見るのは 1 つだけ：「オレンジの線（検証 loss）」
        </div>
        <div class="text-body2">
          <strong>loss（ロス）</strong
          >はお手本（用意した音声）と今の話者の<strong>ズレの大きさ</strong>です。<strong>数字が低いほど似ている・上手</strong>という意味になります。
        </div>
      </QBanner>

      <div class="glossary-grid q-mb-sm">
        <QCard flat bordered class="q-pa-sm info-card">
          <div class="text-weight-bold text-body2 q-mb-xs">
            <span class="dot-legend dot-blue" />青の線（学習 loss）
          </div>
          <div class="text-caption tutorial-muted">
            練習問題でのズレです。毎回ランダムな条件で測るためギザギザ揺れます（薄い線が元の値、濃い線が平滑化した線）。
          </div>
        </QCard>
        <QCard flat bordered class="q-pa-sm info-card">
          <div class="text-weight-bold text-body2 q-mb-xs">
            <span class="dot-legend dot-orange" />オレンジの点・線（検証 loss）
          </div>
          <div class="text-caption tutorial-muted">
            本番テストでのズレです。学習に使わず取っておいた音声（24
            本以上のとき自動で 5% 確保）を毎回同じ条件で採点します。
          </div>
        </QCard>
        <QCard flat bordered class="q-pa-sm info-card">
          <div class="text-weight-bold text-body2 q-mb-xs">
            ステップ 0（ゼロショット）
          </div>
          <div class="text-caption tutorial-muted">
            まだ 1
            回も学習する前の出発点です。ここからオレンジの線が下がって「ゼロショット比
            -○%」になっていれば順調です。
          </div>
        </QCard>
        <QCard flat bordered class="q-pa-sm info-card">
          <div class="text-weight-bold text-body2 q-mb-xs">
            途中からオレンジが上がったら？（過学習）
          </div>
          <div class="text-caption tutorial-muted">
            練習用の音声だけを丸暗記し始めた合図です。既定の「保存する話者：検証
            loss が一番低いとき」なら一番成績が良かった時点を自動保存します。
          </div>
        </QCard>
      </div>

      <QExpansionItem
        dense
        denseToggle
        icon="show_chart"
        label="その他の小さなグラフの意味（見たい人向け）"
        class="expansion-box"
      >
        <dl class="term-list text-body2 q-pa-sm q-my-none">
          <dt>時間予測の誤差（秒）</dt>
          <dd>
            セリフを読み上げる長さ（話速・間）をどれくらい当てられているかを表します。低いほど実際のテンポに近いです。
          </dd>
          <dt>学習率</dt>
          <dd>
            1 回の更新で話者をどれだけ動かすかの大きさです。既定の
            <code>cosine</code>
            では、最初に少し上げてから最後に向けてゆっくり下げて仕上げます。
          </dd>
          <dt>勾配ノルム</dt>
          <dd>
            修正の勢いの大きさです。序盤は大きく、落ち着くと小さくなります。極端に跳ね続けるときだけ要注意です。
          </dd>
          <dt>初期値（ゼロショット）からの変化（%）</dt>
          <dd>
            出発点から話者ファイルがどれくらい動いたかの目安です。少しずつ増えてなだらかに落ち着けば自然です。
          </dd>
        </dl>
      </QExpansionItem>
    </section>

    <!-- 5. Tuning (intermediate) -->
    <section id="st-tuning" class="section-block">
      <QExpansionItem
        dense
        denseToggle
        icon="tune"
        label="5. 慣れてきたら調整できる設定（中級向け）"
        class="expansion-box"
      >
        <dl class="term-list text-body2 q-pa-sm q-my-none">
          <dt>話速も学習する</dt>
          <dd>
            既定はオンで、ゆっくり／早口などの話す速さや間も覚えます。声色だけ寄せて速さはベースに任せたいときはオフにします。
          </dd>
          <dt>トークン数（64 / 16）</dt>
          <dd>
            既定の
            <code>64</code> は表現力重視です。癖を控えめに平均化したいときは
            <code>16</code> を試してみてください。
          </dd>
          <dt>初期値の作り方（K-Means・ノルム復元 / 区間平均）</dt>
          <dd>
            既定の
            <code>K-Means・ノルム復元</code>
            は多彩な発話から特徴を取り出す方式です。<code>区間平均</code>
            は従来のシンプルな平均化方式です。
          </dd>
          <dt>ステップ数</dt>
          <dd>
            まずは既定の
            <code>80</code>
            で試しましょう。オレンジの線が最後まで下がり続けているなら
            <code>150〜300</code> などに増やして再挑戦できます（<code>0</code>
            は初期化のみで学習なし）。
          </dd>
          <dt>過去の設定 / 比べる学習</dt>
          <dd>
            学習の記録は
            <code>.train.json</code>
            に残ります。「過去の設定」で前回の値を呼び出したり、「比べる学習」でグラフを重ねて違いを確認したりできます。
          </dd>
        </dl>
      </QExpansionItem>
    </section>

    <!-- 6. FAQ -->
    <section id="st-faq" class="section-block">
      <QExpansionItem
        dense
        denseToggle
        icon="help_outline"
        label="6. よくあるつまずき Q&amp;A"
        class="expansion-box"
      >
        <div class="q-pa-sm q-gutter-y-sm text-body2">
          <div v-for="faq in faqs" :key="faq.q" class="faq-item">
            <div class="text-weight-bold">Q. {{ faq.q }}</div>
            <div class="tutorial-muted">A. {{ faq.a }}</div>
          </div>
        </div>
      </QExpansionItem>
    </section>

    <!-- 7. Action footer -->
    <section class="section-block q-pt-xs">
      <QBanner
        v-if="!speakerTrainAvailable"
        rounded
        class="tutorial-callout q-mb-sm"
      >
        <template #avatar>
          <QIcon name="info" color="primary" />
        </template>
        <div class="row items-center justify-between q-gutter-sm">
          <div class="col text-body2" style="min-width: 220px">
            <template v-if="isRustEngine">
              現在は
              <strong>Rust 版エンジン</strong>
              のため話者学習は使えません。「設定 → オプション → 使用エンジン」で
              Python 版に切り替えてください。
            </template>
            <template v-else>
              現在のエンジン構成では話者学習を利用できません。「設定 →
              オプション」でエンジン設定を確認してください。
            </template>
          </div>
          <QBtn
            outline
            noCaps
            icon="settings"
            label="オプション設定を開く"
            @click="emit('openOption')"
          />
        </div>
      </QBanner>

      <div class="row items-center q-gutter-sm">
        <QBtn
          color="primary"
          unelevated
          noCaps
          icon="school"
          label="話者学習の画面を開く"
          :disable="!speakerTrainAvailable"
          @click="emit('openSpeakerTrain')"
        />
        <QBtn
          outline
          noCaps
          icon="download"
          label="3. モデル選択でベースモデルを準備する"
          @click="emit('goToModelStep')"
        />
      </div>
    </section>
  </div>
</template>

<script setup lang="ts">
defineProps<{
  speakerTrainAvailable: boolean;
  isRustEngine: boolean;
}>();

const emit = defineEmits<{
  openSpeakerTrain: [];
  openOption: [];
  goToModelStep: [];
}>();

const tocItems = [
  { id: "st-basics", icon: "lightbulb", label: "しくみ" },
  { id: "st-prep", icon: "checklist", label: "準備" },
  { id: "st-steps", icon: "play_circle", label: "5 ステップ" },
  { id: "st-charts", icon: "insights", label: "グラフの見方" },
  { id: "st-tuning", icon: "tune", label: "設定調整" },
  { id: "st-faq", icon: "help_outline", label: "Q&A" },
] as const;

const guideSteps = [
  {
    title: "「設定 → 話者学習（音声から話者を作る）」を開く",
    body: "下の「話者学習の画面を開く」ボタンから直接開くこともできます。",
  },
  {
    title: "左側の「データ」欄で 3 つだけ入力する",
    body: "「話者の名前」（1〜32 文字）、「音声のフォルダ」（「選ぶ」ボタン）、「ベースモデル」（最初は v5 Small）を指定します。",
  },
  {
    title: "「学習の設定」は最初は触らず既定のままで OK",
    body: "トークン数 64 / K-Means・ノルム復元 / 80 ステップ / 学習率 0.001（cosine）/ 「話速も学習する」オン / 「検証 loss が一番低いとき」保存のままがおすすめです。装置は NVIDIA GPU があれば GPU（CUDA・VRAM 約 2 GB・学習本体は約 1〜2 分＋書き起こしと符号化に数分）、無ければ CPU（数分〜10 分ほど）を選びます。",
  },
  {
    title: "「学習を始める」を押して待つ",
    body: "右上で「音声を集める → 書き起こし → 符号化 → 読み込み → 学習 → 保存」の 6 段階が自動で進みます。途中で十分と感じたら「ここで終えて保存」でその時点の話者を残して終了できます（「中止」は保存しません）。",
  },
  {
    title: "保存された話者をエディタで試す",
    body: "完了すると speakers/学習した話者/<名前>/ に保存され、話者一覧へ自動で追加されます。画面を閉じて話者を選び、セリフを再生して確かめてみましょう。",
  },
] as const;

const faqs = [
  {
    q: "ベースモデルに使いたいモデルが出ません",
    a: "量子化版（INT4 / W8A8）や MeanFlow は学習のベースに使えません。v5 Small は手元に無くても選べます。v4.1 Small などは、先に「3. モデル選択」で bf16 / fp32 版をダウンロードしてから、ベースモデル横の更新ボタンを押してください。",
  },
  {
    q: "メニューが「話者学習（Python 版のみ）」になって開けません",
    a: "Rust 版エンジンでは話者学習が動きません。「設定 → オプション → 使用エンジン」で Python 版に切り替えると使えるようになります。",
  },
  {
    q: "作った声が似ていない・安定しません",
    a: "BGM や反響、別の人の声が多く混ざっていないか確認してください。合計時間が短い場合は音声を増やすか（目安 10 分以上）、オレンジの線（検証 loss）がまだ下がっているならステップ数を少し増やして試してみてください。",
  },
  {
    q: "話す速さが極端に速い／遅いと感じます",
    a: "「話速も学習する」をオフにして声色だけ学習するか、セリフ側の話速スライダーで調整すると落ち着きやすくなります。",
  },
  {
    q: "作った話者が見つからない／別のモデルで使えません",
    a: "v5 モデルで作った話者は v5 系、v4 モデルで作った話者は v4 系でのみ使えます。今エディタで選んでいるモデルと学習時のベースモデルの世代（v5 / v4）が合っているか確認してください。",
  },
  {
    q: "やり直したい・前回の学習と比べたいです",
    a: "同じ名前で上書きする場合は「上書きする」をオンにします。前回を残して比較したい場合は別の名前を付けて学習し、右側の「比べる学習」で前回を選ぶとグラフを重ねて確認できます。",
  },
] as const;

function scrollToSection(id: string) {
  const el = document.getElementById(id);
  el?.scrollIntoView({ behavior: "smooth", block: "start" });
}
</script>

<style scoped lang="scss">
@use "@/styles/colors" as colors;

.speaker-train-tutorial {
  min-width: 0;
}

.toc-chip {
  font-size: 12px;
}

.section-block {
  scroll-margin-top: 8px;
}

.section-title {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 16px;
  font-weight: 700;
  margin: 0 0 8px;
  line-height: 1.4;
}

.warning-callout {
  background-color: rgba(242, 192, 55, 0.14);
  border: 1px solid rgba(242, 192, 55, 0.45);
  border-radius: 6px;
}

.tutorial-callout {
  background-color: rgba(colors.$primary-rgb, 0.08);
  border-radius: 6px;
}

.info-card {
  background-color: colors.$surface;
}

.highlight-card {
  border-color: colors.$primary;
}

.compare-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 10px;
}

.glossary-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px;
}

.bullet-list {
  padding-left: 1.25em;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.step-row {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 10px 12px;
  border-radius: 6px;
  background-color: colors.$surface;
  border: 1px solid rgba(colors.$display-rgb, 0.12);
}

.step-number {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  background-color: colors.$primary;
  color: colors.$display-on-primary;
  font-size: 13px;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  margin-top: 1px;
}

.dot-legend {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  margin-right: 6px;
  vertical-align: middle;
}

.dot-blue {
  background-color: #3b82f6;
}

.dot-orange {
  background-color: #f97316;
}

.expansion-box {
  background-color: colors.$surface;
  border: 1px solid rgba(colors.$display-rgb, 0.12);
  border-radius: 6px;
  overflow: hidden;
}

.term-list {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: 6px 12px;

  dt {
    font-weight: 700;
    white-space: nowrap;
  }

  dd {
    margin: 0;
    opacity: 0.85;
  }
}

@media (max-width: 600px) {
  .term-list {
    grid-template-columns: 1fr;
    gap: 2px;

    dt {
      white-space: normal;
      margin-top: 6px;
    }
  }
}

.tutorial-muted {
  opacity: 0.82;
}

.min-width-0 {
  min-width: 0;
}

code {
  padding: 1px 4px;
  border-radius: 4px;
  background-color: rgba(colors.$display-rgb, 0.08);
  font-size: 0.92em;
}
</style>
