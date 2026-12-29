<template>
  <QPage class="q-pa-md">
    <div class="row items-center q-gutter-sm q-mb-md">
      <div class="col">
        <div class="text-h6 text-weight-bold">チュートリアルのおさらい</div>
        <div class="text-caption review-muted">
          確認したい項目を選ぶと、その章からチュートリアルを開きます。
        </div>
      </div>
      <QBtn
        outline
        noCaps
        color="primary"
        icon="touch_app"
        label="画面操作ガイドを体験"
        @click="startSpotlight"
      />
      <QBtn
        color="primary"
        unelevated
        noCaps
        icon="play_arrow"
        label="最初から全部おさらいする"
        @click="openAt('welcome')"
      />
    </div>

    <div class="review-grid">
      <QCard
        v-for="(step, idx) in IRODORI_TUTORIAL_STEPS"
        :key="step.id"
        flat
        bordered
        class="review-card q-pa-md column justify-between"
        @click="openAt(step.id)"
      >
        <div>
          <div class="row items-center q-gutter-x-sm q-mb-xs">
            <QIcon :name="step.icon" color="primary" size="sm" />
            <div class="text-subtitle2 text-weight-bold">
              {{ idx + 1 }}. {{ step.title }}
            </div>
          </div>
          <p class="text-body2 review-muted q-mb-sm">
            {{ step.summary }}
          </p>
        </div>
        <div class="row justify-end">
          <QBtn
            flat
            dense
            noCaps
            color="primary"
            iconRight="arrow_forward"
            label="この章から始める"
            @click.stop="openAt(step.id)"
          />
        </div>
      </QCard>
    </div>
  </QPage>
</template>

<script setup lang="ts">
import { useStore } from "@/store";
import {
  IRODORI_TUTORIAL_STEPS,
  setIrodoriTutorialStartStep,
  startIrodoriSpotlightTour,
  type IrodoriTutorialStepId,
} from "@/domain/irodoriTutorial";

const store = useStore();

function openAt(stepId: IrodoriTutorialStepId) {
  setIrodoriTutorialStartStep(stepId);
  void store.actions.SET_DIALOG_OPEN({
    isHelpDialogOpen: false,
    isIrodoriTutorialDialogOpen: true,
  });
}

function startSpotlight() {
  void store.actions.SET_DIALOG_OPEN({
    isHelpDialogOpen: false,
  });
  startIrodoriSpotlightTour();
}
</script>

<style scoped lang="scss">
@use "@/styles/colors" as colors;

.review-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 12px;
}

.review-card {
  cursor: pointer;
  background-color: colors.$surface;
  transition: border-color 0.15s ease;

  &:hover {
    border-color: colors.$primary;
  }
}

.review-muted {
  opacity: 0.78;
}
</style>
