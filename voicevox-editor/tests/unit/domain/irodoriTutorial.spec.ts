import { describe, expect, it } from "vitest";
import {
  IRODORI_SPOTLIGHT_STEPS,
  IRODORI_TUTORIAL_RECOMMENDED_MODELS,
  IRODORI_TUTORIAL_STEPS,
  IRODORI_TUTORIAL_VERSION,
  irodoriSpotlightStepIndex,
  irodoriTutorialStartStep,
  isIrodoriSpotlightActive,
  setIrodoriTutorialStartStep,
  startIrodoriSpotlightTour,
  stopIrodoriSpotlightTour,
} from "@/domain/irodoriTutorial";

describe("irodoriTutorial", () => {
  it("defines non-empty version and ordered unique steps", () => {
    expect(IRODORI_TUTORIAL_VERSION.length).toBeGreaterThan(0);
    expect(IRODORI_TUTORIAL_STEPS.length).toBe(7);

    const ids = IRODORI_TUTORIAL_STEPS.map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids[0]).toBe("welcome");
    expect(ids).toContain("backend");
    expect(ids).toContain("model");
    expect(ids).toContain("vocoder_steps");
    expect(ids).toContain("speaker_training");
  });

  it("updates start step via helper", () => {
    setIrodoriTutorialStartStep("model");
    expect(irodoriTutorialStartStep.value).toBe("model");

    setIrodoriTutorialStartStep("reading_tips");
    expect(irodoriTutorialStartStep.value).toBe("reading_tips");

    setIrodoriTutorialStartStep("speaker_training");
    expect(irodoriTutorialStartStep.value).toBe("speaker_training");

    setIrodoriTutorialStartStep("welcome");
    expect(irodoriTutorialStartStep.value).toBe("welcome");
  });

  it("lists unique recommended model values with badges", () => {
    const values = IRODORI_TUTORIAL_RECOMMENDED_MODELS.map((m) => m.value);
    expect(new Set(values).size).toBe(values.length);
    expect(values).toContain("dena-ai/Irodori-TTS-v5-Small-PDD-2step");
    expect(values).toContain("Aratako/Irodori-TTS-v5-Small");
    for (const model of IRODORI_TUTORIAL_RECOMMENDED_MODELS) {
      expect(model.badges.length).toBeGreaterThan(0);
      expect(model.approxSize.length).toBeGreaterThan(0);
    }
  });

  it("defines unique ordered spotlight steps and toggles active state", () => {
    expect(IRODORI_SPOTLIGHT_STEPS.length).toBe(4);
    const ids = IRODORI_SPOTLIGHT_STEPS.map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids).toEqual([
      "input_text",
      "select_speaker",
      "play_line",
      "export_wav",
    ]);

    stopIrodoriSpotlightTour();
    expect(isIrodoriSpotlightActive.value).toBe(false);

    irodoriSpotlightStepIndex.value = 2;
    startIrodoriSpotlightTour();
    expect(isIrodoriSpotlightActive.value).toBe(true);
    expect(irodoriSpotlightStepIndex.value).toBe(0);

    stopIrodoriSpotlightTour();
    expect(isIrodoriSpotlightActive.value).toBe(false);
  });
});
