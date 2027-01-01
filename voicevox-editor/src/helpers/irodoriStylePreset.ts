/** セリフごとに変わるものと音声そのもの。エンジンの presets.LINE_ONLY_FIELDS と同じ。 */
const lineOnlyFields = new Set([
  "irodori_text",
  "irodori_context_audio",
  "irodori_next_text",
  "irodori_prev_text",
  "irodori_reference_audio",
  "irodori_reference_strength",
  "irodori_seconds",
]);

const presetFields = [
  "speedScale",
  "pitchScale",
  "intonationScale",
  "volumeScale",
  "prePhonemeLength",
  "postPhonemeLength",
] as const;

/** 合成に送る query から、話者のスタイルとして並べるプリセット（POST /add_preset）を作る。 */
export function stylePresetFromLine(
  name: string,
  speakerUuid: string,
  line: { speaker: number; query: unknown },
): Record<string, unknown> {
  const query = line.query as Record<string, unknown>;
  const irodori = Object.fromEntries(
    Object.entries(query).filter(
      ([key]) => key.startsWith("irodori_") && !lineOnlyFields.has(key),
    ),
  );
  return {
    ...Object.fromEntries(presetFields.map((key) => [key, query[key]])),
    ...irodori,
    id: -1,
    name,
    speaker_uuid: speakerUuid,
    style_id: line.speaker,
    irodori_as_style: true,
  };
}
