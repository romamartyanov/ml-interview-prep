// Build-time: localized level / track / question-type names for React islands.
import { t } from "../i18n";
import type { Locale } from "../i18n/locales";
import { LEVELS, QUESTION_TYPES, TRACKS } from "./levels";
import type { Labels } from "../components/Review";

export function islandLabels(lang: Locale): Labels {
  const m = <K extends string>(keys: readonly K[], prefix: string) =>
    Object.fromEntries(keys.map((k) => [k, t(lang, "ui", `${prefix}.${k}`)])) as Record<K, string>;
  return { level: m(LEVELS, "level"), track: m(TRACKS, "track"), qtype: m(QUESTION_TYPES, "qtype") };
}
