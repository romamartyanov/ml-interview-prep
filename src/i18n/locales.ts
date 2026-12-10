// Client-safe locale constants and helpers.
export const LOCALES = ["en", "ru"] as const;
export type Locale = (typeof LOCALES)[number];
export const DEFAULT_LOCALE: Locale = "en";
/** Shown on the switch; language self-names are not translated. */
export const LOCALE_LABEL: Record<Locale, string> = { en: "EN", ru: "RU" };
export const isLocale = (x: unknown): x is Locale => LOCALES.includes(x as Locale);
/** "/c/llm/x/" + "ru" → "/ru/c/llm/x/" */
export const href = (lang: Locale, path: string) => `/${lang}${path.startsWith("/") ? path : `/${path}`}`;

/** Replace {name} placeholders. Unknown names are left as is so they show up in review. */
export function fmt(s: string, vars?: Record<string, string | number>): string {
  if (!vars) return s;
  return s.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m));
}
