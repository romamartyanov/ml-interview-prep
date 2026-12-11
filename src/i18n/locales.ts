// Client-safe locale constants and helpers.
export const LOCALES = ["en", "ru"] as const;
export type Locale = (typeof LOCALES)[number];
export const DEFAULT_LOCALE: Locale = "en";
/** Shown on the switch; language self-names are not translated. */
export const LOCALE_LABEL: Record<Locale, string> = { en: "EN", ru: "RU" };
export const isLocale = (x: unknown): x is Locale => LOCALES.includes(x as Locale);
/** Site base path without a trailing slash: "" locally, "/ml-interview-prep" on GitHub Pages (SITE_BASE). */
// import.meta.env is undefined outside Vite (e.g. scripts run with tsx), hence the ?.
export const BASE = (import.meta.env?.BASE_URL ?? "/").replace(/\/$/, "");
/** "/pagefind/x.js" → "/ml-interview-prep/pagefind/x.js" when the site has a base path. */
export const withBase = (path: string) => BASE + (path.startsWith("/") ? path : `/${path}`);
/** "/c/llm/x/" + "ru" → "/ru/c/llm/x/" (plus the base path, if any) */
export const href = (lang: Locale, path: string) => withBase(`/${lang}${path.startsWith("/") ? path : `/${path}`}`);

/** Replace {name} placeholders. Unknown names are left as is so they show up in review. */
export function fmt(s: string, vars?: Record<string, string | number>): string {
  if (!vars) return s;
  return s.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m));
}
