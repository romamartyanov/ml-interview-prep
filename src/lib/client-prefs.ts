// Browser-side preferences: depth dial and theme. Storage access is guarded (private mode etc.).
import type { Level } from "./levels";

export const set = (k: string, v: string | null) => {
  try { v === null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch {}
};

export function currentDepth(): Level {
  return (document.documentElement.dataset.depth as Level) ?? "senior";
}

export function setDepth(l: Level) {
  document.documentElement.dataset.depth = l;
  set("depth", l);
  document.querySelectorAll<HTMLButtonElement>(".dial button").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.level === l)),
  );
  window.dispatchEvent(new CustomEvent("depthchange", { detail: l }));
}

export function initDepth() {
  setDepth(currentDepth());
  document.querySelectorAll<HTMLButtonElement>(".dial button").forEach((b) =>
    b.addEventListener("click", () => setDepth(b.dataset.level as Level)),
  );
  // Teasers on hidden level blocks raise the depth to that level.
  document.querySelectorAll<HTMLButtonElement>(".lvl-teaser").forEach((b) =>
    b.addEventListener("click", () => setDepth(b.dataset.level as Level)),
  );
}

export function initTheme() {
  const btn = document.getElementById("theme-btn");
  const order = [null, "light", "dark"] as const;
  const show = () => {
    const t = document.documentElement.dataset.theme;
    if (btn) btn.textContent = t === "light" ? "☀" : t === "dark" ? "☾" : "◐";
  };
  show();
  btn?.addEventListener("click", () => {
    const cur = (document.documentElement.dataset.theme ?? null) as (typeof order)[number];
    const next = order[(order.indexOf(cur) + 1) % order.length];
    if (next) document.documentElement.dataset.theme = next;
    else delete document.documentElement.dataset.theme;
    set("theme", next);
    show();
  });
}

/** Language links keep the query string and anchor, and remember the choice for the root redirect. */
export function initLangSwitch() {
  document.querySelectorAll<HTMLAnchorElement>(".lang-switch a").forEach((a) =>
    a.addEventListener("click", (e) => {
      e.preventDefault();
      set("lang", a.dataset.lang ?? null);
      location.href = a.pathname + location.search + location.hash;
    }),
  );
}
