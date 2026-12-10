import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { fmt, href, LOCALES } from "./locales";
import { missing, parseTable } from "./table";

describe("table parser", () => {
  it("accepts strings and lists, rejects bad entries", () => {
    const t = parseTable("a: {en: A, ru: А}\nb: {en: [x, y], ru: [х, у]}\nc: {en: only}", "t");
    expect(t.a.ru).toBe("А");
    expect(missing(t, "ru")).toEqual(["c"]);
    expect(() => parseTable("a: {ru: А}", "t")).toThrow(/missing en/);
    expect(() => parseTable("a: {en: A, de: B}", "t")).toThrow(/unknown locale/);
    expect(() => parseTable("a: {en: A, ru: [А]}", "t")).toThrow(/shape differs/);
  });
  it("formats placeholders and locale paths", () => {
    expect(fmt("{n} of {m} {x}", { n: 1, m: 2 })).toBe("1 of 2 {x}");
    expect(href("ru", "/c/llm/x/")).toBe("/ru/c/llm/x/");
  });
});

describe("site tables", () => {
  const dir = path.resolve(import.meta.dirname);
  const files = (d: string): string[] => fs.readdirSync(d, { withFileTypes: true }).flatMap((e) =>
    e.isDirectory() ? files(path.join(d, e.name)) : e.name.endsWith(".yaml") ? [path.join(d, e.name)] : []);
  for (const f of files(dir)) {
    const ns = path.relative(dir, f);
    it(`${ns} parses and is translated into every locale`, () => {
      const table = parseTable(fs.readFileSync(f, "utf8"), ns);
      for (const l of LOCALES) expect(missing(table, l), `${ns} missing ${l}`).toEqual([]);
    });
  }
});
