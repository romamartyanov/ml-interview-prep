import "fake-indexeddb/auto";
import { describe, expect, it } from "vitest";
import { Rating } from "ts-fsrs";
import { exportJSON, importJSON, loadAll, persistent, save } from "./progress";
import { review } from "./srs";

describe("progress store (IndexedDB)", () => {
  it("saves, loads, exports and re-imports cards", async () => {
    const a = review(undefined, "sa-walkthrough", Rating.Good, new Date("2026-12-10T10:00:00Z"));
    const b = review(undefined, "sa-gqa", Rating.Again, new Date("2026-12-10T10:00:00Z"));
    await save([a, b]);
    const all = await loadAll();
    expect(persistent).toBe(true);
    expect(Object.keys(all).sort()).toEqual(["sa-gqa", "sa-walkthrough"]);
    expect(all["sa-walkthrough"].card.due).toBe(a.card.due);

    const dump = await exportJSON();
    const b2 = review(b, "sa-gqa", Rating.Easy, new Date("2026-12-10T10:05:00Z"));
    await save([b2]);
    expect((await loadAll())["sa-gqa"].history).toHaveLength(2);
    expect(await importJSON(dump)).toBe(2); // restoring the export overwrites the newer state
    expect((await loadAll())["sa-gqa"].history).toHaveLength(1);
    await expect(importJSON("{\"cards\": []}")).rejects.toThrow(/version 1/);
  });
});
