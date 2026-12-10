import { describe, expect, it } from "vitest";
import { Rating } from "ts-fsrs";
import { humanize, isDue, isKnown, review } from "./srs";

describe("srs wrapper", () => {
  const t0 = new Date("2026-12-10T10:00:00Z");
  it("schedules Easy further out than Again and round-trips through JSON", () => {
    const again = review(undefined, "q", Rating.Again, t0);
    const easy = review(undefined, "q", Rating.Easy, t0);
    expect(new Date(easy.card.due) > new Date(again.card.due)).toBe(true);
    const back = JSON.parse(JSON.stringify(easy));
    const next = review(back, "q", Rating.Good, new Date(easy.card.due));
    expect(next.history).toHaveLength(2);
    expect(new Date(next.card.due) > new Date(easy.card.due)).toBe(true);
  });
  it("new cards are due; an Easy card is known and not due tomorrow", () => {
    expect(isDue(undefined, t0)).toBe(true);
    const easy = review(undefined, "q", Rating.Easy, t0);
    expect(isKnown(easy)).toBe(true);
    expect(isDue(easy, new Date("2026-12-11T10:00:00Z"))).toBe(false);
  });
  it("humanizes intervals", () => {
    expect(humanize(60_000)).toBe("1m");
    expect(humanize(3 * 3600_000)).toBe("3h");
    expect(humanize(8 * 86400_000)).toBe("8d");
  });
});
