import { describe, expect, it } from "vitest";
import { applyMerge, bestPair, bpeSteps, countPairs, DEFAULT_CORPUS, encode, EOW, initialWords, splitWord } from "./logic";

// Corpus {low:5, lower:2, newest:6, widest:3}, words split into characters + "</w>".
// Hand count of the first pairs:
//   l o 7 (low 5 + lower 2), o w 7, w </w> 5, w e 8 (lower 2 + newest 6), e r 2, r </w> 2,
//   n e 6, e w 6, e s 9 (newest 6 + widest 3), s t 9, t </w> 9, w i 3, i d 3, d e 3.
const counts = (c = DEFAULT_CORPUS) =>
  Object.fromEntries(countPairs(initialWords(c)).map((p) => [p.pair.join(" "), p.count]));

describe("pair counting", () => {
  it("splits words with an end-of-word marker", () => {
    expect(splitWord("low")).toEqual(["l", "o", "w", EOW]);
  });
  it("matches the hand count on the toy corpus", () => {
    expect(counts()).toEqual({
      "l o": 7, "o w": 7, "w </w>": 5, "w e": 8, "e r": 2, "r </w>": 2,
      "n e": 6, "e w": 6, "e s": 9, "s t": 9, "t </w>": 9, "w i": 3, "i d": 3, "d e": 3,
    });
  });
  it("breaks the 3-way tie at 9 lexicographically: e s < s t < t </w>", () => {
    const best = bestPair(countPairs(initialWords(DEFAULT_CORPUS)));
    expect(best).toEqual({ pair: ["e", "s"], count: 9 });
  });
  it("returns null when no pairs are left", () => {
    expect(bestPair([])).toBeNull();
  });
});

describe("applyMerge", () => {
  it("joins every non-overlapping occurrence left to right", () => {
    expect(applyMerge(["a", "a", "a"], ["a", "a"])).toEqual(["aa", "a"]);
    expect(applyMerge(["n", "e", "w", "e", "s", "t"], ["e", "s"])).toEqual(["n", "e", "w", "es", "t"]);
  });
});

describe("bpeSteps on the toy corpus", () => {
  const steps = bpeSteps(DEFAULT_CORPUS, 10);
  it("learns the hand-computed merges in order", () => {
    // 1: e s (9)  2: es t (9, "es" < "t")  3: est </w> (9)  4: l o (7, "l" < "o")  5: lo w (7)
    // 6: e w (6; ties n e, w est</w>)  7: ew est</w> (6, "ew" < "n")  8: n ewest</w> (6)
    // 9: low </w> (5)  10: d est</w> (3; ties i d, w i)
    expect(steps.at(-1)!.merges.map((p) => p.join(" "))).toEqual([
      "e s", "es t", "est </w>", "l o", "lo w", "e w", "ew est</w>", "n ewest</w>", "low </w>", "d est</w>",
    ]);
    expect(steps.map((s) => s.next?.count ?? null)).toEqual([9, 9, 9, 7, 7, 6, 6, 6, 5, 3, 3]);
  });
  it("has numMerges + 1 states, step 0 has no merge", () => {
    expect(steps).toHaveLength(11);
    expect(steps[0].merged).toBeNull();
    expect(steps[3].merged).toEqual(["est", EOW]);
  });
  it("vocab = 11 base symbols + one token per merge", () => {
    expect(steps[0].vocab).toEqual(["l", "o", "w", EOW, "e", "r", "n", "s", "t", "i", "d"]);
    expect(steps[5].vocab).toHaveLength(16);
    expect(steps[10].vocab.at(-1)).toBe("dest</w>");
  });
  it("after 3 merges newest and widest share est</w>", () => {
    const w = Object.fromEntries(steps[3].words.map((x) => [x.word, x.symbols]));
    expect(w.newest).toEqual(["n", "e", "w", "est</w>"]);
    expect(w.widest).toEqual(["w", "i", "d", "est</w>"]);
    expect(w.low).toEqual(["l", "o", "w", EOW]);
  });
  it("stops early when every word is one token", () => {
    const s = bpeSteps({ ab: 1 }, 10);
    expect(s).toHaveLength(3); // a b </w> → ab </w> → ab</w>
    expect(s.at(-1)!.next).toBeNull();
  });
});

describe("encode with learned merges", () => {
  const merges = bpeSteps(DEFAULT_CORPUS, 10).at(-1)!.merges;
  it("reuses subwords for unseen words", () => {
    expect(encode("lowest", merges)).toEqual(["low", "est</w>"]);
    expect(encode("newer", merges)).toEqual(["n", "ew", "e", "r", EOW]);
  });
  it("falls back to characters for unknown letters", () => {
    expect(encode("zip", merges)).toEqual(["z", "i", "p", EOW]);
  });
  it("with no merges, gives characters", () => {
    expect(encode("low", [])).toEqual(["l", "o", "w", EOW]);
  });
});
