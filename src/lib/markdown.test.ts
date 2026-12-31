import { describe, expect, it } from "vitest";
import { displayMathOnOwnLine as f } from "./markdown";

describe("displayMathOnOwnLine", () => {
  it("fences a formula that is alone on its line", () => {
    expect(f("Text\n\n$$a = b$$\n\nMore")).toBe("Text\n\n$$\na = b\n$$\n\nMore");
  });
  it("keeps the indentation inside list items", () => {
    expect(f("- item\n\n  $$x^2$$\n")).toBe("- item\n\n  $$\n  x^2\n  $$\n");
  });
  it("leaves inline $$ inside a sentence and already fenced blocks alone", () => {
    const s = "so $$x$$ is small\n\n$$\ny = 1\n$$";
    expect(f(s)).toBe(s);
  });
  it("does not merge two formulas on one line", () => {
    const s = "$$a$$ and $$b$$";
    expect(f(s)).toBe(s);
  });
  it("leaves single-dollar inline math alone", () => {
    expect(f("$a + b$")).toBe("$a + b$");
  });
});
