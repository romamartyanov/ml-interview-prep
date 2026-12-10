import { describe, expect, it } from "vitest";
import {
  backward, buildGraph, deepMlp, forward, gradientProfile, numericGrad, sgdStep, verdict, type Inputs,
} from "./logic";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);
const base: Inputs = { x: 1, w: 0.5, b: 0.2, y: 2, act: "tanh" };

describe("scalar graph: forward", () => {
  it("computes L = (tanh(w·x + b) + x − y)² node by node", () => {
    const v = forward(buildGraph("tanh"), base);
    close(v.p, 0.5);
    close(v.z, 0.7);
    close(v.h, Math.tanh(0.7));
    close(v.o, Math.tanh(0.7) + 1);
    close(v.L, (Math.tanh(0.7) + 1 - 2) ** 2);
  });
  it("relu passes positive inputs and zeroes negative ones", () => {
    close(forward(buildGraph("relu"), { ...base, act: "relu" }).h, 0.7);
    close(forward(buildGraph("relu"), { ...base, b: -2, act: "relu" }).h, 0);
  });
});

describe("scalar graph: backward", () => {
  it("matches hand-computed gradients", () => {
    const g = buildGraph("tanh");
    const v = forward(g, base);
    const { grad } = backward(g, v, base.y);
    const dO = 2 * (v.o - 2);
    const dZ = dO * (1 - v.h ** 2);
    close(grad.L, 1);
    close(grad.o, dO);
    close(grad.h, dO);
    close(grad.b, dZ);
    close(grad.w, dZ * base.x);
    close(grad.x, dO + dZ * base.w); // fan-out: path through o plus path through p
  });

  it("x collects two contributions that add up (fan-out)", () => {
    const g = buildGraph("tanh");
    const { steps } = backward(g, forward(g, base), base.y);
    const toX = steps.flatMap((s) => s.edges.filter((e) => e.to === "x").map((e) => ({ node: s.node, ...e })));
    expect(toX.map((e) => e.node)).toEqual(["o", "p"]);
    close(toX[0].before, 0);
    close(toX[1].before, toX[0].after);
    close(toX[1].after, toX[0].add + toX[1].add);
  });

  it("visits nodes in reverse topological order", () => {
    const g = buildGraph("relu");
    expect(backward(g, forward(g, { ...base, act: "relu" }), 2).steps.map((s) => s.node)).toEqual(["L", "o", "h", "z", "p"]);
  });

  for (const act of ["tanh", "relu"] as const) {
    it(`agrees with finite differences (${act}) on random inputs`, () => {
      let seed = 3;
      const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 4 - 2;
      for (let trial = 0; trial < 20; trial++) {
        const inp: Inputs = { x: rand(), w: rand(), b: rand(), y: rand(), act };
        const g = buildGraph(act);
        const v = forward(g, inp);
        if (act === "relu" && Math.abs(v.z) < 1e-3) continue; // kink: no derivative at 0
        const { grad } = backward(g, v, inp.y);
        for (const leaf of ["x", "w", "b"] as const) {
          const num = numericGrad(inp, leaf);
          expect(Math.abs(grad[leaf] - num)).toBeLessThan(1e-6 * Math.max(1, Math.abs(num)));
        }
      }
    });
  }

  it("dead ReLU: negative z gives zero gradient to w and b", () => {
    const inp: Inputs = { ...base, b: -3, act: "relu" };
    const g = buildGraph("relu");
    const { grad } = backward(g, forward(g, inp), inp.y);
    expect(grad.w).toBe(0);
    expect(grad.b).toBe(0);
    expect(grad.x).not.toBe(0); // the skip path still carries gradient to x
  });

  it("one small SGD step lowers the loss", () => {
    const g = buildGraph("tanh");
    const { grad } = backward(g, forward(g, base), base.y);
    const s = sgdStep(base, grad, 0.1);
    close(s.next.w, base.w - 0.1 * grad.w);
    expect(s.lossAfter).toBeLessThan(s.lossBefore);
  });
});

describe("deep MLP gradient flow", () => {
  it("backward agrees with finite differences on the input", () => {
    for (const cfg of [
      { act: "tanh", init: "standard", residual: false },
      { act: "sigmoid", init: "large", residual: true },
    ] as const) {
      const small = { ...cfg, depth: 4, width: 6, batch: 2, seed: 5 };
      const { gradInput, x0 } = deepMlp(small);
      const eps = 1e-6;
      for (const [bi, j] of [[0, 0], [1, 3], [0, 5]]) {
        const up = x0.map((r) => r.slice()), dn = x0.map((r) => r.slice());
        up[bi][j] += eps; dn[bi][j] -= eps;
        const num = (deepMlp(small, up).loss - deepMlp(small, dn).loss) / (2 * eps);
        expect(Math.abs(gradInput[bi][j] - num)).toBeLessThan(1e-6);
      }
    }
  });

  it("top layer gets a gradient of norm 1", () => {
    const n = gradientProfile({ act: "relu", init: "standard", residual: false });
    close(n[n.length - 1], 1, 1e-9);
  });

  it("ReLU + He init keeps the gradient roughly stable", () => {
    expect(verdict(gradientProfile({ act: "relu", init: "standard", residual: false })).kind).toBe("ok");
  });
  it("too small init vanishes, too large explodes (ReLU)", () => {
    expect(verdict(gradientProfile({ act: "relu", init: "small", residual: false })).ratio).toBeLessThan(1e-6);
    expect(verdict(gradientProfile({ act: "relu", init: "large", residual: false })).ratio).toBeGreaterThan(1e6);
  });
  it("sigmoid vanishes; a residual path stops it vanishing", () => {
    expect(verdict(gradientProfile({ act: "sigmoid", init: "standard", residual: false })).kind).toBe("vanish");
    expect(verdict(gradientProfile({ act: "sigmoid", init: "standard", residual: true })).kind).not.toBe("vanish");
  });
});
