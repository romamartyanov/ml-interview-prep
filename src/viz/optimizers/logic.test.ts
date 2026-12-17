import { describe, expect, it } from "vitest";
import {
  HP, OPTS, SURFACE, SURFACES, TOY, contour, initState, lrAt, run, schedule, step, toyGrad, toyLoss, toyLrMax, toyRun,
  type Sched,
} from "./logic";

const close = (a: number, b: number, eps = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(eps);

describe("optimizer steps (PyTorch conventions)", () => {
  it("SGD: w − lr·g", () => {
    const s = step("sgd", initState([1, -2]), [0.5, -1], 0.1);
    close(s.w[0], 0.95); close(s.w[1], -1.9);
  });
  it("momentum: buf = 0.9·buf + g, w −= lr·buf (two steps by hand)", () => {
    let s = step("momentum", initState([0, 0]), [1, 2], 0.1);
    close(s.m[0], 1); close(s.w[0], -0.1);
    s = step("momentum", s, [1, 2], 0.1);
    close(s.m[0], 1.9); close(s.w[0], -0.29); // −0.1 − 0.1·1.9
    close(s.m[1], 3.8); close(s.w[1], -0.58);
  });
  it("RMSProp: first step divides by √(0.01·g²) = 0.1·|g|, so it moves 10·lr", () => {
    const s = step("rmsprop", initState([0, 0]), [3, -0.002], 0.01);
    close(s.w[0], -0.1, 1e-6); close(s.w[1], 0.1, 1e-4); // size of the gradient does not matter
  });
  it("Adam step 1: bias correction makes the step ≈ lr·sign(g)", () => {
    const s = step("adam", initState([1, 1]), [0.5, -2], 0.1);
    close(s.m[0], 0.05); close(s.v[1], 0.004);
    close(s.w[0], 0.9, 1e-7); close(s.w[1], 1.1, 1e-7);
  });
  it("Adam step 2 matches a hand computation", () => {
    let s = step("adam", initState([0, 0]), [1, 1], 0.1);
    s = step("adam", s, [3, 3], 0.1);
    const m = 0.9 * 0.1 + 0.1 * 3, v = 0.999 * 0.001 + 0.001 * 9;
    const mh = m / (1 - 0.81), vh = v / (1 - 0.999 ** 2);
    close(s.w[0], -0.1 / (1 + 1e-8) - 0.1 * mh / (Math.sqrt(vh) + 1e-8), 1e-12); // step 1 moved 0.1 / (1 + ε)
  });
  it("AdamW = Adam step on a shrunk weight; differs from Adam", () => {
    const a = step("adam", initState([2, -1]), [0.3, 0.3], 0.1);
    const b = step("adamw", initState([2, -1]), [0.3, 0.3], 0.1);
    close(b.w[0], a.w[0] - 0.1 * HP.wd * 2, 1e-9);
    close(b.w[1], a.w[1] + 0.1 * HP.wd * 1, 1e-9);
  });
  it("does not change the input state", () => {
    const s0 = initState([1, 1]);
    for (const o of OPTS) step(o, s0, [1, 1], 0.1);
    expect(s0).toEqual({ w: [1, 1], m: [0, 0], v: [0, 0], t: 0 });
  });
});

describe("surfaces and runs", () => {
  it("gradients match finite differences; minima have f = fmin and zero gradient", () => {
    for (const id of SURFACES) {
      const sf = SURFACE[id];
      for (const [x, y] of [[0.3, -0.7], [-1.2, 1.5], sf.start]) {
        const h = 1e-6, [gx, gy] = sf.grad(x, y);
        close(gx, (sf.f(x + h, y) - sf.f(x - h, y)) / (2 * h), 1e-4);
        close(gy, (sf.f(x, y + h) - sf.f(x, y - h)) / (2 * h), 1e-4);
      }
      for (const [x, y] of sf.minima) {
        close(sf.f(x, y), sf.fmin, 1e-12);
        const [gx, gy] = sf.grad(x, y);
        close(gx, 0, 1e-12); close(gy, 0, 1e-12);
      }
    }
  });
  it("ravine: SGD above lr = 2/curvature (2/4 = 0.5) diverges; below it converges", () => {
    const sf = SURFACE.ravine;
    expect(run(sf, "sgd", 0.55, 100).divergedAt).not.toBeNull();
    const ok = run(sf, "sgd", 0.45, 2000);
    expect(ok.divergedAt).toBeNull();
    expect(ok.reachedAt).not.toBeNull();
  });
  it("ravine at ×1: momentum and Adam reach the minimum, plain SGD does not within 400 steps", () => {
    const sf = SURFACE.ravine;
    expect(run(sf, "sgd", sf.base.sgd, 400).reachedAt).toBeNull();
    expect(run(sf, "momentum", sf.base.momentum, 400).reachedAt).not.toBeNull();
    expect(run(sf, "adam", sf.base.adam, 400).reachedAt).not.toBeNull();
  });
  it("saddle: Adam escapes the flat ridge faster than SGD", () => {
    const sf = SURFACE.saddle;
    const a = run(sf, "adam", sf.base.adam, 400).reachedAt!, s = run(sf, "sgd", sf.base.sgd, 400).reachedAt!;
    expect(a).toBeLessThan(s);
  });
  it("Rosenbrock: AdamW's weight decay keeps it short of the minimum (1, 1), toward 0", () => {
    const sf = SURFACE.rosenbrock;
    const r = run(sf, "adamw", sf.base.adamw, 600);
    const [x, y] = r.path[r.path.length - 1];
    expect(x).toBeLessThan(0.95); expect(y).toBeLessThan(0.95);
    const a = run(sf, "adam", sf.base.adam, 600);
    expect(a.gap[a.gap.length - 1]).toBeLessThan(r.gap[r.gap.length - 1]);
  });
  it("path and gap lengths agree; path[0] is the start", () => {
    const r = run(SURFACE.saddle, "momentum", 0.02, 50);
    expect(r.path).toHaveLength(51); expect(r.gap).toHaveLength(51);
    expect(r.path[0]).toEqual(SURFACE.saddle.start);
  });
});

describe("contour (marching squares)", () => {
  it("level set of x² + y² = 1 lies on the unit circle", () => {
    const segs = contour((x, y) => x * x + y * y, [-2, 2], [-2, 2], 40, 40, 1);
    expect(segs.length).toBeGreaterThan(40);
    for (const [x1, y1, x2, y2] of segs) {
      close(Math.hypot(x1, y1), 1, 0.02); close(Math.hypot(x2, y2), 1, 0.02);
    }
  });
  it("no segments when the level is outside the range", () => {
    expect(contour((x, y) => x * x + y * y, [-1, 1], [-1, 1], 10, 10, 50)).toHaveLength(0);
  });
});

describe("learning-rate schedules", () => {
  const base: Sched = { peak: 1e-3, warmup: 100, total: 1000, decay: "cosine", minRatio: 0.1 };
  it("warmup: linear from 0 to peak", () => {
    close(lrAt(0, base), 0); close(lrAt(50, base), 5e-4); close(lrAt(100, base), 1e-3);
  });
  it("every decay ends at peak · minRatio and never rises after warmup", () => {
    for (const decay of ["cosine", "linear", "step", "wsd"] as const) {
      const s = { ...base, decay };
      const lr = schedule(s);
      expect(lr).toHaveLength(1001);
      close(lr[1000], decay === "step" ? 1e-5 * 10 : 1e-4, 1e-12); // step: 1e-3 · 0.01 = 1e-5 < min, so clamped to min 1e-4
      for (let k = 101; k <= 1000; k++) expect(lr[k]).toBeLessThanOrEqual(lr[k - 1] + 1e-15);
    }
  });
  it("cosine: halfway through the decay the LR is the midpoint of peak and min", () => {
    close(lrAt(550, base), (1e-3 + 1e-4) / 2, 1e-12);
  });
  it("step: × 0.1 after 1/3 and 2/3 of the decay steps", () => {
    const s = { ...base, decay: "step" as const, minRatio: 0 };
    close(lrAt(399, s), 1e-3); close(lrAt(401, s), 1e-4, 1e-12); close(lrAt(701, s), 1e-5, 1e-12);
  });
  it("WSD: flat at peak for the first 80% of the decay steps, then linear down", () => {
    const s = { ...base, decay: "wsd" as const };
    close(lrAt(820, s), 1e-3); close(lrAt(910, s), 1e-3 - 0.9e-3 * 0.5, 1e-12);
  });
  it("no warmup: starts at peak", () => {
    close(lrAt(0, { ...base, warmup: 0 }), 1e-3);
  });
});

describe("toy warmup demo", () => {
  it("gradient matches the loss; curvature is larger at the start than at the minimum", () => {
    const h = 1e-6;
    close(toyGrad(0.4), (toyLoss(0.4 + h, 0.3) - toyLoss(0.4 - h, 0.3)) / (2 * h), 1e-3);
    close(toyLrMax, 2 / 333, 1e-12);
    const curv = (x: number) => TOY.c + TOY.A * Math.cosh(TOY.k * x);
    expect(curv(TOY.x0)).toBeGreaterThan(5 * curv(0));
  });
  it("peak 3e-3: no warmup diverges, 1% warmup converges", () => {
    const s: Sched = { peak: 3e-3, warmup: 0, total: 1000, decay: "cosine", minRatio: 0.1 };
    expect(toyRun(schedule(s)).divergedAt).not.toBeNull();
    const w = toyRun(schedule({ ...s, warmup: 10 }));
    expect(w.divergedAt).toBeNull();
    // the sharp x part is gone after a few steps; the flat y part keeps falling: y_end = Π(1 − lr·c2)
    const yEnd = schedule({ ...s, warmup: 10 }).slice(0, -1).reduce((y, lr) => y * (1 - lr * TOY.c2), 1);
    close(w.loss[w.loss.length - 1], (TOY.c2 / 2) * yEnd * yEnd, 1e-9);
    expect(w.loss[w.loss.length - 1]).toBeLessThan(0.01);
  });
  it("small peak (3e-4): both converge; above 2 / curvature at the minimum, warmup does not save it", () => {
    const s: Sched = { peak: 3e-4, warmup: 0, total: 1000, decay: "cosine", minRatio: 0.1 };
    expect(toyRun(schedule(s)).divergedAt).toBeNull();
    expect(toyRun(schedule({ ...s, peak: 8e-3, warmup: 100 })).divergedAt).not.toBeNull();
  });
});
