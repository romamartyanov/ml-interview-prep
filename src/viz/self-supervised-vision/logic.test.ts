import { describe, expect, it } from "vitest";
import {
  COL, COL_MODES, COL_SEEDS, DH, DH_SEEDS, DINO_DEFAULT, centre, collapseData, dinoVerdict, effectiveRank, entropy, headMeters, mat,
  meanStd, mulT, negCos, project2, runCollapse, runDino, singularValues, softmaxT, symEig, teacherProbs, updateCenter, varianceShares,
  vicreg,
} from "./logic";

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThanOrEqual(tol);

describe("linear algebra helpers", () => {
  it("symEig recovers a known 3×3 spectrum and orthonormal vectors", () => {
    // [[2,1,0],[1,2,0],[0,0,5]] has eigenvalues 5, 3, 1
    const { values, vectors } = symEig(mat(3, 3, [2, 1, 0, 1, 2, 0, 0, 0, 5]));
    values.forEach((v, i) => close(v, [5, 3, 1][i], 1e-10));
    for (let a = 0; a < 3; a++)
      for (let b = 0; b < 3; b++) {
        let dot = 0;
        for (let k = 0; k < 3; k++) dot += vectors.a[k * 3 + a] * vectors.a[k * 3 + b];
        close(dot, a === b ? 1 : 0, 1e-10);
      }
  });
  it("singular values of a diagonal matrix are its diagonal", () => {
    const s = singularValues(mat(4, 3, [3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0]));
    s.forEach((v, i) => close(v, [3, 2, 1][i], 1e-10));
  });
});

describe("meters", () => {
  it("effective rank: identity → d, rank-1 → ≈ 1, two equal directions → 2", () => {
    const I = mat(4, 4, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    close(effectiveRank(I), 4, 1e-8);
    const r1 = mat(5, 4);
    for (let i = 0; i < 5; i++) for (let j = 0; j < 4; j++) r1.a[i * 4 + j] = (i + 1) * (j - 1.5);
    close(effectiveRank(r1), 1, 1e-4);
    close(effectiveRank(mat(2, 4, [1, 0, 0, 0, 0, 1, 0, 0])), 2, 1e-8);
  });
  it("mean per-dimension std uses n − 1 and ignores the mean", () => {
    // column 0: 1, 3 → std √2; column 1: 10, 10 → 0
    close(meanStd(mat(2, 2, [1, 10, 3, 10])), Math.SQRT2 / 2, 1e-12);
  });
  it("variance shares sum to 1 and the 2-D projection keeps the top-2 variance", () => {
    const Z = runCollapse("vic", 1)[40].Z;
    const sh = varianceShares(Z);
    close(sh.reduce((a, b) => a + b, 0), 1, 1e-12);
    const p = project2(Z), Zc = centre(Z);
    let tot = 0, kept = 0;
    for (const v of Zc.a) tot += v * v;
    for (const [x, y] of p) kept += x * x + y * y;
    close(kept / tot, sh[0] + sh[1], 1e-8);
  });
});

describe("VICReg terms and gradients", () => {
  const data = collapseData();
  const W = mat(COL.d, COL.D, Array.from({ length: COL.d * COL.D }, (_, k) => Math.sin(k + 1) * 0.4));
  const Za = mulT(data.X, W);
  const Zb = mat(Za.r, Za.c, Za.a.map((v, k) => v + 0.05 * Math.cos(3 * k)));

  it("variance term is 0 when every dimension has std ≥ γ, and the invariance term is 0 for identical views", () => {
    const big = mat(Za.r, Za.c, Za.a.map((v) => v * 10));
    const r = vicreg(big, big, 25, 25, 1);
    expect(r.variance).toBe(0);
    expect(r.inv).toBe(0);
  });
  it("hand example: two points, one dimension", () => {
    // z = (0, 2), z' = (0, 1): Var(z) (n − 1) = 2, S = √(2 + 1e-4) > 1 → no penalty for z; Var(z') = 0.5 → penalty; d = 1 → no covariance.
    const r = vicreg(mat(2, 1, [0, 2]), mat(2, 1, [0, 1]), 25, 25, 1);
    close(r.inv, (0 + 1) / 2, 1e-12); // n = 2, d = 1
    close(r.variance, Math.max(0, 1 - Math.sqrt(0.5 + 1e-4)), 1e-12); // second view: Var = 0.5
    close(r.covariance, 0, 1e-12);
  });
  it("analytic gradients match finite differences", () => {
    const r = vicreg(Za, Zb, 25, 25, 1);
    for (const k of [0, 5, 37, 101, 200]) {
      const h = 1e-6;
      const up = mat(Za.r, Za.c, Za.a), dn = mat(Za.r, Za.c, Za.a);
      up.a[k] += h; dn.a[k] -= h;
      const num = (vicreg(up, Zb, 25, 25, 1).loss - vicreg(dn, Zb, 25, 25, 1).loss) / (2 * h);
      close(r.Ga.a[k], num, 1e-5);
    }
  });
  it("negative-cosine gradients match finite differences", () => {
    const r = negCos(Za, Zb);
    for (const k of [1, 17, 99]) {
      const h = 1e-6;
      const up = mat(Za.r, Za.c, Za.a), dn = mat(Za.r, Za.c, Za.a);
      up.a[k] += h; dn.a[k] -= h;
      close(r.gp.a[k], (negCos(up, Zb).loss - negCos(dn, Zb).loss) / (2 * h), 1e-6);
      const upT = mat(Zb.r, Zb.c, Zb.a), dnT = mat(Zb.r, Zb.c, Zb.a);
      upT.a[k] += h; dnT.a[k] -= h;
      close(r.gt.a[k], (negCos(Za, upT).loss - negCos(Za, dnT).loss) / (2 * h), 1e-6);
    }
  });
});

describe("CollapseLab toy outcomes (the claims the captions make)", () => {
  const runs = Object.fromEntries(COL_MODES.map((m) => [m, COL_SEEDS.map((s) => runCollapse(m, s))]));
  const last = (m: string) => runs[m].map((r) => r[r.length - 1]);

  it("is deterministic for a seed and snapshots every 10 steps", () => {
    const a = runCollapse("sg", 2), b = runCollapse("sg", 2);
    expect(a.length).toBe(COL.steps / COL.every + 1);
    expect(Array.from(a[a.length - 1].Z.a)).toEqual(Array.from(b[b.length - 1].Z.a));
  });
  it("positives only: complete collapse (std falls below 0.15 from about 1)", () => {
    for (const r of runs.pos) expect(r[0].std).toBeGreaterThan(0.8);
    for (const s of last("pos")) expect(s.std).toBeLessThan(0.15);
  });
  it("+ variance term: std stays near γ = 1 but the embeddings flatten to about one direction", () => {
    for (const s of last("var")) { expect(s.std).toBeGreaterThan(0.95); expect(s.rank).toBeLessThan(1.4); }
  });
  it("+ covariance term: spread and decorrelated (effective rank ≥ 3 of 4)", () => {
    for (const s of last("vic")) { expect(s.std).toBeGreaterThan(0.95); expect(s.rank).toBeGreaterThanOrEqual(3); }
  });
  it("predictor + stop-gradient: no collapse in this toy (std ≥ 0.9, rank ≥ 2.5)", () => {
    for (const s of last("sg")) { expect(s.std).toBeGreaterThan(0.9); expect(s.rank).toBeGreaterThan(2.5); }
  });
  it("without stop-gradient: std grows but rank falls (dimensional collapse the std meter misses)", () => {
    for (const s of last("nosg")) { expect(s.std).toBeGreaterThan(1.2); expect(s.rank).toBeLessThan(1.6); }
  });
});

describe("DINO head formulas", () => {
  it("centre update is the EMA c ← m·c + (1 − m)·mean(teacher logits)", () => {
    const c = updateCenter([1, 0], [[3, 1], [1, 3]], 0.9);
    close(c[0], 0.9 * 1 + 0.1 * 2, 1e-12);
    close(c[1], 0.9 * 0 + 0.1 * 2, 1e-12);
    // m = 0: the centre is just the current batch mean
    expect(updateCenter([5, 5], [[0, 2]], 0)).toEqual([0, 2]);
  });
  it("teacher output is softmax((t − c)/τ_t); subtracting the same number everywhere changes nothing", () => {
    const p = teacherProbs([0.2, 0.1, -0.3], [0.1, 0, 0], 0.04);
    const e = [Math.exp(0.1 / 0.04), Math.exp(0.1 / 0.04), Math.exp(-0.3 / 0.04)];
    const s = e[0] + e[1] + e[2];
    p.forEach((v, i) => close(v, e[i] / s, 1e-12));
    teacherProbs([1, 2, 3], [0.5, 0.5, 0.5], 0.1).forEach((v, i) => close(v, softmaxT([1, 2, 3], 0.1)[i], 1e-12));
  });
  it("lower temperature sharpens: entropy falls as τ falls; uniform gives ln K", () => {
    const z = [0.3, 0.1, 0, -0.2];
    expect(entropy(softmaxT(z, 0.04))).toBeLessThan(entropy(softmaxT(z, 0.1)));
    close(entropy(new Array(16).fill(1 / 16)), Math.log(16), 1e-12);
    expect(() => softmaxT(z, 0)).toThrow();
  });
  it("meters: identical one-hot rows → per-sample 0 and batch-mean 0; distinct one-hots → batch-mean ln B", () => {
    const one = (k: number) => Array.from({ length: 4 }, (_, i) => (i === k ? 1 : 0));
    const a = headMeters([one(2), one(2), one(2)]);
    close(a.perH, 0); close(a.batchH, 0); close(a.maxMean, 1);
    const b = headMeters([one(0), one(1), one(2), one(3)]);
    close(b.perH, 0); close(b.batchH, Math.log(4), 1e-12);
  });
});

describe("DinoHeadLab toy outcomes", () => {
  const lnK = Math.log(DH.K);
  const final = (c: Partial<typeof DINO_DEFAULT>) =>
    DH_SEEDS.map((seed) => { const r = runDino({ ...DINO_DEFAULT, ...c, seed }); return r.trace[r.trace.length - 1]; });

  it("defaults (centring and sharpening on): confident per image, spread over the batch", () => {
    for (const l of final({})) { expect(l.perH).toBeLessThan(0.4); expect(l.batchH).toBeGreaterThan(2.4); expect(dinoVerdict(l)).toBe("ok"); }
  });
  it("no centring: one prototype dominates for every seed", () => {
    for (const l of final({ center: false })) { expect(l.maxMean).toBeGreaterThan(0.7); expect(dinoVerdict(l)).toBe("dominant"); }
  });
  it("no sharpening (τ_t = τ_s): the output goes uniform, per-sample entropy ≈ ln K", () => {
    for (const l of final({ sharpen: false })) { close(l.perH, lnK, 0.02); expect(dinoVerdict(l)).toBe("uniform"); }
  });
  it("teacher temperature: 0.06 still works, 0.08 goes uniform (the toy's threshold is ρ·τ_s = 0.07)", () => {
    for (const l of final({ tauT: 0.06 })) expect(dinoVerdict(l)).toBe("ok");
    for (const l of final({ tauT: 0.08 })) expect(dinoVerdict(l)).toBe("uniform");
  });
  it("a very slow centre (m = 0.999) lets one prototype win", () => {
    for (const l of final({ m: 0.999 })) expect(dinoVerdict(l)).toBe("dominant");
  });
  it("frames every 5 steps; rows are probability vectors; same seed → same run", () => {
    const r = runDino(DINO_DEFAULT);
    expect(r.frames.length).toBe(DH.steps / DH.every + 1);
    for (const row of r.frames[10].P) close(row.reduce((a, b) => a + b, 0), 1, 1e-12);
    expect(runDino(DINO_DEFAULT).trace).toEqual(r.trace);
    expect(runDino({ ...DINO_DEFAULT, sharpen: false }).tauT).toBe(DINO_DEFAULT.tauS);
  });
});
