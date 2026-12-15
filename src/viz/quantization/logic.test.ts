import { describe, expect, it } from "vitest";
import {
  codeRange, decode, demoRow, effectiveBits, encode, FORMATS, gridLevels, maxValue, minNormal, minSubnormal, minValue,
  positiveValues, quantizeRow, roundHalfEven, stepNearOne, totalBits, type FloatFormat,
} from "./logic";

const F = FORMATS as Record<string, FloatFormat>;

describe("format constants match the specs", () => {
  it("bit widths", () => {
    expect(["fp32", "bf16", "fp16", "e4m3", "e5m2", "e2m1", "int8", "int4"].map((k) => totalBits(FORMATS[k]))).toEqual([32, 16, 16, 8, 8, 4, 8, 4]);
  });
  it("max values: FP16 65504, E4M3 448, E5M2 57344, E2M1 6, INT8 127, INT4 7", () => {
    expect(maxValue(F.fp16)).toBe(65504);
    expect(maxValue(F.e4m3)).toBe(448);
    expect(maxValue(F.e5m2)).toBe(57344);
    expect(maxValue(F.e2m1)).toBe(6);
    expect(maxValue(FORMATS.int8)).toBe(127);
    expect(minValue(FORMATS.int8)).toBe(-128);
    expect(maxValue(FORMATS.int4)).toBe(7);
    expect(minValue(FORMATS.int4)).toBe(-8);
  });
  it("FP32 and BF16 share the same range (8 exponent bits), about 3.4e38", () => {
    expect(maxValue(F.fp32)).toBeCloseTo(3.4028234663852886e38, -30);
    expect(maxValue(F.bf16)).toBeCloseTo(3.3895313892515355e38, -30);
  });
  it("step near 1 = 2^-mantissa bits", () => {
    expect(stepNearOne(F.fp32)).toBe(2 ** -23);
    expect(stepNearOne(F.bf16)).toBe(0.0078125);
    expect(stepNearOne(F.fp16)).toBe(0.0009765625);
    expect(stepNearOne(F.e4m3)).toBe(0.125);
    expect(stepNearOne(F.e5m2)).toBe(0.25);
    expect(stepNearOne(F.e2m1)).toBe(0.5);
  });
  it("smallest normal / subnormal numbers (OCP FP8 table: E4M3 2^-6 / 2^-9, E5M2 2^-14 / 2^-16)", () => {
    expect(minNormal(F.e4m3)).toBe(2 ** -6);
    expect(minSubnormal(F.e4m3)).toBe(2 ** -9);
    expect(minNormal(F.e5m2)).toBe(2 ** -14);
    expect(minSubnormal(F.e5m2)).toBe(2 ** -16);
    expect(minSubnormal(F.fp16)).toBe(2 ** -24);
  });
  it("FP4 E2M1 has exactly the values 0, 0.5, 1, 1.5, 2, 3, 4, 6", () => {
    expect(positiveValues(F.e2m1)).toEqual([0, 0.5, 1, 1.5, 2, 3, 4, 6]);
  });
  it("E4M3 has 127 non-negative finite values (one NaN code), max 448", () => {
    const v = positiveValues(F.e4m3);
    expect(v.length).toBe(127);
    expect(Math.max(...v)).toBe(448);
  });
});

describe("encode / decode", () => {
  it("known bit patterns", () => {
    expect(encode(1, F.fp32).bits).toBe("00111111100000000000000000000000"); // 0x3F800000
    expect(encode(-2, F.fp16).bits).toBe("1100000000000000"); // 0xC000
    expect(encode(1, F.bf16).bits).toBe("0011111110000000"); // 0x3F80
    expect(encode(448, F.e4m3).bits).toBe("01111110"); // S 1111 110
    expect(encode(57344, F.e5m2).bits).toBe("01111011"); // S 11110 11
    expect(encode(6, F.e2m1).bits).toBe("0111");
    expect(encode(-1, FORMATS.int8).bits).toBe("11111111");
    expect(encode(-8, FORMATS.int4).bits).toBe("1000");
  });
  it("FP32 rounding agrees with Math.fround", () => {
    for (const x of [0.1, 3.14159, -1234.5678, 1e-30, 6.02e23]) expect(encode(x, F.fp32).value).toBe(Math.fround(x));
  });
  it("0.1 in BF16 is 0.10009765625, in FP16 0.0999755859375", () => {
    expect(encode(0.1, F.bf16).value).toBe(0.10009765625);
    expect(encode(0.1, F.fp16).value).toBe(0.0999755859375);
  });
  it("E4M3: 3.3 → 3.25, 0.3 → 0.3125; E2M1: 2.6 → 3, 0.2 → 0 (underflow), 5 → 4 (tie to even)", () => {
    expect(encode(3.3, F.e4m3).value).toBe(3.25);
    expect(encode(0.3, F.e4m3).value).toBe(0.3125);
    expect(encode(2.6, F.e2m1).value).toBe(3);
    const u = encode(0.2, F.e2m1);
    expect(u.value).toBe(0);
    expect(u.underflow).toBe(true);
    expect(encode(5, F.e2m1).value).toBe(4);
  });
  it("overflow saturates to ±max and is flagged", () => {
    const e = encode(1000, F.e4m3);
    expect(e.value).toBe(448);
    expect(e.overflow).toBe(true);
    expect(encode(-70000, F.fp16).value).toBe(-65504);
    expect(encode(200, FORMATS.int8).value).toBe(127);
    expect(encode(200, FORMATS.int8).overflow).toBe(true);
  });
  it("subnormals are encoded with a zero exponent field", () => {
    const e = encode(2 ** -9, F.e4m3);
    expect(e.subnormal).toBe(true);
    expect(e.bits).toBe("00000001");
  });
  it("decode(encode(x)) round-trips for every finite code of the small formats", () => {
    for (const k of ["e4m3", "e5m2", "e2m1"]) {
      for (const v of positiveValues(F[k])) {
        expect(decode(encode(v, F[k]).bits, F[k])).toBe(v);
        expect(decode(encode(-v, F[k]).bits, F[k])).toBe(-v);
      }
    }
  });
  it("special codes decode to NaN / inf where the format has them", () => {
    expect(decode("01111111", F.e4m3)).toBeNaN();
    expect(decode("01111100", F.e5m2)).toBe(Infinity);
    expect(decode("0111", F.e2m1)).toBe(6); // FP4 has no special codes
  });
  it("round half to even", () => {
    expect([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 2.4, -2.6].map(roundHalfEven)).toEqual([0, 2, 2, -0, -2, -2, 2, -3]);
  });
});

describe("integer quantization of a row", () => {
  it("code ranges", () => {
    expect(codeRange(4, "sym")).toEqual([-7, 7]);
    expect(codeRange(4, "asym")).toEqual([0, 15]);
    expect(codeRange(8, "sym")).toEqual([-127, 127]);
  });
  it("symmetric hand example: [-1, -0.3, 0, 0.2, 0.6] at 4 bits → scale 1/7, codes [-7, -2, 0, 1, 4]", () => {
    const r = quantizeRow([-1, -0.3, 0, 0.2, 0.6], 4, "sym", 5);
    expect(r.scales[0]).toBeCloseTo(1 / 7, 12);
    expect(r.q).toEqual([-7, -2, 0, 1, 4]);
  });
  it("asymmetric hand example: [-1, 0, 0.4, 2] at 4 bits → scale 0.2, zero point 5, codes [0, 5, 7, 15]", () => {
    const r = quantizeRow([-1, 0, 0.4, 2], 4, "asym", 4);
    expect(r.scales[0]).toBeCloseTo(0.2, 12);
    expect(r.zeros[0]).toBe(5);
    expect(r.q).toEqual([0, 5, 7, 15]);
    expect(r.deq[1]).toBe(0); // zero stays exact
  });
  it("round-trip error is at most half a step", () => {
    const x = demoRow(true);
    for (const bits of [8, 4, 3, 2]) for (const scheme of ["sym", "asym"] as const) for (const g of [16, 64]) {
      const r = quantizeRow(x, bits, scheme, g);
      x.forEach((v, i) => expect(Math.abs(v - r.deq[i])).toBeLessThanOrEqual(r.scales[Math.floor(i / g)] / 2 + 1e-12));
    }
  });
  it("all-zero group gives zeros, no NaN", () => {
    for (const scheme of ["sym", "asym"] as const) {
      const r = quantizeRow([0, 0, 0, 0, 1, -1, 0.5, 0.25], 4, scheme, 4);
      expect(r.deq.slice(0, 4)).toEqual([0, 0, 0, 0]);
      expect(r.deq.every(Number.isFinite)).toBe(true);
    }
  });
  it("with outliers, per-group (16) beats per-tensor by a wide margin at 4 bits", () => {
    const x = demoRow(true);
    const tensor = quantizeRow(x, 4, "sym", 64);
    const group = quantizeRow(x, 4, "sym", 16);
    expect(group.mse * 3).toBeLessThan(tensor.mse);
    expect(tensor.zeroed).toBeGreaterThan(group.zeroed);
  });
  it("more bits → less error", () => {
    const x = demoRow(false);
    const m = [2, 3, 4, 8].map((b) => quantizeRow(x, b, "sym", 64).mse);
    for (let i = 1; i < m.length; i++) expect(m[i]).toBeLessThan(m[i - 1]);
  });
  it("demo row is deterministic and has the outliers where expected", () => {
    const a = demoRow(true), b = demoRow(true);
    expect(a).toEqual(b);
    expect(a[11]).toBe(4);
    expect(a[45]).toBe(-3);
    expect(Math.max(...demoRow(false).map(Math.abs))).toBeLessThanOrEqual(1.2);
  });
  it("grid levels: 16 for 4-bit asymmetric, 15 for symmetric", () => {
    expect(gridLevels(0.2, 5, 4, "asym").length).toBe(16);
    expect(gridLevels(1 / 7, 0, 4, "sym").length).toBe(15);
  });
});

describe("effective bits per weight", () => {
  it("INT4, group 128, FP16 scale → 4.125; plus an FP16 zero point → 4.25", () => {
    expect(effectiveBits(4, 128, 16)).toBe(4.125);
    expect(effectiveBits(4, 128, 16, 16)).toBe(4.25);
  });
  it("MXFP4 (32 values, 8-bit scale) → 4.25; NVFP4 (16 values, 8-bit scale) → 4.5", () => {
    expect(effectiveBits(4, 32, 8)).toBe(4.25);
    expect(effectiveBits(4, 16, 8)).toBe(4.5);
  });
});
