# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json
import re as _re
from fractions import Fraction as _Fr

import numpy as _np

_rng = _np.random.default_rng(0)


def _ref_norm(ans):
    if ans is None:
        return None
    s = _re.sub(r"\s+", "", str(ans)).replace("$", "")
    if s.endswith("."):
        s = s[:-1]
    m = _re.fullmatch(r"([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", s)
    if m and int(m.group(3)) != 0:
        v = _Fr(int(m.group(2)), int(m.group(3)))
        return -v if m.group(1) == "-" else v
    m = _re.fullmatch(r"([+-]?\d+)/([+-]?\d+)", s)
    if m and int(m.group(2)) != 0:
        return _Fr(int(m.group(1)), int(m.group(2)))
    if _re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)", s):
        return _Fr(s)
    return s


def _ref_adv(r, G, eps=1e-6, scale=True):
    g = _np.asarray(r, dtype=float).reshape(-1, G)
    a = g - g.mean(axis=1, keepdims=True)
    if scale:
        a = a / (g.std(axis=1, keepdims=True) + eps)
    return a.reshape(-1)


def _raises(fn, *args, **kwargs):
    # True only for ValueError; any other exception (NotImplementedError too) propagates and fails the test
    try:
        fn(*args, **kwargs)
    except ValueError:
        return True
    return False


def _same_vote(got, want, what):
    assert _ref_norm(got) == _ref_norm(want), f"{what}: got {got!r}, expected {want!r}"


def test_extract_simple():
    "extract_answer: a plain box, spaces inside the box are stripped"
    for text, want in [(r"So the answer is \boxed{42}.", "42"), (r"\boxed{ 7 }", "7"), (r"x = \boxed{-3.5} done", "-3.5")]:
        got = extract_answer(text)
        assert got == want, f"{text!r}: got {got!r}, expected {want!r}"


def test_extract_nested():
    "extract_answer: nested braces, e.g. \\boxed{\\frac{1}{2}} -> \\frac{1}{2}"
    for text, want in [(r"Thus \boxed{\frac{1}{2}}.", r"\frac{1}{2}"),
                       (r"\boxed{\sqrt{x^{2}+1}} and {more} text", r"\sqrt{x^{2}+1}"),
                       (r"\boxed{\{1, 2\}}", r"\{1, 2\}")]:
        got = extract_answer(text)
        assert got == want, f"{text!r}: got {got!r}, expected {want!r}"


def test_extract_last_box():
    "extract_answer: with several boxes the LAST one wins (also when it is nested)"
    for text, want in [(r"First \boxed{3}, wait, actually \boxed{5}.", "5"),
                       (r"\boxed{1} \boxed{2} \boxed{\frac{3}{4}}", r"\frac{3}{4}"),
                       (r"\boxed{\frac{1}{2}} no: \boxed{0}", "0")]:
        got = extract_answer(text)
        assert got == want, f"{text!r}: got {got!r}, expected {want!r}"


def test_extract_missing_unbalanced():
    "extract_answer: no box -> None; the last box never closed -> None (no fallback to an earlier box)"
    for text in ["The answer is 42.", "", r"\box{3}", r"boxed{3}", r"\boxed{\frac{1}{2}", r"\boxed{3} then \boxed{4"]:
        got = extract_answer(text)
        assert got is None, f"{text!r}: got {got!r}, expected None"


def test_normalize_equivalent():
    "normalize_answer: 0.5 = 1/2 = \\frac{1}{2} = $\\frac{1}{2}$ = .5; 3.0 = 3 = 3. ; -\\frac{3}{4} = -0.75; 0.3 = 3/10"
    classes = [["0.5", "1/2", r"\frac{1}{2}", r"$\frac{1}{2}$", " 1 / 2 ", "0.50", ".5"],
               ["3", "3.0", "3.", "$3$", " 3 "],
               [r"-\frac{3}{4}", "-0.75", "-3/4", r"\frac{-3}{4}"],
               ["0.3", "3/10", r"\frac{3}{10}", "0.30"],
               ["x + 1", "x+1", "$x+1$."]]
    for cls in classes:
        vals = [normalize_answer(a) for a in cls]
        for a, v in zip(cls, vals):
            assert v == vals[0], f"{a!r} and {cls[0]!r} should be equal after normalising, got {v!r} and {vals[0]!r}"


def test_normalize_distinct():
    "normalize_answer: different answers stay different; 1/0 does not crash; None -> None"
    for a, b in [("1/2", "1/3"), ("0.5", "5"), ("x+1", "x+2"), ("12", "1.2"), (r"\frac{1}{2}", "2"), ("-1", "1")]:
        assert normalize_answer(a) != normalize_answer(b), f"{a!r} and {b!r} must not be equal"
    for a in ["1/0", r"\frac{1}{0}"]:
        normalize_answer(a)   # must not raise ZeroDivisionError
    assert normalize_answer(None) is None, "normalize_answer(None) should be None"


_GOOD = "<think>2 + 2 is 4, half of that is 2... no, the question asks for 1/2 of 1.</think> The answer is \\boxed{\\frac{1}{2}}."


def test_reward_correct_wrong():
    "math_reward: correct 1.0, wrong 0.0, plus format_bonus when the <think> format holds"
    cases = [(_GOOD, "0.5", 0.1, 1.1), (_GOOD, "1/2", 0.0, 1.0), (_GOOD, "1/3", 0.1, 0.1),
             (r"The answer is \boxed{0.5}", r"\frac{1}{2}", 0.1, 1.0), (r"\boxed{7}", "8", 0.1, 0.0),
             ("<think>easy</think> \\boxed{12}", "12", 0.25, 1.25)]
    for text, gold, bonus, want in cases:
        got = math_reward(text, gold, format_bonus=bonus)
        assert abs(float(got) - want) < 1e-9, f"text {text[:50]!r}..., gold {gold!r}, bonus {bonus}: got {got}, expected {want}"


def test_reward_no_box():
    "math_reward: no box is wrong even if the number is in the text; the format bonus is paid only if the format holds"
    for text, want in [("<think>it is 42</think> The answer is 42.", 0.1), ("The answer is 42.", 0.0), ("42", 0.0)]:
        got = math_reward(text, "42")
        assert abs(float(got) - want) < 1e-9, f"{text!r}: got {got}, expected {want}"


def test_reward_format_rule():
    "math_reward format rule: exactly one <think> and one </think>, in order, last box after </think>"
    bad = ["<think>a</think><think>b</think> \\boxed{5}",      # two blocks
           "<think>a \\boxed{5}",                               # never closed
           "</think> a <think> \\boxed{5}",                     # wrong order
           "<think>a</think> b </think> \\boxed{5}",            # two closing tags
           "<think>try \\boxed{5}</think> done"]                # the answer is inside the thinking
    for text in bad:
        got = math_reward(text, "3")
        assert abs(float(got)) < 1e-9, f"{text!r} (wrong answer, broken format): got {got}, expected 0.0"
    got = math_reward("<think>try \\boxed{1}, no</think> so \\boxed{5}", "3")
    assert abs(float(got) - 0.1) < 1e-9, f"a box inside the thinking is fine if the last box comes after </think>: got {got}, expected 0.1"


def test_reward_hack():
    "math_reward resists hacks: many boxes (only the last counts), '3 or 4' in one box, the gold number only in the text"
    hacks = [r"\boxed{3} \boxed{4} \boxed{5} \boxed{6} \boxed{7}",
             r"It is \boxed{3}. Or maybe \boxed{4}",
             r"\boxed{3 or 4}", r"\boxed{3, 4}",
             r"I know the answer is 3 but I will write \boxed{4}"]
    for text in hacks:
        got = math_reward(text, "3")
        assert abs(float(got)) < 1e-9, f"reward hack {text!r} got {got}, expected 0.0 (gold is 3)"
    got = math_reward(r"\boxed{4} hmm, no: \boxed{3}", "3")
    assert abs(float(got) - 1.0) < 1e-9, f"a correction where the LAST box is right should get 1.0, got {got}"


def test_grpo_hand():
    "grpo_advantages: [1, 0, 0, 0] -> [1.732, -0.577, -0.577, -0.577] (population std); [1, 0, 0, 1] -> [1, -1, -1, 1]"
    s3 = 3 ** 0.5
    for r, want in [([1, 0, 0, 0], [s3, -1 / s3, -1 / s3, -1 / s3]), ([1, 0, 0, 1], [1, -1, -1, 1])]:
        got = _np.asarray(grpo_advantages(_np.array(r, dtype=float), 4), dtype=float)
        assert got.shape == (4,), f"{r}: shape {got.shape}, expected (4,)"
        _np.testing.assert_allclose(got, want, atol=1e-4, err_msg=f"rewards {r} (std must use ddof = 0)")


def test_grpo_per_group():
    "grpo_advantages normalises each group on its own, not over the whole batch; matches a reference on random rewards"
    r = _np.array([1, 0, 0, 0, 1, 1, 1, 0], dtype=float)
    s3 = 3 ** 0.5
    got = _np.asarray(grpo_advantages(r, 4), dtype=float)
    _np.testing.assert_allclose(got, [s3, -1 / s3, -1 / s3, -1 / s3, 1 / s3, 1 / s3, 1 / s3, -s3], atol=1e-4,
                                err_msg="two groups [1,0,0,0] and [1,1,1,0]")
    for G in (2, 4, 8):
        x = _rng.choice([0.0, 0.1, 1.0, 1.1], size=16 * G)
        x[:G] = 1.1                              # one all-equal group
        _np.testing.assert_allclose(_np.asarray(grpo_advantages(x, G), dtype=float), _ref_adv(x, G), atol=1e-6,
                                    err_msg=f"random rewards, G = {G}")


def test_grpo_equal_groups():
    "grpo_advantages: an all-equal group gives exact zeros (no NaN); the advantages of every group sum to 0"
    r = _np.array([1, 1, 1, 1, 0, 0, 0, 0, 0.1, 1.1, 0.1, 0.1], dtype=float)
    got = _np.asarray(grpo_advantages(r, 4), dtype=float)
    assert not _np.any(_np.isnan(got)), f"got NaN: {got}"
    _np.testing.assert_allclose(got[:8], 0.0, atol=1e-12, err_msg="all-equal groups must give 0")
    x = _rng.random(40)
    for scale in (True, False):
        a = _np.asarray(grpo_advantages(x, 8, scale_by_std=scale), dtype=float).reshape(5, 8)
        _np.testing.assert_allclose(a.mean(axis=1), 0.0, atol=1e-9, err_msg=f"group means of advantages, scale_by_std={scale}")


def test_grpo_no_std():
    "grpo_advantages(scale_by_std=False) is r - group mean (the Dr. GRPO variant): [1, 0, 0, 0] -> [0.75, -0.25, -0.25, -0.25]"
    got = _np.asarray(grpo_advantages(_np.array([1, 0, 0, 0, 1, 1, 0, 0.0]), 4, scale_by_std=False), dtype=float)
    _np.testing.assert_allclose(got, [0.75, -0.25, -0.25, -0.25, 0.5, 0.5, -0.5, -0.5], atol=1e-12)
    x = _rng.random(24)
    _np.testing.assert_allclose(_np.asarray(grpo_advantages(x, 6, scale_by_std=False), dtype=float), _ref_adv(x, 6, scale=False), atol=1e-12)


def test_grpo_errors():
    "grpo_advantages: accepts a list, keeps the input unchanged, raises ValueError on bad shapes"
    r = _np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    before = r.copy()
    got = _np.asarray(grpo_advantages(r, 3), dtype=float)
    assert got.shape == (6,), f"shape {got.shape}, expected (6,)"
    _np.testing.assert_array_equal(r, before, err_msg="the input array was modified")
    _np.testing.assert_allclose(_np.asarray(grpo_advantages([1, 0, 0, 1, 0, 1], 3), dtype=float), _ref_adv(r, 3), atol=1e-9,
                                err_msg="a plain list input")
    for args, what in [((r, 4), "length 6 with group_size 4"), ((r, 0), "group_size 0"),
                       ((r.reshape(2, 3), 3), "a 2-D array"), ((_np.array([]), 2), "an empty array")]:
        assert _raises(grpo_advantages, *args), f"{what} should raise ValueError"


def test_zero_signal_fraction():
    "zero_signal_fraction: share of all-equal groups; 1.0 vs 1.1 (format bonus) is a signal; ValueError on bad shapes"
    cases = [([1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0], 4, 2 / 3), ([1, 0, 1, 0], 2, 0.0), ([0, 0, 0, 0, 0, 0], 3, 1.0),
             ([1.0, 1.1, 1.1, 1.1, 0.1, 0.1, 0.1, 0.1], 4, 0.5), ([1, 0, 1], 1, 1.0)]
    for r, G, want in cases:
        got = zero_signal_fraction(_np.array(r, dtype=float), G)
        assert abs(float(got) - want) < 1e-9, f"rewards {r}, G = {G}: got {got}, expected {want}"
    assert _raises(zero_signal_fraction, _np.zeros(5), 2), "length 5 with group_size 2 should raise ValueError"


def test_p_zero_values():
    "p_zero_signal: (0.5, 8) = 0.0078125; (0.9, 8) = 0.43046722; q = 0 or 1 -> 1; G = 1 -> 1; works on arrays"
    for q, G, want in [(0.5, 8, 0.0078125), (0.9, 8, 0.43046722), (0.1, 8, 0.43046722), (0.0, 8, 1.0), (1.0, 4, 1.0),
                       (0.3, 1, 1.0), (0.5, 2, 0.5)]:
        got = p_zero_signal(q, G)
        assert abs(float(got) - want) < 1e-9, f"q = {q}, G = {G}: got {got}, expected {want}"
    qs = _np.array([0.0, 0.5, 0.9, 1.0])
    got = _np.asarray(p_zero_signal(qs, 8), dtype=float)
    _np.testing.assert_allclose(got, [1.0, 0.0078125, 0.43046722, 1.0], atol=1e-9, err_msg="array input")


def test_p_zero_shape():
    "p_zero_signal is symmetric in q <-> 1 - q and falls as G grows for 0 < q < 1"
    for q in (0.05, 0.2, 0.37, 0.5, 0.8):
        for G in (2, 5, 8, 16):
            a, b = float(p_zero_signal(q, G)), float(p_zero_signal(1 - q, G))
            assert abs(a - b) < 1e-12, f"q = {q}, G = {G}: {a} vs q = {1 - q}: {b}, should be equal"
        vals = [float(p_zero_signal(q, G)) for G in range(1, 17)]
        assert all(x > y for x, y in zip(vals, vals[1:])), f"q = {q}: should fall with G, got {_np.round(vals, 4).tolist()}"


def test_prompts_needed():
    "prompts_needed = batch / (1 - mean p_zero): 512 groups, qs [1, 1, 0.9, 0.5, 0.1], G 8 -> 1201.17; all zero-signal -> ValueError"
    got = prompts_needed(512, [1.0, 1.0, 0.9, 0.5, 0.1], 8)
    assert abs(float(got) - 1201.1712959) < 1e-4, f"got {got}, expected 1201.17"
    got = prompts_needed(100, [0.5] * 4, 8)
    assert abs(float(got) - 100 / (1 - 1 / 128)) < 1e-9, f"got {got}, expected {100 / (1 - 1 / 128):.4f}"
    got = prompts_needed(64, _np.array([0.1, 0.9]), 8)
    want = 64 / (1 - 0.43046722)
    assert abs(float(got) - want) < 1e-4, f"qs [0.1, 0.9]: got {got}, expected {want:.3f} (average p_zero over prompts, not p_zero of the average q)"
    assert _raises(prompts_needed, 256, [0.0, 1.0, 1.0], 8), "when every prompt is zero-signal, prompts_needed should raise ValueError"


def test_majority_basic():
    "majority_vote: the most common answer; equivalent forms vote together (1/2, 0.5, \\frac{1}{2})"
    _same_vote(majority_vote(["3", "5", "3"]), "3", "['3', '5', '3']")
    votes = ["0.3", "1/2", "0.3", "0.5", r"\frac{1}{2}"]
    _same_vote(majority_vote(votes), "1/2", f"{votes} (0.3 twice, but 1/2 three times in different forms)")
    _same_vote(majority_vote(["x+1", " x + 1 ", "x+2"]), "x+1", "spaces in non-numeric answers")


def test_majority_ties():
    "majority_vote: a tie goes to the answer seen first (not the alphabetically or numerically smaller one)"
    for votes, want in [(["b", "a", "a", "b"], "b"), (["9", "10"], "9"), (["2", "1"], "2"), (["7", "5", "5", "7", "9"], "7"),
                        (["z", "y", "x"], "z"), (["0.5", "2", "1/2", "2"], "0.5")]:
        _same_vote(majority_vote(votes), want, f"{votes}")


def test_majority_none():
    "majority_vote: None answers (no box found) are ignored; all None or an empty list -> None"
    _same_vote(majority_vote([None, None, "4", None, "3", "4"]), "4", "[None, None, '4', None, '3', '4']")
    _same_vote(majority_vote([None, "7"]), "7", "[None, '7']")
    for votes in ([None, None], []):
        got = majority_vote(votes)
        assert got is None, f"{votes}: got {got!r}, expected None"


_SPREAD = ["7", "1", "2", "7", "3"]       # 2 of 5 right, wrong answers all different
_DOMINANT = ["5", "7", "5", "7", "5"]     # 2 of 5 right, one wrong answer repeated


def test_maj_at_k_vs_pass1():
    "maj_at_k: spread-out wrong answers -> maj@5 = 1 > pass@1 = 0.4; one dominant wrong answer -> maj@5 = 0 < 0.4"
    for answers, want in [(_SPREAD, 1.0), (_DOMINANT, 0.0)]:
        got = maj_at_k([answers], ["7"], 5)
        assert abs(float(got) - want) < 1e-9, f"{answers}, gold 7: maj@5 got {got}, expected {want} (pass@1 = 0.4)"
    got = maj_at_k([_SPREAD, _DOMINANT, ["0.5", "1/3", "1/2"]], ["7", "7", r"\frac{1}{2}"], 3)
    assert abs(float(got) - 2 / 3) < 1e-9, f"three problems, k = 3: got {got}, expected 2/3 (gold is normalised too)"


def test_maj_at_k_first_k():
    "maj_at_k votes over the FIRST k answers only; maj@1 scores the first answer"
    answers, gold = [["2", "2", "1", "1", "1"]], ["1"]
    for k, want in [(1, 0.0), (3, 0.0), (5, 1.0)]:
        got = maj_at_k(answers, gold, k)
        assert abs(float(got) - want) < 1e-9, f"{answers[0]}, gold 1, k = {k}: got {got}, expected {want}"
    got = maj_at_k([_SPREAD, _DOMINANT], ["7", "7"], 1)
    assert abs(float(got) - 0.5) < 1e-9, f"maj@1: got {got}, expected 0.5"
    got = maj_at_k([[None, None, "3"]], ["3"], 3)
    assert abs(float(got) - 1.0) < 1e-9, f"[None, None, '3'], k = 3: got {got}, expected 1.0"


def test_maj_at_k_errors():
    "maj_at_k raises ValueError when k is larger than the sampled answers, k < 1, or gold has the wrong length"
    assert abs(float(maj_at_k([["1", "2"]], ["1"], 2)) - 1.0) < 1e-9, "a tie ['1', '2'] goes to '1'"
    for args, what in [(([["1", "2"], ["3"]], ["1", "3"], 2), "k = 2 but problem 2 has 1 answer"),
                       (([["1", "2"]], ["1"], 0), "k = 0"), (([["1", "2"]], ["1", "2"], 1), "2 gold answers for 1 problem")]:
        assert _raises(maj_at_k, *args), f"{what} should raise ValueError"


def test_maj_at_k_rng():
    "maj_at_k with rng votes over k random answers: about 0.5 where the first k give 0; k = all gives the same as no rng"
    probs, gold = [["1"] * 5 + ["2"] * 5 for _ in range(400)], ["2"] * 400
    assert abs(float(maj_at_k(probs, gold, 3))) < 1e-9, "without rng the first 3 answers are all '1': expected 0.0"
    got = float(maj_at_k(probs, gold, 3, rng=_np.random.default_rng(0)))
    assert 0.38 < got < 0.62, f"with rng, k = 3 of 5 '1' and 5 '2': got {got}, expected about 0.5"
    data = [_SPREAD, _DOMINANT]
    a, b = float(maj_at_k(data, ["7", "7"], 5)), float(maj_at_k(data, ["7", "7"], 5, rng=_np.random.default_rng(1)))
    assert abs(a - b) < 1e-9, f"k = number of answers: with rng {b}, without {a}, should be equal"


_results = []
for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        try:
            _fn()
            _results.append({"id": _name, "name": _fn.__doc__, "ok": True})
        except NotImplementedError:
            _results.append({"id": _name, "name": _fn.__doc__, "ok": False, "error": "not implemented yet", "code": "not_implemented"})
        except Exception as _e:
            _results.append({"id": _name, "name": _fn.__doc__, "ok": False, "error": f"{type(_e).__name__}: {str(_e)[:300]}"})
_json.dumps(_results)
