# Hidden tests. Run after the user's code in the same namespace; the last expression is a JSON report.
import json as _json

_CORPUS = {"low": 5, "lower": 2, "newest": 6, "widest": 3}


def _split(corpus):
    return {tuple(w): f for w, f in corpus.items()}


def test_pair_counts():
    "get_pair_counts weights pairs by word frequency"
    got = get_pair_counts(_split(_CORPUS))
    want = {("l", "o"): 7, ("o", "w"): 7, ("w", "e"): 8, ("e", "r"): 2, ("n", "e"): 6, ("e", "w"): 6,
            ("e", "s"): 9, ("s", "t"): 9, ("w", "i"): 3, ("i", "d"): 3, ("d", "e"): 3}
    assert dict(got) == want, f"got {dict(got)}"


def test_pair_counts_repeats():
    "a pair seen twice in one word is counted twice"
    got = get_pair_counts({("a", "b", "a", "b"): 3, ("x",): 10})
    assert dict(got) == {("a", "b"): 6, ("b", "a"): 3}, f"got {dict(got)}"


def test_merge_pair():
    "merge_pair joins the pair in every word and keeps frequencies"
    got = merge_pair({("l", "o", "w"): 5, ("l", "o", "w", "e", "r"): 2, ("n", "e", "w"): 6}, ("l", "o"))
    want = {("lo", "w"): 5, ("lo", "w", "e", "r"): 2, ("n", "e", "w"): 6}
    assert got == want, f"got {got}"


def test_merge_overlap():
    "overlapping pairs merge left to right: ('a','a','a') -> ('aa','a')"
    got = merge_pair({("a", "a", "a"): 1, ("a", "a", "a", "a"): 2}, ("a", "a"))
    assert got == {("aa", "a"): 1, ("aa", "aa"): 2}, f"got {got}"


def test_train_first_merges():
    "train_bpe on the toy corpus: es, est, lo, low come first"
    got = train_bpe(_CORPUS, 4)
    want = [("e", "s"), ("es", "t"), ("l", "o"), ("lo", "w")]
    assert [tuple(p) for p in got] == want, f"got {got}"


def test_train_full():
    "train_bpe matches the reference for 10 merges"
    got = train_bpe(_CORPUS, 10)
    want = [("e", "s"), ("es", "t"), ("l", "o"), ("lo", "w"), ("e", "w"), ("ew", "est"),
            ("n", "ewest"), ("d", "est"), ("i", "dest"), ("w", "idest")]
    assert [tuple(p) for p in got] == want, f"got {got}"


def test_train_tie_break():
    "ties go to the lexicographically smallest pair"
    got = train_bpe({"cd": 1, "ab": 1}, 1)
    assert [tuple(p) for p in got] == [("a", "b")], f"got {got}"


def test_train_edge_cases():
    "empty corpus or num_merges=0 gives no merges; training stops when no pairs remain"
    assert list(train_bpe({}, 5)) == [], "empty corpus"
    assert list(train_bpe(_CORPUS, 0)) == [], "num_merges=0"
    got = train_bpe({"ab": 1, "cd": 1}, 5)
    assert [tuple(p) for p in got] == [("a", "b"), ("c", "d")], f"expected early stop, got {got}"


def test_encode_seen():
    "encode splits new words with the learned merges"
    merges = train_bpe(_CORPUS, 10)
    assert list(encode("lowest", merges)) == ["low", "est"], f"lowest -> {encode('lowest', merges)}"
    assert list(encode("newer", merges)) == ["n", "ew", "e", "r"], f"newer -> {encode('newer', merges)}"


def test_encode_order():
    "encode applies merges in learned order, not longest match"
    got = encode("abc", [("b", "c"), ("a", "b")])
    assert list(got) == ["a", "bc"], f"got {got}"


def test_encode_no_merges():
    "a word with no applicable merges stays as characters; empty word gives []"
    merges = train_bpe(_CORPUS, 10)
    assert list(encode("xyz", merges)) == ["x", "y", "z"], f"got {encode('xyz', merges)}"
    assert list(encode("", merges)) == [], f"got {encode('', merges)}"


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
