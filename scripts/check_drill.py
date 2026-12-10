"""Run a drill's hidden tests against solution.py (must pass) and starter.py (must fail).
Usage: uv run --with numpy python scripts/check_drill.py src/content/drills/<slug>"""
import json, sys, pathlib

d = pathlib.Path(sys.argv[1])
tests = (d / "tests.py").read_text()
ok = True
for name, want in [("solution.py", True), ("starter.py", False)]:
    ns: dict = {}
    exec(compile((d / name).read_text(), name, "exec"), ns)
    body, last = tests.rsplit("\n", 2)[0], tests.strip().splitlines()[-1]
    exec(compile(body, "tests.py", "exec"), ns)
    res = json.loads(eval(last, ns))
    passed = sum(r["ok"] for r in res)
    good = (passed == len(res)) if want else (passed == 0)
    ok &= good
    print(f"{'OK ' if good else 'BAD'} {name}: {passed}/{len(res)} passed")
    for r in res:
        if r["ok"] != want:
            print("   ", r)
sys.exit(0 if ok else 1)
