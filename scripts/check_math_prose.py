"""Find prose that was rendered as KaTeX math in the built site.

A bare currency `$` (e.g. "$1 per 1M input and $4 per 1M output") pairs up
with the next `$` and turns the text between them into math. KaTeX parses it
without error, so `grep katex-error dist` does not catch it.

Usage: python3 scripts/check_math_prose.py [dist]
Exits 1 and lists the formulas if any rendered formula contains plain words.
Fix: write money as `\\$` in markdown (`\\\\$` inside double-quoted YAML).
"""

import glob
import html
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "dist"
WORDS = re.compile(
    r"\b(per|month|day|input|output|tokens|document|GPU|hour|for|the|and)\b|[а-яА-ЯёЁ]{3,}"
)
bad: dict[str, set[str]] = {}
for f in glob.glob(f"{root}/**/*.html", recursive=True):
    s = open(f, encoding="utf-8").read()
    for tex in re.findall(r'<annotation encoding="application/x-tex">(.*?)</annotation>', s, re.S):
        t = html.unescape(tex)
        if WORDS.search(re.sub(r"\\text\{[^}]*\}", "", t)):
            bad.setdefault(t[:120], set()).add(f[len(root) + 1 :])
for tex, pages in bad.items():
    print(repr(tex), "|", ", ".join(sorted(pages)[:4]))
print(f"{len(bad)} suspicious formula(s)")
sys.exit(1 if bad else 0)
