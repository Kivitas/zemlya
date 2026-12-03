"""Markdown comparison of result JSONs:  python -m benchmarks.compare docs/results/a.json docs/results/b.json
Verdict plan-vs-policy: better/worse if the 95% CI of the paired diff (plan - policy) excludes 0, else unclear."""
from __future__ import annotations

import json
import sys

POL = ("zero", "random", "behaviour", "policy", "plan", "auto")


def verdict(ci, lower_better=True):
    lo, hi = ci
    if hi < 0:
        return "better" if lower_better else "worse"
    if lo > 0:
        return "worse" if lower_better else "better"
    return "unclear"


def table(paths):
    L = ["| run | task | policy | cost | 95% CI | diff vs zero | diff vs policy | verdict vs policy |",
         "|---|---|---|---|---|---|---|---|"]
    for p in paths:
        d = json.load(open(p))
        for pol in POL:
            r = d["results"].get(pol)
            if r is None:
                continue
            f = lambda m, c: f"{r[m]:+.4f} [{r[c][0]:+.4f}, {r[c][1]:+.4f}]" if m in r else "-"  # noqa: E731
            v = verdict(r["diff_policy_ci"]) if pol != "policy" and "diff_policy_ci" in r else "-"
            L.append(f"| {d['name']} | {d['task']} | {pol} | {r['mean']:.4f} | [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] | "
                     f"{f('diff', 'diff_ci')} | {f('diff_policy', 'diff_policy_ci')} | {v} |")
    return "\n".join(L)


if __name__ == "__main__":
    print(table(sys.argv[1:]))
