#!/usr/bin/env python
"""Get this server ready so that researchers never have to.

Researchers use the website; they do not install anything. This is the administrator's one command
for making that true, and it is safe to run repeatedly (every step skips what is already in place).

  scripts/provision.py                 show which models are ready and what is missing
  scripts/provision.py --envs          build the model environments (scripts/setup_envs.sh)
  scripts/provision.py --weights       fetch the weights that are not bundled (scripts/fetch_weights.sh)
  scripts/provision.py --warm          run each model that downloads weights on first use once, so that
                                       the download happens now and not during a researcher's first run
  scripts/provision.py --all           all of the above, then the report

Weights that model libraries download themselves go to CHEMISTRYAI_CACHE (default var/cache). Mount
that directory as a volume and they survive redeploys.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistryai import provision  # noqa: E402
from chemistryai.registry import get_registry  # noqa: E402
from chemistryai.runner import get_runner  # noqa: E402


def show() -> int:
    rep = provision.report()
    print(f"{rep['ready']} of {rep['total']} models are ready to run (weight cache: {rep['cache_dir']})\n")
    not_ready = 0
    for mid, r in rep["models"].items():
        if r["ready"]:
            continue
        not_ready += 1
        print(f"  NOT READY  {mid:32s} {r['admin_action'] or ''}")
    first_use = [m for m, r in rep["models"].items() if r["weights"] == "first_use" and r["ready"]]
    if first_use:
        print(f"\n  {len(first_use)} ready model(s) download weights on first use; run --warm to do it now: {', '.join(first_use)}")
    if not not_ready:
        print("  Every model is ready.")
    return 0 if not not_ready else 1


def warm() -> None:
    spec = importlib.util.spec_from_file_location("verify_integrations", os.path.join(ROOT, "scripts", "verify_integrations.py"))
    vi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vi)
    runner = get_runner()
    for m in get_registry().all():
        r = provision.readiness(m)
        if not (r["ready"] and r["weights"] == "first_use"):
            continue
        for task in m.execution.get("tasks", []):
            case = (vi.MOL_CASES.get(task) if m.id in vi.MOLECULAR_ONLY else None) or vi.CASES.get(task)
            if not case:
                continue
            print(f"warming {m.id} ({task}) ...", flush=True)
            res = runner.run(m.id, task, *case)
            print("  ok" if res.ok else f"  failed: {(res.error or {}).get('message')}")
            break


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", action="store_true")
    ap.add_argument("--weights", action="store_true")
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.envs or a.all:
        subprocess.run(["bash", os.path.join(ROOT, "scripts", "setup_envs.sh")], check=False)
    if a.weights or a.all:
        subprocess.run(["bash", os.path.join(ROOT, "scripts", "fetch_weights.sh")], check=False)
    if a.warm or a.all:
        warm()
    return show()


if __name__ == "__main__":
    sys.exit(main())
