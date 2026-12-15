"""Download the Chu & Beasley MKP instances from OR-Library into data/mkp/.

    python scripts/download_mkp.py              # mknapcb1-3 (m=5; n=100, 250, 500) + mkcbres
    python scripts/download_mkp.py --files 1 2 3 4
    python scripts/download_mkp.py --synthetic  # offline: CB-like random files for TESTING only

If the download fails (proxy, site down), open
https://people.brunel.ac.uk/~mastjjb/jeb/orlib/mknapinfo.html in a browser,
save the files manually into data/mkp/ with the names mknapcb1.txt etc.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sos.problems.mkp import generate_cb_like, write_orlib  # noqa: E402

BASE = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/"
DATA = Path(__file__).resolve().parents[1] / "data" / "mkp"


def fetch(name: str) -> bool:
    target = DATA / name
    if target.exists() and target.stat().st_size > 0:
        print(f"  exists: {target.name}")
        return True
    try:
        with urllib.request.urlopen(BASE + name, timeout=60) as r:
            target.write_bytes(r.read())
        print(f"  downloaded: {name} ({target.stat().st_size // 1024} KB)")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED: {name}: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if a.synthetic:
        rng = np.random.default_rng(12345)
        for k, n in zip([1, 2, 3], [100, 250, 500]):
            insts = [generate_cb_like(n, 5, (0.25, 0.5, 0.75)[i // 10], rng) for i in range(30)]
            write_orlib(insts, DATA / f"synthcb{k}.txt")
            print(f"  wrote synthcb{k}.txt (n={n}, m=5, 30 instances) - FOR TESTING ONLY")
        return
    ok = all(fetch(f"mknapcb{i}.txt") for i in a.files)
    # best-known values + LP bounds published with the instances (name per OR-Library page)
    if not fetch("mkcbres.txt"):
        print("  (mkcbres is optional: we compute our own references with scripts/mkp_reference.py)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
