"""Download the real source documents listed in data/manifests/sources.csv into data/raw/.

Usage:  python scripts/fetch_data.py --core     (only the 3 essential files: quickest start)
        python scripts/fetch_data.py            (everything; skips files that already exist)
        python scripts/fetch_data.py --force    (re-download everything)

Writes data/manifests/download_log.csv with status, size, SHA-256 and download date.
Rows whose url is MANUAL (or empty) are skipped: download those by hand.
"""
import argparse, csv, hashlib, sys, time
from datetime import date
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifests" / "sources.csv"
LOG = ROOT / "data" / "manifests" / "download_log.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; claims-agent-research/1.0)"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--core", action="store_true", help="download only rows marked core=yes")
    args = ap.parse_args()
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    if args.core:
        rows = [r for r in rows if r.get("core") == "yes"]
    log = []
    for r in rows:
        url = (r.get("url") or "").strip()
        dest = ROOT / "data" / "raw" / r["folder"] / r["filename"]
        status, size, sha = "", 0, ""
        if not url or url.upper() == "MANUAL":
            status = "manual: download by hand"
        elif dest.exists() and not args.force:
            status = "skipped (exists)"; size = dest.stat().st_size
            sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        else:
            try:
                resp = requests.get(url, headers=HEADERS, timeout=60)
                resp.raise_for_status()
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(resp.content)
                size, sha, status = len(resp.content), hashlib.sha256(resp.content).hexdigest(), "ok"
            except Exception as e:
                status = f"FAILED: {e}"
            time.sleep(1)  # be polite to servers
        print(f"[{status[:40]:40}] {r['id']}")
        log.append({"id": r["id"], "path": str(dest.relative_to(ROOT)), "status": status,
                    "bytes": size, "sha256": sha, "downloaded_on": date.today().isoformat()})
    with LOG.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys())); w.writeheader(); w.writerows(log)
    bad = [l for l in log if l["status"].startswith(("FAILED", "manual"))]
    print(f"\nDone. {len(log)-len(bad)} ok/skipped, {len(bad)} need attention. See {LOG.relative_to(ROOT)}")
    return 1 if any(l["status"].startswith("FAILED") for l in log) else 0

if __name__ == "__main__":
    sys.exit(main())
