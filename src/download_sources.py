"""Download public sources listed in the source register.
Run this during data preparation only. Inference remains offline.
"""
from pathlib import Path
import csv, hashlib, json, time
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
REG = ROOT / "docs" / "SOURCE_REGISTER.csv"

UA = {"User-Agent": "SLM-Defence-Assignment/1.0 (educational data preparation)"}

def main():
    rows = list(csv.DictReader(REG.open(encoding="utf-8")))
    manifest = []
    for row in rows:
        url = row["url"]
        if not url.lower().endswith((".pdf", ".html", ".htm")):
            print(f"Skipping index page: {url}")
            continue
        name = row["source_name"]
        ext = ".pdf" if ".pdf" in url.lower() else ".html"
        stem = "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")
        path = RAW / f"{stem}{ext}"
        try:
            r = requests.get(url, headers=UA, timeout=60)
            r.raise_for_status()
            path.write_bytes(r.content)
            sha = hashlib.sha256(r.content).hexdigest()
            manifest.append({**row, "download_date": time.strftime("%Y-%m-%d"), "local_file": str(path.relative_to(ROOT)), "sha256": sha})
            print(f"Downloaded {name}: {len(r.content):,} bytes")
        except Exception as e:
            print(f"FAILED {url}: {e}")
        time.sleep(1)
    (ROOT / "docs" / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
