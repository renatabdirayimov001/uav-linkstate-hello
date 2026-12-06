"""Check every DOI in paper/references.bib against Crossref.

Usage (needs internet):  python scripts/check_refs.py
For each entry with a DOI it compares year, volume, issue and pages with the Crossref record
and prints MISMATCH lines; online-first articles (no volume/pages yet in Crossref) are flagged.
Writes results/reference_check.csv.
"""
import csv
import json
import os
import re
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIB = os.path.join(ROOT, "paper", "references.bib")
OUT = os.path.join(ROOT, "results", "reference_check.csv")


def entries(text):
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        typ, key, body = m.groups()
        f = {k.lower(): v.strip() for k, v in re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", body, re.M)}
        yield typ.lower(), key, f


def crossref(doi):
    url = "https://api.crossref.org/works/" + urllib.request.quote(doi)
    req = urllib.request.Request(url, headers={"User-Agent": "reference-check (mailto:r.abdirayimov@tuit.uz)"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["message"]


def norm_pages(p):
    return re.sub(r"[{}\s]", "", p or "").replace("--", "-").replace("–", "-")


def main():
    rows, bad = [], 0
    for typ, key, f in entries(open(BIB, encoding="utf-8").read()):
        doi = f.get("doi")
        if not doi or doi.startswith("10.48550") or doi.startswith("10.5061") or doi.startswith("10.5069"):
            continue
        try:
            m = crossref(doi)
        except Exception as e:  # noqa: BLE001
            print(f"{key:28s} DOI NOT FOUND ({doi}): {e}")
            rows.append(dict(key=key, doi=doi, status="doi not found"))
            bad += 1
            continue
        issued = (m.get("published-print") or m.get("published-online") or m.get("issued"))["date-parts"][0][0]
        cr = dict(year=str(issued), volume=m.get("volume", ""), number=m.get("issue", ""),
                  pages=norm_pages(m.get("page", "") or m.get("article-number", "")),
                  title=(m.get("title") or [""])[0], journal=(m.get("container-title") or [""])[0])
        mine = dict(year=f.get("year", ""), volume=f.get("volume", ""), number=f.get("number", ""),
                    pages=norm_pages(f.get("pages", "")))
        diffs = [k for k in ("year", "volume", "number", "pages") if cr[k] and mine[k] and cr[k] != mine[k]]
        status = "ok"
        if not cr["volume"] and not cr["pages"]:
            status = "online first (no volume/pages in Crossref)"
        if diffs:
            status = "MISMATCH " + ", ".join(f"{k}: bib {mine[k]} / crossref {cr[k]}" for k in diffs)
            bad += 1
        print(f"{key:28s} {status}")
        rows.append(dict(key=key, doi=doi, status=status, crossref_title=cr["title"],
                         crossref_journal=cr["journal"], **{f"crossref_{k}": cr[k] for k in ("year", "volume", "number", "pages")}))
        time.sleep(0.2)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{bad} problem(s); details in {OUT}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
