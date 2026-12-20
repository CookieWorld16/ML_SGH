"""
Download full results (every jumper who started, ranks 1 to 50) for every
competition in data/races.csv from the FIS results database, and save them
to data/results_full.csv.

Run once:   python3 -m pip install --user requests beautifulsoup4
            python3 get_full_results.py

It waits 2 seconds between pages to be polite to the FIS server, so it takes
about 5 minutes for ~130 competitions. If it is interrupted, run it again:
competitions already downloaded are skipped.
"""

import csv
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

DATA = Path(__file__).resolve().parent / "data"
OUT = DATA / "results_full.csv"
URL = "https://www.fis-ski.com/DB/general/results.html?sectorcode=JP&raceid={}"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                         "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}


def parse(html):
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for a in soup.select("#events-info-results a.table-row"):
        cells = [d.get_text(" ", strip=True) for d in a.select(".g-row.justify-sb > div")]
        if len(cells) < 6:
            continue
        rank, bib, fiscode = cells[0], cells[1], cells[2]
        if not fiscode.isdigit():       # some pages have no bib column
            fiscode = cells[1]
        rows.append({"rank": rank, "fiscode": fiscode})
    return rows


def main():
    races = list(csv.DictReader(open(DATA / "races.csv")))
    done = set()
    if OUT.exists():
        done = {r["raceid"] for r in csv.DictReader(open(OUT))}
    new_file = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["raceid", "rank", "fiscode"])
        if new_file:
            w.writeheader()
        for i, race in enumerate(races, 1):
            rid = race["raceid"]
            if rid in done:
                continue
            for attempt in range(4):
                r = requests.get(URL.format(rid), headers=HEADERS, timeout=30)
                if r.status_code == 200:
                    break
                print(f"  {rid}: HTTP {r.status_code}, waiting...")
                time.sleep(15 * (attempt + 1))
            else:
                print(f"  {rid}: giving up (FIS is blocking requests, try again later)")
                return
            rows = parse(r.text)
            for row in rows:
                w.writerow({"raceid": rid, **row})
            f.flush()
            print(f"{i}/{len(races)}  {race['date']}  {race['venue']:30s} {len(rows)} jumpers")
            time.sleep(2)
    print("Done:", OUT)


if __name__ == "__main__":
    main()
