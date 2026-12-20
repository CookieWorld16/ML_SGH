"""
Add new men's individual World Cup competitions of the current season to
data/races.csv, data/results.csv and data/athletes.csv, straight from the
FIS results database.

Run:   python3 -m pip install --user requests beautifulsoup4   (once)
       python3 update_data.py

Safe to run as often as you like: competitions already in races.csv are
skipped. Waits 2 seconds between pages to be polite to the FIS server.
"""

import csv
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

SEASON = 2027                     # FIS season code (2026/27)
DATA = Path(__file__).resolve().parent / "data"
BASE = "https://www.fis-ski.com"
CAL = BASE + ("/DB/ski-jumping/calendar-results.html?eventselection=results"
              "&seasoncode={s}&categorycode=WC&gendercode=M&sectorcode=JP")
EVENT = BASE + "/DB/general/event-details.html?sectorcode=JP&eventid={e}&seasoncode={s}"
RESULT = BASE + "/DB/general/results.html?sectorcode=JP&raceid={r}"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                         "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def get(url):
    for attempt in range(4):
        time.sleep(2)
        r = requests.get(url, headers=HEADERS, timeout=30)
        if r.status_code == 200:
            return BeautifulSoup(r.text, "html.parser")
        print(f"  HTTP {r.status_code} for {url}, waiting...")
        time.sleep(15 * (attempt + 1))
    raise SystemExit("FIS is refusing requests right now. Try again later or on another network.")


def read_csv(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def append_csv(name, rows, fields):
    with open(DATA / name, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writerows(rows)


def new_races():
    known = {r["raceid"] for r in read_csv("races.csv")}
    cal = get(CAL.format(s=SEASON))
    event_ids = []
    for a in cal.select('a[href*="eventid="]'):
        e = re.search(r"eventid=(\d+)", a["href"]).group(1)
        if e not in event_ids:
            event_ids.append(e)
    found = []
    for e in event_ids:
        page = get(EVENT.format(e=e, s=SEASON))
        header = page.select_one(".event-header__name")
        venue = header.get_text("\n", strip=True).split("\n")[0] if header else "?"
        seen = set()
        for a in page.select('a[href*="raceid="]'):
            rid = re.search(r"raceid=(\d+)", a["href"]).group(1)
            if rid in seen:
                continue
            seen.add(rid)
            row = a if "table-row" in (a.get("class") or []) else a.find_parent("div")
            text = " ".join(row.get_text(" ").split())
            if not re.search(r"\bWC M\b", text) or re.search(r"Qualification|Team|Super|Mixed|Training|Trial", text, re.I):
                continue
            hill = re.search(r"Individual (Normal|Large|Flying) Hill", text)
            day = re.search(r"(\d{2}) ([A-Z][a-z]{2})", text)
            if not hill or not day or rid in known:
                continue
            month = MONTHS[day.group(2)]
            year = SEASON - 1 if month >= 7 else SEASON
            found.append({"raceid": rid, "season": SEASON, "date": f"{year}-{month:02d}-{day.group(1)}",
                          "venue": venue, "hill": hill.group(1)})
    return found


def race_results(rid):
    page = get(RESULT.format(r=rid))
    rows = []
    for a in page.select("#events-info-results a.table-row"):
        cells = [d.get_text(" ", strip=True) for d in a.select(".g-row.justify-sb > div")]
        if len(cells) < 5 or not cells[0].isdigit():
            continue
        fis, name, born = cells[2], cells[3], cells[4]
        if not fis.isdigit():                      # page without a bib column
            fis, name, born = cells[1], cells[2], cells[3]
        nation = a.select_one(".country__name-short")
        rows.append({"rank": int(cells[0]), "fiscode": fis, "name": name, "born": born,
                     "nation": nation.get_text(strip=True) if nation else ""})
    return rows


def main():
    races = new_races()
    if not races:
        print("No new competitions with results yet.")
        return
    athletes = {a["fiscode"] for a in read_csv("athletes.csv")}
    for race in sorted(races, key=lambda r: r["date"]):
        rows = race_results(race["raceid"])
        if not rows:
            print(f"  {race['date']} {race['venue']}: no results published yet, skipped")
            continue
        top30 = [r for r in rows if r["rank"] <= 30]
        append_csv("races.csv", [race], ["raceid", "season", "date", "venue", "hill"])
        append_csv("results.csv", [{"raceid": race["raceid"], "rank": r["rank"], "fiscode": r["fiscode"]}
                                   for r in top30], ["raceid", "rank", "fiscode"])
        new_ath = [r for r in top30 if r["fiscode"] not in athletes]
        append_csv("athletes.csv", [{k: r[k] for k in ["fiscode", "name", "born", "nation"]} for r in new_ath],
                   ["fiscode", "name", "born", "nation"])
        athletes |= {r["fiscode"] for r in new_ath}
        winner = top30[0]["name"] if top30 else "?"
        print(f"Added {race['date']} {race['venue']} ({race['hill']} hill): {len(top30)} scorers, winner {winner}")
    print("Done. Now run: python3 engelberg_forecast.py")


if __name__ == "__main__":
    main()
