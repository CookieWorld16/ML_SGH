from __future__ import annotations
import re
import time
import zlib
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import pdfplumber
import requests
from bs4 import BeautifulSoup
import tqdm as tqdm


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "cache_pdf"
CACHE.mkdir(exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0"}

# Anchor on: 5 judge marks (e.g. 19.0) + style_pts + gate + tail numbers
JUMP_RE = re.compile(
    r"(?P<pre>.*?)\s+"
    r"(?P<j1>\d{1,2}\.[05])\s+(?P<j2>\d{1,2}\.[05])\s+(?P<j3>\d{1,2}\.[05])\s+"
    r"(?P<j4>\d{1,2}\.[05])\s+(?P<j5>\d{1,2}\.[05])\s+"
    r"(?P<style>\d{2}\.\d)\s+"
    r"[©*]?\s*(?:\d{1,2}\s*[→\->/]+\s*)?(?P<gate>\d{1,2})\s+"  # "14", "©15/16", "15 -> 14"
    r"(?P<post>.+)"
)
# Rank and bib may come before the name; KO-format PDFs (Four Hills) mark lucky losers with "*", e.g. "5. *44 KRAFT Stefan AUT"
R1_RE = re.compile(r"^(?:(?P<rank>\d+)\.?\s+(?:\*\s*)?(?P<bib>\d+)\s+)?(?P<name>.+?)\s+(?P<nation>[A-Z]{3})\b")
# An athlete line ends "<NSA> <speed> <distance> <distance points>"; a club/date-of-birth line ends with a year instead
ATHLETE_RE = re.compile(r"\b[A-Z]{3}\s+\d{2,3}\.\d\s+\d{2,3}\.\d\s+-?\d+\.\d$")
MID_RE = re.compile(r"^(?:(?P<rank>\d+)\.\s+)?(?:\*\s*)?(?P<bib>\d+)\s+(?P<total>\d+\.\d+)$")
DOB_RE = re.compile(r"\b\d{1,2}\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s+\d{4}\b")


def get_pdf(raceid: int) -> tuple[Path | None, str | None]:
    pdf_path = CACHE / f"{raceid}.pdf"
    page_url = f"https://www.fis-ski.com/DB/general/results.html?sectorcode=JP&raceid={raceid}"
    if pdf_path.exists():
        return pdf_path, page_url

    try:
        r = requests.get(page_url, headers=HEADERS, timeout=20)
        r.raise_for_status()
    except requests.RequestException as e:
        # FIS blocks scripted downloads on some networks: download the PDF by hand into cache_pdf/
        print(f"[{raceid}] could not reach FIS ({e.__class__.__name__}); skipping")
        return None, None
    soup = BeautifulSoup(r.text, "html.parser")

    candidates = []
    for el in soup.find_all(lambda t: t.get("data-link") or t.get("href")):
        url = el.get("data-link") or el.get("href")
        if ".pdf" not in url.lower():
            continue
        label = " ".join(el.get_text(" ", strip=True).split()).lower()
        full = urljoin(page_url, url)
        if "official results" in label:
            candidates.append((0, full))
        elif "results" in label and not any(
            x in label for x in ("1st round", "qualification", "trial", "start list", "standing")
        ):
            candidates.append((1, full))
        elif re.search(r"RL\.PDF$", full, re.I):
            candidates.append((2, full))

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: x[0])
    pdf_url = candidates[0][1]
    try:
        resp = requests.get(pdf_url, headers=HEADERS, timeout=25)
        resp.raise_for_status()
    except requests.RequestException as e:
        print(f"[{raceid}] could not download PDF ({e.__class__.__name__}); skipping")
        return None, None
    pdf_path.write_bytes(resp.content)
    time.sleep(0.5)
    return pdf_path, pdf_url

def parse_hill(text: str) -> dict:
    def grab(pat):
        m = re.search(pat, text, re.I)
        return float(m.group(1)) if m else None

    w = re.search(r"Wind Factors?.*?(\d+\.\d+)\s*/\s*(\d+\.\d+)", text, re.I)
    return {
        "k_point_m": grab(r"K-Point\s+(\d+(?:\.\d+)?)\s*m"),
        "hs_m": grab(r"Hill Size[^\d\n]*(\d+(?:\.\d+)?)\s*m"),
        "meter_value": grab(r"Meter Value\s+(\d+(?:\.\d+)?)\s*pts/m"),
        "gate_factor": grab(r"Gate Factor\s+(\d+(?:\.\d+)?)\s*pts/m"),
        "wind_head": float(w.group(1)) if w else None,
        "wind_tail": float(w.group(2)) if w else None,
    }


def parse_pdf(pdf_path: Path, raceid: int) -> tuple[dict, list[dict]]:
    jumps, cur, expect_r2 = [], {}, False
    with pdfplumber.open(pdf_path) as pdf:
        hill = parse_hill(pdf.pages[0].extract_text() or "")
        text = "\n".join(p.extract_text() or "" for p in pdf.pages)

    for raw_line in text.splitlines():
        line = raw_line.strip()

        # Handle standalone middle line in 2022-2025 PDFs: "1. 28 272.2"
        mm = MID_RE.match(line)
        if mm and jumps and jumps[-1]["round"] == 1:
            rank = int(mm.group("rank")) if mm.group("rank") else None
            bib, total = int(mm.group("bib")), float(mm.group("total"))
            cur.update({"rank": rank, "bib": bib, "total_pts": total})
            jumps[-1].update({"rank": rank, "bib": bib, "total_pts": total})
            expect_r2 = True
            continue

        m = JUMP_RE.match(line)
        if not m:
            continue
        pre, post = m.group("pre").strip(), m.group("post").strip()

        # A line after a "rank bib total" line is a 2nd-round jump only if it is not a new athlete:
        # jumpers ranked 31-50 have no 2nd round, so the next line is the next athlete's 1st round.
        is_r2 = bool(DOB_RE.search(pre)) or (expect_r2 and not ATHLETE_RE.search(pre))
        if is_r2 and not cur:
            continue  # 2nd-round line whose 1st round was not parsed: never write a row without race/athlete
        if is_r2:
            rnd = 2
            expect_r2 = False
        else:
            am = R1_RE.match(pre)
            if not am:
                continue
            expect_r2 = False
            cur = {
                "raceid": raceid,
                "rank": int(am.group("rank")) if am.group("rank") else None,
                "bib": int(am.group("bib")) if am.group("bib") else None,
                "name": am.group("name").strip(),
                "nation": am.group("nation"),
                "total_pts": None,
            }
            rnd = 1

        pre_nums = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", pre)]
        if len(pre_nums) < 2:
            continue
        speed = pre_nums[-3] if len(pre_nums) >= 3 else None
        dist, dist_pts = pre_nums[-2], pre_nums[-1]

        rm = re.search(r"\b(\d+)\.(?:\s+(\d+\.\d+))?$", post)
        before_rank = post[: rm.start()] if rm else post
        post_nums = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", before_rank)]
        if len(post_nums) == 4:
            gate_pts, wind_ms, wind_pts, round_pts = post_nums
        elif len(post_nums) == 3:
            gate_pts, wind_ms, wind_pts, round_pts = 0.0, *post_nums
        else:
            continue

        total_pts = float(rm.group(2)) if (rm and rm.group(2)) else cur.get("total_pts")
        if rnd == 1 and total_pts is not None:
            cur["total_pts"] = total_pts

        jumps.append({
            **cur,
            "round": rnd,
            "speed_kmh": speed,
            "dist_m": dist,
            "dist_pts": dist_pts,
            "judge_a": float(m.group("j1")),
            "judge_b": float(m.group("j2")),
            "judge_c": float(m.group("j3")),
            "judge_d": float(m.group("j4")),
            "judge_e": float(m.group("j5")),
            "style_pts": float(m.group("style")),
            "gate": int(m.group("gate")),
            "gate_pts": gate_pts,
            "wind_ms": wind_ms,
            "wind_pts": wind_pts,
            "round_pts": round_pts,
            "round_rank": int(rm.group(1)) if rm else None,
            "total_pts": total_pts,
        })
    return hill, jumps


# ------------------------------------------------------------------
# Adding new competitions from hand-downloaded PDFs
# ------------------------------------------------------------------
# FIS blocks scripted access on some networks, so new races can be added by saving
# the official results PDF in cache_pdf/. Name it <raceid>.pdf, where raceid is the
# number after "raceid=" in the FIS results page URL. Any PDF in cache_pdf/ whose
# competition is not yet in races.csv is read here and appended to races.csv,
# results.csv (top 30) and athletes.csv. Races already in races.csv are never changed.
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
DATE_RE = re.compile(r"\b(?:MON|TUE|WED|THU|FRI|SAT|SUN)\s+(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b")
VENUE_RE = re.compile(r"^([A-Z][A-Za-z\-. ']+?(?: \([A-Z]{3}\))?)$")
VENUE_ALIASES = {"Tauplitz-Bad Mitterndorf (AUT)": "Kulm (AUT)"}  # PDF name -> name used in races.csv
NEW_FISCODE_BASE = 9_000_000  # made-up codes for jumpers who are not in athletes.csv yet


def read_header(pdf_path: Path) -> dict:
    """Date, venue and hill type from the first page; raises ValueError if it is not a men's individual result."""
    with pdfplumber.open(pdf_path) as pdf:
        head = (pdf.pages[0].extract_text() or "").splitlines()[:12]
    top = " ".join(head)
    bad = re.search(r"\b(Qualification|QUALIFICATION|Training|TRAINING|Trial Round|Team|TEAM|Women|WOMEN|Ladies|Start List|START LIST|Mixed)\b",
                    " ".join(head[:7]))
    if bad:
        raise ValueError(f"looks like a {bad.group(1)} PDF, not men's individual competition results")
    if "Men" not in top:
        raise ValueError("not a men's competition")
    d = DATE_RE.search(top)
    # the venue is the line right below the "... World Cup Competition SUN 29 NOV 2026" line
    i = next((k for k, line in enumerate(head) if DATE_RE.search(line)), None)
    m = VENUE_RE.match(head[i + 1].strip()) if i is not None and i + 1 < len(head) else None
    venue = m.group(1) if m else None
    hill = re.search(r"\b(Normal|Large|Flying)\b", top)
    if not (d and venue and hill):
        raise ValueError("could not read date / venue / hill type from page 1")
    date = pd.Timestamp(int(d.group(3)), MONTHS.index(d.group(2)) + 1, int(d.group(1)))
    return {"date": date, "venue": venue, "hill": hill.group(1),
            "season": date.year + 1 if date.month >= 7 else date.year}


def birth_years(pdf_path: Path) -> dict:
    """NAME -> birth year, read from the club / date-of-birth line under each athlete."""
    with pdfplumber.open(pdf_path) as pdf:
        lines = [l.strip() for p in pdf.pages for l in (p.extract_text() or "").splitlines()]
    out = {}
    for i, line in enumerate(lines[:-1]):
        m = R1_RE.match(line)
        dob = DOB_RE.search(lines[i + 1])
        if m and m.group("rank") and dob:
            out[m.group("name").strip().upper()] = int(dob.group(0)[-4:])
    return out


def new_fiscode(name: str, taken: set) -> int:
    code = NEW_FISCODE_BASE + zlib.crc32(name.upper().encode()) % 1_000_000
    while code in taken:
        code += 1
    return code


def add_new_races_from_cache() -> int:
    races = pd.read_csv(DATA / "races.csv")
    results = pd.read_csv(DATA / "results.csv")
    athletes = pd.read_csv(DATA / "athletes.csv")
    known = set(races["raceid"])
    venues = set(races["venue"])
    seen = set(zip(pd.to_datetime(races["date"]), races["venue"]))
    by_name = dict(zip(athletes["name"].str.upper(), athletes["fiscode"]))
    added, todo = [], []
    for pdf_path in sorted(CACHE.glob("*.pdf"), key=lambda p: p.name.lower()):
        if pdf_path.stem.isdigit() and int(pdf_path.stem) in known:
            continue
        try:
            todo.append((read_header(pdf_path), pdf_path))
        except Exception as e:
            print(f"[{pdf_path.name}] skipped: {e}")
    for head, pdf_path in sorted(todo, key=lambda t: (t[0]["date"], t[1].name)):  # append in date order
        stem = pdf_path.stem
        v = VENUE_ALIASES.get(head["venue"], head["venue"])
        if v not in venues:  # e.g. "Lake Placid" in the PDF vs "Lake Placid (USA)" in races.csv
            v = next((x for x in venues if x.split(" (")[0] == v.split(" (")[0]), v)
        head["venue"] = v
        if (head["date"], head["venue"]) in seen:
            continue  # same competition already in races.csv (e.g. saved twice under two names)
        if stem.isdigit():
            rid = int(stem)
        else:  # no raceid in the file name: use the date, which is unique for men's individual WC events
            rid = int(head["date"].strftime("%Y%m%d"))
            while rid in known:
                rid += 1
            new_path = CACHE / f"{rid}.pdf"
            pdf_path.rename(new_path)
            print(f"[{pdf_path.name}] no raceid in file name, renamed to {new_path.name}")
            pdf_path = new_path
        _, jumps = parse_pdf(pdf_path, rid)
        top = {}
        for j in jumps:
            if j["round"] == 1 and j["rank"] is not None and j["rank"] <= 30:
                top.setdefault(j["name"].upper(), (j["rank"], j["name"], j["nation"]))
        if len(top) < 25:
            print(f"[{pdf_path.name}] skipped: only {len(top)} ranked jumpers parsed, check the PDF")
            continue
        born = birth_years(pdf_path)
        new_rows = []
        for key, (rank, name, nation) in sorted(top.items(), key=lambda kv: kv[1][0]):
            if key not in by_name:
                code = new_fiscode(name, set(by_name.values()))
                by_name[key] = code
                year = born.get(key)
                if year is None:
                    year = 2000
                    print(f"   warning: no birth year found for {name}, using 2000")
                athletes = pd.concat([athletes, pd.DataFrame([{"fiscode": code, "name": name, "born": year, "nation": nation}])])
                print(f"   new athlete {name} ({nation}) -> fiscode {code}")
            new_rows.append({"raceid": rid, "rank": rank, "fiscode": by_name[key]})
        results = pd.concat([results, pd.DataFrame(new_rows)], ignore_index=True)
        races = pd.concat([races, pd.DataFrame([{**head, "date": head["date"].strftime("%Y-%m-%d"), "raceid": rid}])[races.columns]],
                          ignore_index=True)
        known.add(rid)
        seen.add((head["date"], head["venue"]))
        added.append(rid)
        print(f"[{pdf_path.name}] added race {rid}: {head['date'].date()} {head['venue']} {head['hill']} hill, "
              f"winner {new_rows[0]['fiscode']} ({min(top.values())[1]})")
    if added:
        races.to_csv(DATA / "races.csv", index=False)
        results.to_csv(DATA / "results.csv", index=False)
        athletes.to_csv(DATA / "athletes.csv", index=False)
    print(f"{len(added)} new race(s) added from cache_pdf/")
    return len(added)


if __name__ == "__main__":
    add_new_races_from_cache()
    races = pd.read_csv(DATA / "races.csv")
    all_hills, all_jumps = [], []
    looper = [r for r in races["raceid"]]
    for rid in tqdm.tqdm(looper):
        pdf_path, pdf_url = get_pdf(int(rid))
        if not pdf_path:
            print(f"[{rid}] no PDF found")
            continue
        hill, jumps = parse_pdf(pdf_path, int(rid))
        all_hills.append({"raceid": int(rid), "pdf_url": pdf_url, **hill})
        all_jumps.extend(jumps)
        print(f"[{rid}] K{hill['k_point_m']} HS{hill['hs_m']} -> {len(jumps)} jumps")

    pd.DataFrame(all_hills).to_csv(DATA / "race_details.csv", index=False)
    pd.DataFrame(all_jumps).to_csv(DATA / "jumps_detailed.csv", index=False)