"""Download a season of MLB or Triple-A pitch data as monthly CSVs.

    python -m etl.pull_statcast --level mlb --season 2025
    python -m etl.pull_statcast --level aaa --season 2025
    python -m etl.pull_statcast --level a --season 2025     (Single-A: Florida State League only)
    python -m etl.pull_statcast --level afl --season 2026   (Arizona Fall League)

MLB comes from Baseball Savant through pybaseball (pip install pybaseball),
pulled a week at a time because Savant caps one search at 25,000 rows.

Triple-A and Single-A come from Baseball Savant's Minor League Statcast
Search (2021 on, same columns as the MLB search, no bat tracking), pulled 3
days at a time. Single-A is the Florida State League only, the one Single-A
league with pitch tracking; other leagues' rows are dropped.

The Arizona Fall League is not in Savant's minors search, so it comes from
the MLB Stats API game feeds (statsapi.mlb.com, the same feeds Gameday and
Savant are built on). All six AFL parks have Statcast from 2025 on; games
whose feed has no pitch tracking are skipped. One game at a time, September
to November, flattened to the Stats API column names statcast_to_trackman.py
already reads.

Files land in data/statcast/<level>/<season>_<month>.csv. Months already on
disk are skipped, except the current month, which is always refreshed.
Then convert:

    python -m etl.statcast_to_trackman data/statcast/mlb/2025_*.csv -o data/mlb_2025_trackman.csv --level MLB
    python -m etl.statcast_to_trackman data/statcast/aaa/2025_*.csv -o data/aaa_2025_trackman.csv --level AAA
    python -m etl.statcast_to_trackman data/statcast/a/2025_*.csv -o data/fsl_2025_trackman.csv --level A
    python -m etl.statcast_to_trackman data/statcast/afl/2026_*.csv -o data/afl_2026_trackman.csv --level AFL
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

import config

MINORS_URL = "https://baseballsavant.mlb.com/statcast-search-minors/csv"
MINORS_LEVEL = {"aaa": "AAA", "a": "A"}          # Savant's hfLevel codes
FSL_TEAMS = {"BRD", "CLR", "DBT", "DUN", "FTM", "JUP", "LAK", "PMB", "SLU", "TAM"}
MONTHS = range(3, 11)   # March - October
AFL_MONTHS = range(9, 12)   # the Fall League runs late September to mid November
STATSAPI = "https://statsapi.mlb.com/api"


def out_dir(level: str) -> Path:
    d = config.PROJECT_DIR / "data" / "statcast" / level
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_current(season: int, month: int) -> bool:
    today = dt.date.today()
    return today.year == season and today.month == month


def pull_mlb_month(season: int, month: int, path: Path) -> None:
    from pybaseball import cache, statcast   # imported here so AAA works without it
    cache.enable()
    start = dt.date(season, month, 1)
    end = (start + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1)
    end = min(end, dt.date.today())
    if start > end:
        return
    parts, day = [], start
    while day <= end:
        stop = min(day + dt.timedelta(days=6), end)
        print(f"  MLB {day} to {stop}")
        parts.append(statcast(start_dt=day.isoformat(), end_dt=stop.isoformat(), verbose=False))
        day = stop + dt.timedelta(days=1)
    df = pd.concat([p for p in parts if p is not None and len(p)], ignore_index=True)
    if len(df):
        df.to_csv(path, index=False)
        print(f"  wrote {path.name}: {len(df):,} pitches")


def minors_window(level: str, season: int, start: dt.date, stop: dt.date) -> pd.DataFrame:
    q = {"all": "true", "type": "details", "player_type": "pitcher", "minors": "true",
         "hfSea": f"{season}|", "hfLevel": f"{MINORS_LEVEL[level]}|",
         "game_date_gt": start.isoformat(), "game_date_lt": stop.isoformat()}
    url = MINORS_URL + "?" + urllib.parse.urlencode(q)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read().decode("utf-8-sig")
            break
        except Exception as e:
            if attempt == 3:
                raise
            print(f"    retry ({e})")
            time.sleep(10 * (attempt + 1))
    if not body.strip() or body.lstrip().startswith("<"):
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(body), low_memory=False)


def pull_minors_month(level: str, season: int, month: int, path: Path) -> None:
    start = dt.date(season, month, 1)
    end = min((start + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1), dt.date.today())
    parts, day = [], start
    while day <= end:
        stop = min(day + dt.timedelta(days=2), end)
        print(f"  {level.upper()} {day} to {stop}")
        parts.append(minors_window(level, season, day, stop))
        day = stop + dt.timedelta(days=1)
    parts = [p for p in parts if len(p)]
    if not parts:
        print(f"  {season}-{month:02d}: no games")
        return
    df = pd.concat(parts, ignore_index=True)
    # Savant's minors CSV has no league column. Its Single-A is the Florida
    # State League (the only Single-A league with tracking); keep FSL teams
    # only, in case others ever appear.
    if level == "a":
        df = df[df["home_team"].isin(FSL_TEAMS)]
    df.to_csv(path, index=False)
    print(f"  wrote {path.name}: {len(df):,} pitches")


# ---------------------------------------------------------------------------
# Arizona Fall League (MLB Stats API)
# ---------------------------------------------------------------------------
def get_json(url: str) -> dict:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception as e:
            if attempt == 3:
                raise
            print(f"    retry ({e})")
            time.sleep(5 * (attempt + 1))


_afl_ids: dict = {}


def afl_ids(season: int) -> tuple[int, int]:
    """(sportId, leagueId) of the Arizona Fall League, looked up by name.

    It sits under the Stats API's "Winter Leagues" sport (id 17); the other
    sports are searched too in case that ever moves.
    """
    if season in _afl_ids:
        return _afl_ids[season]
    sports = [17] + [s["id"] for s in get_json(f"{STATSAPI}/v1/sports").get("sports", []) if s["id"] != 17]
    for sid in sports:
        for lg in get_json(f"{STATSAPI}/v1/league?sportId={sid}&season={season}").get("leagues", []):
            if "arizona fall" in lg.get("name", "").lower():
                _afl_ids[season] = (sid, lg["id"])
                print(f"  Arizona Fall League: sportId {sid}, leagueId {lg['id']}")
                return _afl_ids[season]
    raise RuntimeError(f"No Arizona Fall League found in the Stats API for {season}")


def flip_name(name: str | None) -> str | None:
    """'Luis Robert Jr.' -> 'Robert Jr., Luis' (statcast_to_trackman's last_first)."""
    if not name or "," in name or " " not in name.strip():
        return name
    first, rest = name.strip().split(" ", 1)
    return f"{rest}, {first}"


def release_point(c: dict, ext: float | None) -> tuple[float | None, float | None]:
    """Release x / z (ft) from the 9-parameter fit, at y = 60.5 - extension.

    The Stats API's x0 / z0 are at y = 50 ft; Savant's release_pos_x / z are
    at release, so the fit is run back to there.
    """
    try:
        y0 = c.get("y0") or 50.0
        vy0, ay = c["vY0"], c["aY"]
        y = 60.5 - (ext if ext is not None else 6.0)
        t = (-vy0 - math.sqrt(vy0 ** 2 - 2 * ay * (y0 - y))) / ay
        return (c["x0"] + c["vX0"] * t + 0.5 * c["aX"] * t * t,
                c["z0"] + c["vZ0"] * t + 0.5 * c["aZ"] * t * t)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None, None


def afl_game_rows(feed: dict) -> list[dict]:
    """One row per pitch of a Stats API live feed, in Stats API flat-file
    columns: count AFTER the pitch, runners AFTER the PA, `type` = call code."""
    gd, plays = feed["gameData"], feed["liveData"]["plays"]["allPlays"]
    team = {k: gd["teams"][k].get("abbreviation") or gd["teams"][k].get("teamCode") or gd["teams"][k]["name"]
            for k in ("home", "away")}
    score = {"away": 0, "home": 0}
    rows, half, outs_before = [], None, 0
    for play in plays:
        ab, res, m = play["about"], play.get("result", {}), play["matchup"]
        top = ab.get("isTopInning", ab.get("halfInning") == "top")
        if (ab["inning"], top) != half:
            half, outs_before = (ab["inning"], top), 0
        side = "away" if top else "home"
        post = {"away": res.get("awayScore", score["away"]), "home": res.get("homeScore", score["home"])}
        common = {
            "game_pk": gd["game"]["pk"], "game_date": gd["datetime"]["officialDate"],
            "game_type": gd["game"]["type"], "league_name": "Arizona Fall League",
            "home_team": team["home"], "away_team": team["away"],
            "inning": ab["inning"], "inning_topbot": "Top" if top else "Bot",
            "at_bat_number": ab["atBatIndex"] + 1, "outs_when_up": outs_before,
            "pitcher": m["pitcher"]["id"], "player_name": m["pitcher"].get("fullName"),
            "batter": m["batter"]["id"], "batter_name": flip_name(m["batter"].get("fullName")),
            "p_throws": m.get("pitchHand", {}).get("code"), "stand": m.get("batSide", {}).get("code"),
            "des": res.get("description"),
            "on_1b": m.get("postOnFirst", {}).get("id"), "on_2b": m.get("postOnSecond", {}).get("id"),
            "on_3b": m.get("postOnThird", {}).get("id"),
            "bat_score": score[side], "post_bat_score": post[side],
        }
        for e in play.get("playEvents", []):
            if not e.get("isPitch"):
                continue
            det, cnt = e.get("details", {}), e.get("count", {})
            p = e.get("pitchData") or {}
            c, br, h = p.get("coordinates") or {}, p.get("breaks") or {}, e.get("hitData") or {}
            ext = p.get("extension")
            rel_x, rel_z = release_point(c, ext)
            rows.append({**common,
                "pitch_number": e.get("pitchNumber"),
                "type": (det.get("call") or {}).get("code") or det.get("code"),
                "pitch_type": (det.get("type") or {}).get("code"),
                "balls": cnt.get("balls"), "strikes": cnt.get("strikes"),
                "release_speed": p.get("startSpeed"), "release_extension": ext,
                "release_spin_rate": br.get("spinRate"), "spin_axis": br.get("spinDirection"),
                "release_pos_x": rel_x, "release_pos_z": rel_z,
                "vx0": c.get("vX0"), "vy0": c.get("vY0"), "vz0": c.get("vZ0"),
                "ax": c.get("aX"), "ay": c.get("aY"), "az": c.get("aZ"),
                "plate_x": c.get("pX"), "plate_z": c.get("pZ"),
                "sz_top": p.get("strikeZoneTop"), "sz_bot": p.get("strikeZoneBottom"),
                "launch_speed": h.get("launchSpeed"), "launch_angle": h.get("launchAngle"),
                "hit_distance_sc": h.get("totalDistance"), "bb_type": h.get("trajectory"),
                "hc_x": (h.get("coordinates") or {}).get("coordX"),
                "hc_y": (h.get("coordinates") or {}).get("coordY"),
            })
        score = post
        outs_before = play.get("count", {}).get("outs", outs_before)
    return rows


def pull_afl_month(season: int, month: int, path: Path) -> None:
    sport, league = afl_ids(season)
    start = dt.date(season, month, 1)
    end = min((start + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1), dt.date.today())
    if start > end:
        return
    sched = get_json(f"{STATSAPI}/v1/schedule?sportId={sport}&leagueId={league}"
                     f"&startDate={start}&endDate={end}")
    games = [g for d in sched.get("dates", []) for g in d.get("games", [])
             if g.get("status", {}).get("abstractGameState") == "Final"
             and g.get("gameType") not in ("A", "E", "S")]      # no Fall Stars Game / exhibitions
    if not games:
        print(f"  {season}-{month:02d}: no games")
        return
    rows, untracked = [], 0
    for g in sorted({g["gamePk"]: g for g in games}.values(), key=lambda g: g["gamePk"]):
        game = afl_game_rows(get_json(f"{STATSAPI}/v1.1/game/{g['gamePk']}/feed/live"))
        tracked = sum(r["vy0"] is not None for r in game)
        if not game or tracked < 0.5 * len(game):
            untracked += 1
            continue
        rows += game
        time.sleep(0.3)
    print(f"  AFL {start:%Y-%m}: {len(games)} games, {untracked} without pitch tracking skipped")
    if rows:
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  wrote {path.name}: {len(rows):,} pitches")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--level", choices=["mlb", "aaa", "a", "afl"], required=True)
    ap.add_argument("--season", type=int, required=True)
    a = ap.parse_args(argv)
    folder = out_dir(a.level)
    for m in (AFL_MONTHS if a.level == "afl" else MONTHS):
        path = folder / f"{a.season}_{m:02d}.csv"
        if path.exists() and path.stat().st_size > 0 and not is_current(a.season, m):
            continue
        if a.level == "mlb":
            pull_mlb_month(a.season, m, path)
        elif a.level == "afl":
            pull_afl_month(a.season, m, path)
        else:
            pull_minors_month(a.level, a.season, m, path)


if __name__ == "__main__":
    main()
