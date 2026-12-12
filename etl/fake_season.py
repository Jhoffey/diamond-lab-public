"""Write a made-up TrackMan season CSV, for tests and demos.

    python -m etl.fake_season --out data/fake_2025.csv --games 400

Real TrackMan data can't go in git, so the tests, the Ask-the-data eval
and the model's smoke tests run on this instead. It is a toy simulation,
not a baseball model: teams in a few conferences play nine-inning games,
pitch by pitch, and better stuff really does get more whiffs, so a model
trained on it has some signal to find. Every column the loader reads is
filled in the same format TrackMan uses.
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CONFERENCES = {
    "Southeastern Conference": ["LSU_TIG", "VAN_COM", "ARK_RAZ", "TEN_VOL"],
    "Atlantic Coast Conference": ["WAK_DEA", "CLE_TIG", "FLA_SEM", "NCS_WOL"],
    "Big 12 Conference": ["TCU_HOR", "TEX_TEC", "OKL_STA", "ARI_WIL"],
}

# name: (group, velo offset from FB, IVB, HB for a RHP)
PITCH_SHAPES = {
    "Fastball": ("Fastball", 0.0, 16.0, 8.0),
    "Sinker": ("Fastball", -1.0, 8.0, 15.0),
    "Slider": ("Breaking", -8.0, 2.0, -5.0),
    "Sweeper": ("Breaking", -11.0, 0.0, -14.0),
    "Curveball": ("Breaking", -14.0, -10.0, -7.0),
    "Cutter": ("Breaking", -4.0, 9.0, -2.0),
    "ChangeUp": ("Offspeed", -8.0, 7.0, 13.0),
    "Splitter": ("Offspeed", -7.0, 3.0, 8.0),
}
FIRST = ["Jake", "Luke", "Cole", "Ty", "Max", "Owen", "Reid", "Gus", "Nate", "Drew", "Sam", "Wes"]
LAST = ["Smith", "Baker", "Ortiz", "Nguyen", "Hall", "Price", "Reyes", "Long", "Cruz", "Fox",
        "Hayes", "Kim", "Lopez", "Ward", "Bell", "Diaz", "Stone", "Webb", "Moss", "Pena"]


def _make_players(rng: np.random.Generator):
    teams, pid = {}, 1000
    for conf, codes in CONFERENCES.items():
        for code in codes:
            pitchers = []
            for k in range(11):
                pid += 1
                throws = "Left" if rng.random() < 0.3 else "Right"
                fb = rng.normal(90.5, 2.5)
                kinds = ["Fastball" if rng.random() < 0.75 else "Sinker"]
                kinds += list(rng.choice(["Slider", "Sweeper", "Curveball", "Cutter"],
                                         size=int(rng.integers(1, 3)), replace=False))
                kinds.append("ChangeUp" if rng.random() < 0.8 else "Splitter")
                usage = rng.dirichlet(np.ones(len(kinds)) * 2.0)
                usage[0] += 0.4
                usage /= usage.sum()
                shape = {}
                for name in kinds:
                    grp, dv, ivb, hb = PITCH_SHAPES[name]
                    shape[name] = dict(
                        group=grp, velo=fb + dv + rng.normal(0, 1),
                        ivb=ivb + rng.normal(0, 2.5), hb=hb + rng.normal(0, 2.5),
                        spin=rng.normal(2300 if grp != "Offspeed" else 1700, 180),
                        quality=rng.normal(0, 1),
                    )
                pitchers.append(dict(
                    id=str(pid), name=f"{rng.choice(LAST)}, {rng.choice(FIRST)}", throws=throws,
                    kinds=kinds, usage=usage, shape=shape, starter=k < 4,
                    command=rng.normal(0, 1), rel_h=rng.normal(5.8, 0.3),
                    rel_s=rng.normal(2.0, 0.4) * (-1 if throws == "Left" else 1),
                    ext=rng.normal(6.0, 0.35),
                ))
            hitters = []
            for _ in range(13):
                pid += 1
                side = rng.choice(["Right", "Left"], p=[0.6, 0.4])
                hitters.append(dict(
                    id=str(pid), name=f"{rng.choice(LAST)}, {rng.choice(FIRST)}", side=side,
                    contact=rng.normal(0, 1), discipline=rng.normal(0, 1), power=rng.normal(0, 1),
                ))
            teams[code] = dict(conf=conf, pitchers=pitchers, hitters=hitters)
    return teams


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _pitch(rng, p, h, balls, strikes):
    """Pick a pitch, a location and an outcome. Returns a dict of columns."""
    usage = p["usage"].copy()
    if balls > strikes:            # behind in the count: more fastballs
        usage[0] *= 1.6
    if strikes == 2:               # two strikes: more breaking/offspeed
        usage[1:] *= 1.4
    usage /= usage.sum()
    kind = p["kinds"][rng.choice(len(usage), p=usage)]
    s = p["shape"][kind]
    lefty = -1 if p["throws"] == "Left" else 1
    velo = s["velo"] + rng.normal(0, 0.8)
    ivb = s["ivb"] + rng.normal(0, 1.5)
    hb = (s["hb"] + rng.normal(0, 1.5)) * lefty
    spread = 0.75 - 0.08 * p["command"]
    height = rng.normal(2.5 if s["group"] == "Fastball" else 2.1, spread)
    side = rng.normal(0, spread * 1.05)
    in_zone = abs(side) <= 0.83 and 1.5 <= height <= 3.5
    # "Stuff": mostly from what TrackMan can see (so a model can learn it),
    # plus a little pitcher-specific noise it can't.
    fb_velo = p["shape"][p["kinds"][0]]["velo"]
    if s["group"] == "Fastball":
        visible = 0.30 * (velo - 90) + 0.12 * (ivb - 14) * (kind == "Fastball")
    elif s["group"] == "Breaking":
        visible = 0.12 * (abs(hb) - 6) + 0.06 * abs(ivb) + 0.10 * (velo - 82)
    else:
        visible = 0.25 * (fb_velo - velo - 7) + 0.08 * (abs(hb) - 10)
    quality = visible + 0.3 * s["quality"]

    swing_p = _sigmoid((1.1 if in_zone else -0.9) + 0.35 * strikes - 0.3 * h["discipline"] * (0 if in_zone else 1))
    row = dict(TaggedPitchType=kind, AutoPitchType=kind, RelSpeed=velo, InducedVertBreak=ivb,
               HorzBreak=hb, SpinRate=s["spin"] + rng.normal(0, 60), SpinAxis=rng.uniform(150, 250),
               RelHeight=p["rel_h"] + rng.normal(0, 0.08), RelSide=p["rel_s"] + rng.normal(0, 0.08),
               Extension=p["ext"] + rng.normal(0, 0.1), VertApprAngle=-4.5 - 0.6 * (2.5 - height) + rng.normal(0, 0.3),
               PlateLocHeight=height, PlateLocSide=side, PitchCall=None, KorBB="Undefined",
               PlayResult="Undefined", TaggedHitType="Undefined", OutsOnPlay=0, RunsScored=0,
               ExitSpeed=None, Angle=None, Distance=None)
    if rng.random() < 0.004:
        row["PitchCall"] = "HitByPitch"
        return row
    if rng.random() < swing_p:
        whiff_p = _sigmoid(-1.5 + 0.45 * quality - 0.45 * h["contact"] + (0.5 if not in_zone else 0))
        if rng.random() < whiff_p:
            row["PitchCall"] = "StrikeSwinging"
        elif rng.random() < 0.45:
            row["PitchCall"] = "FoulBall"
        else:
            row["PitchCall"] = "InPlay"
            ev = rng.normal(86 + 4 * h["power"] - 1.5 * quality - (4 if not in_zone else 0), 9)
            la = rng.normal(12, 25)
            row.update(ExitSpeed=ev, Angle=la, Distance=max(0.0, ev * 3.4 * np.cos(np.radians(la)) * (la > 0)))
            row["TaggedHitType"] = ("GroundBall" if la < 10 else "LineDrive" if la < 25
                                    else "FlyBall" if la < 50 else "Popup")
            hit_p = _sigmoid(-1.0 + 0.07 * (ev - 85) + (0.9 if row["TaggedHitType"] == "LineDrive" else 0))
            if rng.random() < hit_p:
                if ev > 98 and 22 < la < 38 and rng.random() < 0.55:
                    row["PlayResult"] = "HomeRun"
                    row["RunsScored"] = 1 + int(rng.integers(0, 3))
                else:
                    row["PlayResult"] = rng.choice(["Single", "Double", "Triple"], p=[0.72, 0.24, 0.04])
                    row["RunsScored"] = int(rng.random() < 0.25)
            else:
                row["PlayResult"] = "Out"
                row["OutsOnPlay"] = 1
    else:
        strike_p = 0.88 if in_zone else 0.06
        row["PitchCall"] = "StrikeCalled" if rng.random() < strike_p else "BallCalled"
    return row


def make_season(season: int = 2025, n_games: int = 300, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = _make_players(rng)
    codes = list(teams)
    start = date(season, 2, 14)
    rows = []
    for gi in range(n_games):
        home, away = rng.choice(codes, size=2, replace=False)
        same_conf = teams[home]["conf"] == teams[away]["conf"]
        if not same_conf and rng.random() < 0.6:   # conference games dominate
            away = rng.choice([c for c in codes if teams[c]["conf"] == teams[home]["conf"] and c != home])
        day = start + timedelta(days=int(gi * 100 / n_games))
        guid = f"{season}{gi:05d}-G"
        league = teams[home]["conf"]
        pitch_no = 0
        staff = {}
        for code in (home, away):
            sps = [p for p in teams[code]["pitchers"] if p["starter"]]
            staff[code] = dict(current=sps[gi % len(sps)], count=0,
                               pen=[p for p in teams[code]["pitchers"] if not p["starter"]])
        lineup_pos = {home: 0, away: 0}
        for inning in range(1, 10):
            for half, bat_team, fld_team in (("Top", away, home), ("Bottom", home, away)):
                outs = 0
                while outs < 3:
                    st = staff[fld_team]
                    if st["count"] > (85 if st["current"]["starter"] else 25):
                        st["current"] = st["pen"][int(rng.integers(len(st["pen"])))]
                        st["count"] = 0
                    p = st["current"]
                    hitters = teams[bat_team]["hitters"][:9]
                    h = hitters[lineup_pos[bat_team] % 9]
                    lineup_pos[bat_team] += 1
                    balls = strikes = 0
                    pofpa = 0
                    while True:
                        pitch_no += 1
                        pofpa += 1
                        st["count"] += 1
                        r = _pitch(rng, p, h, balls, strikes)
                        r.update(PitchUID=f"{guid}-{pitch_no:04d}", GameUID=guid, Date=day.isoformat(),
                                 HomeTeam=home, AwayTeam=away, Stadium=f"{home} Field", Level="D1",
                                 League=league, PitcherId=p["id"], Pitcher=p["name"], BatterId=h["id"],
                                 Batter=h["name"], PitcherTeam=fld_team, BatterTeam=bat_team,
                                 PitcherThrows=p["throws"], BatterSide=h["side"], PitchNo=pitch_no,
                                 PitchofPA=pofpa, Inning=inning, **{"Top/Bottom": half}, Outs=outs,
                                 Balls=balls, Strikes=strikes)
                        call = r["PitchCall"]
                        done = False
                        if call == "BallCalled":
                            balls += 1
                            if balls == 4:
                                r["KorBB"] = "Walk"
                                done = True
                        elif call in ("StrikeCalled", "StrikeSwinging"):
                            strikes += 1
                            if strikes == 3:
                                r["KorBB"] = "Strikeout"
                                outs += 1
                                done = True
                        elif call == "FoulBall":
                            strikes = min(2, strikes + 1)
                        else:  # InPlay or HitByPitch
                            outs += int(r["OutsOnPlay"])
                            done = True
                        rows.append(r)
                        if done:
                            break
    df = pd.DataFrame(rows)
    for col in ("RelSpeed", "InducedVertBreak", "HorzBreak", "SpinRate", "SpinAxis", "RelHeight",
                "RelSide", "Extension", "VertApprAngle", "PlateLocHeight", "PlateLocSide",
                "ExitSpeed", "Angle", "Distance"):
        df[col] = df[col].astype(float).round(3)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/fake_2025.csv"))
    ap.add_argument("--season", type=int, default=2025)
    ap.add_argument("--games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df = make_season(a.season, a.games, a.seed)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} pitches to {a.out}")


if __name__ == "__main__":
    main()
