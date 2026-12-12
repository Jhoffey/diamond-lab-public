"""Convert MLB / MiLB Statcast pitch data into Trackman-named columns.

The college pipeline (Stuff+, Location+, Pitching+, Swing Decision, the Shiny
site) reads Trackman column names. This script renames and re-derives the
Statcast columns so those R scripts can run on MLB and Triple-A data without
changes to their model code.

Two input formats are handled automatically:

* "savant"  - a Baseball Savant CSV (pybaseball.statcast(), baseballr, or the
              Savant search download). Movement is in FEET, balls/strikes are
              the count BEFORE the pitch, `description` is the pitch result
              (e.g. "called_strike") and `events` is the PA result.
* "statsapi" - MLB Stats API play-by-play flattened to Savant names, e.g. the
              MiLB files at github.com/armstjc/milb-data-repository. Movement
              is in INCHES, balls/strikes are the count AFTER the pitch,
              `type` is the pitch-call code (B, C, S, F, X, ...) and `des`
              is the PA result text.

Usage:
    python -m etl.statcast_to_trackman IN.csv [IN2.csv ...] -o trackman_complete.csv
    python -m etl.statcast_to_trackman 2024_*_aaa_pbp.csv -o aaa_2024.csv --level AAA

Coordinate conventions (Trackman, as the college code uses them):
    RelSide   + = toward 1B for a RHP release (RHP RelSide > 0)  -> -release_pos_x
    HorzBreak + = arm side for a RHP                             -> -pfx_x
    PlateLocSide / HorzApprAngle: catcher's view, same as plate_x
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------
PITCH_TYPES = {
    "FF": "Fastball", "FA": "Fastball",
    "SI": "Sinker", "FT": "Sinker",
    "FC": "Cutter",
    "SL": "Slider", "SV": "Slider",          # slurve graded with sliders
    "ST": "Sweeper",
    "CH": "ChangeUp", "SC": "ChangeUp",      # screwball behaves like a changeup
    "CU": "Curveball", "KC": "Curveball", "CS": "Curveball",
    "FS": "Splitter", "FO": "Splitter",      # forkball graded with splitters
    "EP": "Other", "KN": "Other", "PO": "Other", "IN": "Other", "AB": "Other",
}

# Savant `description` -> Trackman PitchCall
SAVANT_CALL = {
    "ball": "BallCalled", "blocked_ball": "BallCalled", "pitchout": "BallCalled",
    "called_strike": "StrikeCalled",
    "swinging_strike": "StrikeSwinging", "swinging_strike_blocked": "StrikeSwinging",
    "missed_bunt": "StrikeSwinging", "foul_tip": "StrikeSwinging",
    "bunt_foul_tip": "StrikeSwinging", "swinging_pitchout": "StrikeSwinging",
    "foul": "FoulBallNotFieldable", "foul_bunt": "FoulBallNotFieldable",
    "foul_pitchout": "FoulBallNotFieldable",
    "hit_into_play": "InPlay", "hit_into_play_no_out": "InPlay",
    "hit_into_play_score": "InPlay",
    "hit_by_pitch": "HitByPitch",
    "intent_ball": "BallIntentional",
    "automatic_ball": "AutomaticBall", "automatic_strike": "AutomaticStrike",
}

# Stats API pitch-call code -> Trackman PitchCall
STATSAPI_CALL = {
    "B": "BallCalled", "*B": "BallCalled", "P": "BallCalled",
    "C": "StrikeCalled",
    "S": "StrikeSwinging", "W": "StrikeSwinging", "M": "StrikeSwinging",
    "T": "StrikeSwinging", "O": "StrikeSwinging", "Q": "StrikeSwinging",
    "F": "FoulBallNotFieldable", "L": "FoulBallNotFieldable", "R": "FoulBallNotFieldable",
    "X": "InPlay", "D": "InPlay", "E": "InPlay",
    "H": "HitByPitch",
    "I": "BallIntentional", "VB": "BallIntentional",
    "V": "AutomaticBall", "AB": "AutomaticBall", "AC": "AutomaticStrike",
}

# Savant `events` -> Trackman PlayResult (balls in play only)
SAVANT_EVENT = {
    "single": "Single", "double": "Double", "triple": "Triple", "home_run": "HomeRun",
    "field_error": "Error",
    "fielders_choice": "FieldersChoice", "fielders_choice_out": "FieldersChoice",
    "sac_fly": "Sacrifice", "sac_bunt": "Sacrifice",
    "sac_fly_double_play": "Sacrifice", "sac_bunt_double_play": "Sacrifice",
}
SAVANT_K = {"strikeout", "strikeout_double_play"}
SAVANT_BB = {"walk", "intent_walk"}

# Savant column -> Trackman-style name. Bat tracking is MLB only (2024+);
# attack angle / direction and swing path tilt were added in 2025.
BAT_COLUMNS = {
    "bat_speed": "BatSpeed", "swing_length": "SwingLength",
    "attack_angle": "AttackAngle", "attack_direction": "AttackDirection",
    "swing_path_tilt": "SwingPathTilt",
    "intercept_ball_minus_batter_pos_x_inches": "InterceptX",
    "intercept_ball_minus_batter_pos_y_inches": "InterceptY",
    "estimated_ba_using_speedangle": "SavantxBA",
    "estimated_woba_using_speedangle": "SavantxwOBA",
    "estimated_slg_using_speedangle": "SavantxSLG",
}

HIT_TYPES = {"ground_ball": "GroundBall", "line_drive": "LineDrive",
             "fly_ball": "FlyBall", "popup": "Popup"}


def detect_format(df: pd.DataFrame) -> str:
    if "description" in df and df["description"].isin(SAVANT_CALL.keys()).mean() > 0.5:
        return "savant"
    if "type" in df and df["type"].isin(STATSAPI_CALL.keys()).mean() > 0.5:
        return "statsapi"
    raise ValueError("Unrecognised input: neither Savant `description` nor Stats API `type` codes found")


def batter_clause(des: pd.Series) -> pd.Series:
    """'Albert Almora Jr. singles on a line drive.  X scores.' -> 'singles on a line drive'

    Drops the batter's name first, because names hold periods (Jr., P.J.)
    that would otherwise end the sentence early, then keeps the first sentence.
    """
    rest = des.fillna("").str.replace(
        r"^(?:(?:[A-Z\u00C0-\u024F][\w'\u00C0-\u024F.-]*|de|la|del|da|dos|van|von|den|der|le|di)\s+)+", "", regex=True)
    return rest.str.split(r"\.\s", n=1, regex=True).str[0].str.lower()


def result_from_text(des: pd.Series) -> pd.Series:
    """PA result from Stats API text ("X singles on a line drive ...")."""
    s = des.fillna("").str.lower()
    out = pd.Series("Out", index=des.index, dtype=object)
    rules = [  # later rules win
        (r"fielder'?s choice|fielders choice", "FieldersChoice"),
        (r"reaches on .*error|on a (?:fielding|throwing) error by", "Error"),
        (r"sacrifice fly|sac fly|sacrifice bunt|sac bunt|out on a sacrifice", "Sacrifice"),
        (r"^\S.*? singles\b|\bsingles on\b", "Single"),
        (r"\bdoubles\b|ground-rule double", "Double"),
        (r"\btriples\b", "Triple"),
        (r"\bhomers\b|grand slam|inside-the-park home run", "HomeRun"),
    ]
    first_clause = batter_clause(des)  # the batter's own play
    for pat, val in rules:
        out[first_clause.str.contains(pat, regex=True)] = val
    return out


def approach_angles(df: pd.DataFrame, y_plate: float = 17 / 12) -> tuple[pd.Series, pd.Series]:
    """VAA / HAA (degrees) at the front of the plate from the 9-parameter fit."""
    y0 = 50.0  # the vx0/vy0/vz0 fit is defined at y = 50 ft
    vy0, ay = df["vy0"], df["ay"]
    # y(t) = y0 + vy0 t + .5 ay t^2 = y_plate  -> take the positive root
    disc = vy0 ** 2 - 2 * ay * (y0 - y_plate)
    t = (-vy0 - np.sqrt(disc)) / ay
    vx = df["vx0"] + df["ax"] * t
    vy = vy0 + ay * t
    vz = df["vz0"] + df["az"] * t
    vaa = -np.degrees(np.arctan(vz / vy))
    haa = -np.degrees(np.arctan(vx / vy))
    return vaa, haa


def movement(df: pd.DataFrame, y_plate: float = 17 / 12) -> tuple[pd.Series, pd.Series]:
    """Induced vertical / horizontal break in inches, release to plate.

    Computed from the 9-parameter fit rather than read from pfx_x / pfx_z,
    because Savant's pfx (feet) and the Stats API's pfxX/pfxZ (inches, over
    the last 40 ft only) are on different scales. Release is taken at
    y = 60.5 - extension, the same window Trackman measures over. Matches
    Savant's pfx * 12 to within a fraction of an inch.
    """
    ext = df["release_extension"].fillna(6.0)
    y_rel = 60.5 - ext

    def t_at(y):
        disc = df["vy0"] ** 2 - 2 * df["ay"] * (50.0 - y)
        return (-df["vy0"] - np.sqrt(disc)) / df["ay"]

    t = t_at(y_plate) - t_at(y_rel)
    ivb = 0.5 * (df["az"] + 32.174) * t ** 2 * 12
    hb = -0.5 * df["ax"] * t ** 2 * 12          # + = arm side for a RHP
    return ivb, hb


def last_first(name: pd.Series) -> pd.Series:
    """'Luis Robert Jr.' -> 'Robert Jr., Luis' (Trackman style). Leaves 'Last, First' alone."""
    name = name.fillna("").str.strip().str.replace(r"\s+", " ", regex=True)
    has_comma = name.str.contains(",")
    parts = name.str.split(" ", n=1)
    flipped = parts.str[1].fillna("") + ", " + parts.str[0].fillna("")
    return name.where(has_comma | ~name.str.contains(" "), flipped)


def batter_names(df: pd.DataFrame) -> pd.Series:
    """Batter name per row, read off the start of the PA text.

    Neither Savant nor the Stats API flat files carry the batter's name, only
    his ID, and the college scripts key hitters on a NAME (a numeric ID makes
    5.SwingDecision.R's fold lookup index by position and silently drop every
    hitter). The PA text always starts with the batter's full name, so the
    longest word prefix shared by all of a batter's PA texts is his name.
    """
    # the PA text names whoever finished the PA (a pinch hitter can take over mid-count)
    text = df.groupby(["game_pk", "at_bat_number"])[["batter", "des"]].last().dropna()
    text = text.set_index("batter")["des"]
    particles = {"de", "la", "del", "da", "dos", "van", "von", "den", "der", "le", "di"}

    def leading_name(t: str) -> str:
        out = []
        for w in t.split():
            if w[:1].isupper() or (w in particles and out):
                out.append(w)
            else:
                break
        return " ".join(out)

    lead = text.map(leading_name)
    lead = lead[lead.str.count(" ") >= 1]   # need at least first + last
    names = lead.groupby(level="batter").agg(lambda s: s.mode().iloc[0])
    return df["batter"].map(last_first(names))


def unique_names(name: pd.Series, pid: pd.Series) -> pd.Series:
    """Fill blanks with the ID and add the ID when two players share a name."""
    name = name.where(name.notna() & (name.str.len() > 0), "ID " + pid.astype(str))
    dup = name.map(pd.DataFrame({"n": name, "i": pid}).drop_duplicates().groupby("n").size()) > 1
    return name.where(~dup, name + " (" + pid.astype(str) + ")")


def convert(raw: pd.DataFrame, level: str | None = None) -> pd.DataFrame:
    fmt = detect_format(raw)
    df = raw.rename(columns={"inning_topbot": "inning_top_bot"}).copy()
    for c in ["away_team", "home_team", "bb_type", "des", "launch_speed", "launch_angle",
              "hit_distance_sc", "sz_top", "sz_bot", "on_1b", "on_2b", "on_3b",
              "bat_score", "post_bat_score", "spin_axis", "release_extension"]:
        if c not in df:
            df[c] = np.nan
    if "game_type" in df:
        df = df[df["game_type"].isin(["R", "F", "D", "L", "W"])]   # no spring training / exhibitions
    # Some public mirrors repeat whole games; keep one row per pitch
    df = df.drop_duplicates(["game_pk", "at_bat_number", "pitch_number"])
    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    pa = ["game_pk", "at_bat_number"]

    if fmt == "savant":
        call = df["description"].map(SAVANT_CALL)
        balls, strikes = df["balls"], df["strikes"]
        last = df.groupby(pa)["pitch_number"].transform("max") == df["pitch_number"]
        ev = df["events"].where(last)
        play = ev.map(SAVANT_EVENT).where(call == "InPlay")
        play = play.where(play.notna() | (call != "InPlay"), "Out")
        korbb = np.select([ev.isin(SAVANT_K), ev.isin(SAVANT_BB)], ["Strikeout", "Walk"], "Undefined")
        bunt = df.get("des", pd.Series("", index=df.index)).fillna("").str.contains("bunt", case=False)
        pitcher_name = df["player_name"] if "player_name" in df else "ID " + df["pitcher"].astype(str)
    else:
        code = df["type"].astype(str)
        call = code.map(STATSAPI_CALL)
        # Stats API gives the count AFTER the pitch; Trackman wants it BEFORE.
        balls = df.groupby(pa)["balls"].shift(1).fillna(0).clip(upper=3).astype(int)
        strikes = df.groupby(pa)["strikes"].shift(1).fillna(0).clip(upper=2).astype(int)
        last = df.groupby(pa)["pitch_number"].transform("max") == df["pitch_number"]
        text = df["des"].fillna("").str.lower()
        play = result_from_text(df["des"]).where(call == "InPlay")
        is_k = last & text.str.contains(r"strikes out|called out on strikes|strike out")
        is_bb = last & text.str.contains(r"\bwalks\b|intentionally walk")
        korbb = np.select([is_k, is_bb], ["Strikeout", "Walk"], "Undefined")
        bunt = df.get("bb_type", pd.Series("", index=df.index)).fillna("").str.startswith("bunt") | \
            (call.eq("InPlay") & batter_clause(df["des"]).str.contains("bunt"))
        pitcher_name = last_first(df["player_name"]) if "player_name" in df else "ID " + df["pitcher"].astype(str)
        # Stats API runners are where they stand AFTER the plate appearance;
        # the runners at the start of a PA are the previous PA's end state.
        pa_end = df.groupby(pa)[["on_1b", "on_2b", "on_3b", "inning", "inning_top_bot"]].last()
        prev = pa_end.groupby(["game_pk", "inning", "inning_top_bot"])[["on_1b", "on_2b", "on_3b"]].shift(1)
        df = df.drop(columns=["on_1b", "on_2b", "on_3b"]).merge(prev, left_on=pa, right_index=True, how="left")

    top = df["inning_top_bot"].str.lower().str.startswith("top")
    # MLB and minor-league abbreviations overlap (COL = Colorado in MLB but
    # Columbus in Triple-A), so non-MLB team codes get the level added.
    lvl = level or (df["league_level_name"].iloc[0] if "league_level_name" in df else "MLB")
    tag = {"Triple-A": "AAA", "Double-A": "AA", "High-A": "A+", "Single-A": "A"}.get(str(lvl), str(lvl))
    if tag.upper() != "MLB":
        for c in ["home_team", "away_team"]:
            df[c] = df[c].astype(str) + "_" + tag
    vaa, haa = approach_angles(df)
    ivb, hb = movement(df)
    hand = {"R": "Right", "L": "Left"}

    out = pd.DataFrame({
        "Date": pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d"),
        "GameID": df["game_pk"].astype(str),
        "PitchUID": df["game_pk"].astype(str) + "_" + df["at_bat_number"].astype(str) + "_" + df["pitch_number"].astype(str),
        "Level": level or df.get("league_level_name", pd.Series("MLB", index=df.index)),
        "League": df.get("league_name", pd.Series(level or "MLB", index=df.index)),
        "HomeTeam": df["home_team"], "AwayTeam": df["away_team"],
        "Pitcher": unique_names(pitcher_name, df["pitcher"]), "PitcherId": df["pitcher"],
        "Batter": unique_names(df["batter_name"] if "batter_name" in df else batter_names(df), df["batter"]),
        "BatterId": df["batter"],
        "PitcherTeam": np.where(top, df["home_team"], df["away_team"]),
        "BatterTeam": np.where(top, df["away_team"], df["home_team"]),
        "PitcherThrows": df["p_throws"].map(hand), "BatterSide": df["stand"].map(hand),
        "Inning": df["inning"], "Top/Bottom": np.where(top, "Top", "Bottom"),
        "Outs": df["outs_when_up"], "Balls": balls, "Strikes": strikes,
        "PitchofPA": df["pitch_number"],
        "TaggedPitchType": df["pitch_type"].map(PITCH_TYPES).fillna("Undefined"),
        "AutoPitchType": df["pitch_type"],
        "PitchCall": call.fillna("Undefined"),
        "KorBB": korbb,
        "PlayResult": pd.Series(play, index=df.index).fillna("Undefined"),
        "TaggedHitType": np.where(bunt & call.eq("InPlay"), "Bunt",
                                  df.get("bb_type", pd.Series(dtype=object)).map(HIT_TYPES).fillna("Undefined")),
        "RelSpeed": df["release_speed"],
        "SpinRate": df["release_spin_rate"],
        "SpinAxis": df["spin_axis"],
        "RelHeight": df["release_pos_z"],
        "RelSide": -df["release_pos_x"],
        "Extension": df["release_extension"],
        "InducedVertBreak": ivb,
        "HorzBreak": hb,
        "VertApprAngle": vaa, "HorzApprAngle": haa,
        "PlateLocHeight": df["plate_z"], "PlateLocSide": df["plate_x"],
        "ExitSpeed": df["launch_speed"], "Angle": df["launch_angle"],
        "Distance": df["hit_distance_sc"],
        "Stadium": df["home_team"],             # park, for the xStats park factor
        "sz_top": df["sz_top"], "sz_bot": df["sz_bot"],
        "on_1b": df["on_1b"], "on_2b": df["on_2b"], "on_3b": df["on_3b"],
        "bat_score": df["bat_score"], "post_bat_score": df["post_bat_score"],
        "at_bat_number": df["at_bat_number"],
    })
    # Spray angle (Trackman Direction / Bearing: 0 = center, - = left field)
    spray = np.degrees(np.arctan((df["hc_x"] - 125.42) / (198.27 - df["hc_y"]))) if "hc_x" in df else np.nan
    out["Direction"] = np.where(call.eq("InPlay"), spray, np.nan)
    out["Bearing"] = out["Direction"]
    # Runs and outs on the play, put on the PA's last pitch like Trackman
    half = ["GameID", "Inning", "Top/Bottom"]
    pa_first = out.groupby(["GameID", "at_bat_number"])["Outs"].transform("first")
    is_last = last.values
    pa_tbl = out[is_last][["GameID", "Inning", "Top/Bottom", "at_bat_number"]].copy()
    pa_tbl["outs_before"] = pa_first[is_last].values
    pa_tbl["outs_next"] = pa_tbl.groupby(half)["outs_before"].shift(-1).fillna(3)
    out["OutsOnPlay"] = 0
    out.loc[is_last, "OutsOnPlay"] = (pa_tbl["outs_next"] - pa_tbl["outs_before"]).clip(lower=0).astype(int).values
    out["RunsScored"] = 0
    out.loc[is_last, "RunsScored"] = (df.loc[is_last, "post_bat_score"] - df.loc[is_last, "bat_score"]).fillna(0).clip(lower=0).astype(int).values
    # Bat tracking (MLB from 2024 on, Savant only) and Statcast's own xStats
    for src, dst in BAT_COLUMNS.items():
        out[dst] = df[src] if src in df else np.nan
    if "bat_speed" in df:
        # Savant's squared-up: exit velo >= 80% of the most the swing could
        # produce (1.23 x bat speed + 0.23 x pitch speed at contact; pitch
        # speed at the plate is ~92% of release speed)
        max_ev = 1.23 * df["bat_speed"] + 0.23 * df["release_speed"] * 0.92
        out["SquaredUp"] = np.where(df["launch_speed"].notna() & df["bat_speed"].notna(),
                                    (df["launch_speed"] / max_ev >= 0.8).astype(float), np.nan)
    else:
        out["SquaredUp"] = np.nan
    out["PitchNo"] = out.groupby("GameID").cumcount() + 1
    out["PAofInning"] = out.groupby(half)["at_bat_number"].rank(method="dense").astype(int)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--level", help="override Level, e.g. MLB or AAA")
    a = ap.parse_args(argv)
    # Windows shells don't expand wildcards, so do it here
    import glob
    paths = sorted({f for pat in a.inputs for f in (glob.glob(pat) or [pat])})
    parts = []
    for p in paths:
        raw = pd.read_csv(p, low_memory=False)
        conv = convert(raw, a.level)
        print(f"{Path(p).name}: {len(raw):,} rows -> {len(conv):,} pitches ({detect_format(raw)} format)")
        parts.append(conv)
    out = pd.concat(parts, ignore_index=True).drop_duplicates("PitchUID")
    out.to_csv(a.output, index=False)
    print(f"Wrote {a.output}: {len(out):,} pitches, {out['Pitcher'].nunique():,} pitchers")


if __name__ == "__main__":
    main()
