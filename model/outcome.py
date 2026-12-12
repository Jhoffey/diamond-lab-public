"""Pitch-outcome model (milestone 5): what is each pitch likely to become?

For every pitch, an XGBoost classifier gives the probability of nine
outcomes: ball, called strike, whiff, foul, hit-by-pitch, and four kinds of
ball in play (out, single, double/triple, home run). Each outcome has a run
value in the count it happened in, so the probabilities turn into one
number: expected run value (xRV), from the hitter's side (+ is good for the
hitter, so pitchers want it negative).

Two feature sets, two models:

    stuff   pitch shape and release only (velo, movement, spin, release,
            differences from the pitcher's fastball) + count + handedness.
            No location. This is the Stuff+ idea.
    full    stuff + where the pitch crossed the plate + approach angle.
            Used by the matchup simulator (#13), where location matters.

Train/test is a time split, so the model never sees the future: by default
the last season in the database is the test set, or with one season, the
last 30% of its dates. Pitchers are kept whole in cross-validation folds
(GroupKFold), so it can't memorize a pitcher.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

import config

HERE = Path(__file__).resolve().parent
MODEL_DIR = config.PROJECT_DIR / "data" / "models"

CLASSES = ["ball", "called_strike", "whiff", "foul", "hbp",
           "ip_out", "single", "double_triple", "home_run"]
TAKE = ["ball", "called_strike", "hbp"]
SWING = ["whiff", "foul", "ip_out", "single", "double_triple", "home_run"]
IN_PLAY = ["ip_out", "single", "double_triple", "home_run"]

STUFF_FEATURES = [
    "rel_speed", "induced_vert_break", "hb_arm", "spin_rate", "rel_height", "rel_side_arm",
    "extension", "velo_diff", "ivb_diff", "hb_diff", "is_fastball", "same_hand",
    "balls", "strikes",
]
FULL_FEATURES = STUFF_FEATURES + ["plate_loc_height", "loc_side_batter", "vert_appr_angle"]
FEATURES = {"stuff": STUFF_FEATURES, "full": FULL_FEATURES}

PITCH_COLUMNS = """
    pitch_uid, game_uid, pitch_no, game_date, season, pitcher_id, pitcher_name, pitcher_team, batter_id,
    batter_name, batter_team, pitcher_throws, batter_side, balls, strikes, pitch_type, pitch_group,
    pitch_call, korbb, play_result, rel_speed, induced_vert_break, horz_break, spin_rate,
    rel_height, rel_side, extension, vert_appr_angle, plate_loc_height, plate_loc_side,
    exit_speed, launch_angle, is_pa_end, pitcher_conference, batter_conference
"""


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_pitches(seasons: list[int] | None = None, database_url: str | None = None) -> pd.DataFrame:
    engine = create_engine(database_url or config.DATABASE_URL)
    where = f"WHERE season IN ({','.join(str(int(s)) for s in seasons)})" if seasons else ""
    with engine.connect() as conn:
        df = pd.read_sql(text(f"SELECT {PITCH_COLUMNS} FROM pitch_events {where} ORDER BY game_uid, pitch_no"), conn)
    engine.dispose()
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def label(df: pd.DataFrame) -> pd.Series:
    """Map pitch_call / play_result to one of CLASSES (None = can't use)."""
    call, res = df["pitch_call"], df["play_result"]
    out = pd.Series(None, index=df.index, dtype=object)
    out[call.isin(["BallCalled", "BallinDirt", "BallIntentional", "AutomaticBall"])] = "ball"
    out[call.isin(["StrikeCalled", "AutomaticStrike"])] = "called_strike"
    out[call == "StrikeSwinging"] = "whiff"
    out[call.fillna("").str.startswith("Foul")] = "foul"
    out[call == "HitByPitch"] = "hbp"
    ip = call == "InPlay"
    out[ip] = "ip_out"   # outs, errors, fielder's choices, sacrifices
    out[ip & (res == "Single")] = "single"
    out[ip & res.isin(["Double", "Triple"])] = "double_triple"
    out[ip & (res == "HomeRun")] = "home_run"
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Handedness-neutral shape features plus differences from the pitcher's
    main fastball that season (a changeup is judged against his heater)."""
    df = df.copy()
    arm = np.where(df["pitcher_throws"] == "Left", -1.0, 1.0)
    df["hb_arm"] = df["horz_break"] * arm              # + = arm side for both hands
    df["rel_side_arm"] = df["rel_side"] * arm
    df["is_fastball"] = (df["pitch_group"] == "Fastball").astype(float)
    df["same_hand"] = (df["pitcher_throws"] == df["batter_side"]).astype(float)
    # plate side from the hitter's view: + = away from him
    df["loc_side_batter"] = df["plate_loc_side"] * np.where(df["batter_side"] == "Left", -1.0, 1.0)

    fb = df[df["pitch_group"] == "Fastball"]
    main = (fb.groupby(["pitcher_id", "season", "pitch_type"]).size().rename("n").reset_index()
            .sort_values("n", ascending=False).drop_duplicates(["pitcher_id", "season"]))
    ref = (fb.merge(main[["pitcher_id", "season", "pitch_type"]], on=["pitcher_id", "season", "pitch_type"])
           .groupby(["pitcher_id", "season"])[["rel_speed", "induced_vert_break", "hb_arm"]].mean()
           .add_prefix("fb_").reset_index())
    df = df.merge(ref, on=["pitcher_id", "season"], how="left")
    df["velo_diff"] = df["rel_speed"] - df["fb_rel_speed"]
    df["ivb_diff"] = df["induced_vert_break"] - df["fb_induced_vert_break"]
    df["hb_diff"] = df["hb_arm"] - df["fb_hb_arm"]
    return df


# ---------------------------------------------------------------------------
# Run values
# ---------------------------------------------------------------------------
@dataclass
class RunValues:
    events: dict[str, float]          # PA-ending event -> runs
    counts: dict[tuple[int, int], float]  # (balls, strikes) -> runs

    def event(self, name: str) -> float:
        return self.events[name]

    @property
    def double_triple(self) -> float:
        # weighted toward doubles, as in college ball (about 6 doubles per triple)
        return (6 * self.events["Double"] + self.events["Triple"]) / 7

    def table(self) -> np.ndarray:
        """rv[balls, strikes, class]: the run value of each outcome in each count."""
        cv = self.counts
        rv = np.zeros((4, 3, len(CLASSES)))
        for b in range(4):
            for s in range(3):
                here = cv[(b, s)]
                ball = (self.events["Walk"] if b == 3 else cv[(b + 1, s)]) - here
                strike = (self.events["Strikeout"] if s == 2 else cv[(b, s + 1)]) - here
                foul = 0.0 if s == 2 else cv[(b, s + 1)] - here
                vals = {"ball": ball, "called_strike": strike, "whiff": strike, "foul": foul,
                        "hbp": self.events["HitByPitch"] - here, "ip_out": self.events["Out"] - here,
                        "single": self.events["Single"] - here,
                        "double_triple": self.double_triple - here,
                        "home_run": self.events["HomeRun"] - here}
                rv[b, s] = [vals[c] for c in CLASSES]
        return rv

    def to_json(self) -> dict:
        return {"events": self.events, "counts": {f"{b}-{s}": v for (b, s), v in self.counts.items()}}

    @classmethod
    def from_json(cls, d: dict) -> "RunValues":
        return cls(d["events"], {tuple(int(x) for x in k.split("-")): v for k, v in d["counts"].items()})


def estimate_run_values(df: pd.DataFrame) -> RunValues:
    """Event values come from rv_weights.json. Count values are estimated
    here, from this data: the average event value of every PA that passed
    through that count, centered so a 0-0 count is worth 0."""
    events = json.loads((HERE / "rv_weights.json").read_text())["events"]
    d = df[["game_uid", "pitcher_id", "batter_id", "balls", "strikes", "pitch_call", "korbb",
            "play_result", "is_pa_end"]].copy()
    # rows are in game/pitch order, so a PA is the run of pitches after the
    # previous PA-ending pitch, up to and including the next one
    d["pa_id"] = d["is_pa_end"].fillna(0).astype(int).shift(fill_value=1).cumsum()
    ends = d[d["is_pa_end"] == 1].copy()
    ends["event"] = np.select(
        [ends["korbb"] == "Strikeout", ends["korbb"] == "Walk", ends["pitch_call"] == "HitByPitch"],
        ["Strikeout", "Walk", "HitByPitch"], default=ends["play_result"].fillna("Out"))
    ends["event"] = ends["event"].where(ends["event"].isin(list(events)), "Out")
    ends["value"] = ends["event"].map(events)
    d = d.merge(ends[["pa_id", "value"]], on="pa_id", how="inner")
    cv = d.drop_duplicates(["pa_id", "balls", "strikes"]).groupby(["balls", "strikes"])["value"].mean()
    zero = cv.get((0, 0), 0.0)
    counts = {(b, s): float(cv.get((b, s), np.nan) - zero) for b in range(4) for s in range(3)}
    # fill any count never seen (tiny samples) by its neighbors
    for (b, s), v in counts.items():
        if np.isnan(v):
            counts[(b, s)] = 0.05 * b - 0.06 * s
    return RunValues(events, counts)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass
class OutcomeModel:
    kind: str
    booster: object            # xgboost.Booster
    run_values: RunValues
    meta: dict

    @property
    def features(self) -> list[str]:
        return FEATURES[self.kind]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb
        X = df[self.features].astype(float).to_numpy()
        return self.booster.predict(xgb.DMatrix(X, feature_names=self.features))

    def expected_rv(self, df: pd.DataFrame, proba: np.ndarray | None = None) -> np.ndarray:
        proba = self.predict_proba(df) if proba is None else proba
        rv = self.run_values.table()
        b = df["balls"].clip(0, 3).astype(int).to_numpy()
        s = df["strikes"].clip(0, 2).astype(int).to_numpy()
        return (proba * rv[b, s]).sum(axis=1)

    def save(self, folder: Path = MODEL_DIR) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / f"outcome_{self.kind}.json"))
        meta = {**self.meta, "kind": self.kind, "classes": CLASSES, "features": self.features,
                "run_values": self.run_values.to_json()}
        (folder / f"outcome_{self.kind}.meta.json").write_text(json.dumps(meta, indent=2))
        return folder / f"outcome_{self.kind}.json"

    @classmethod
    def load(cls, kind: str = "full", folder: Path = MODEL_DIR) -> "OutcomeModel":
        import xgboost as xgb
        path = folder / f"outcome_{kind}.json"
        if not path.exists():
            raise FileNotFoundError(f"no trained {kind} model at {path}; run `python -m model.train`")
        booster = xgb.Booster()
        booster.load_model(str(path))
        meta = json.loads((folder / f"outcome_{kind}.meta.json").read_text())
        return cls(kind, booster, RunValues.from_json(meta["run_values"]), meta)


def actual_rv(df: pd.DataFrame, y: np.ndarray, rv: RunValues) -> np.ndarray:
    t = rv.table()
    b = df["balls"].clip(0, 3).astype(int).to_numpy()
    s = df["strikes"].clip(0, 2).astype(int).to_numpy()
    return t[b, s, y]
