"""Pitcher vs. lineup matchup simulator (#13).

How one simulated plate appearance works, pitch by pitch:

1. Count state starts 0-0.
2. Pick a pitch: draw one of the pitcher's real pitches thrown in this
   count (or a nearby count if he has few there). That brings its type,
   shape and location, so his actual mix and command by count carry over.
3. The outcome model (#12, `full`) gives nine outcome probabilities for that
   exact pitch in this count against a hitter from that side.
4. Adjust for this hitter: his swing rate, whiff rate and damage on contact
   for that pitch group, in or out of the zone, in this kind of count,
   each shrunk toward his conference's average so small samples don't run
   wild. Adjustments are odds ratios against the league rate.
5. Draw an outcome, move the count, repeat until the PA ends.

10,000 PA per hitter gives K%, BB%, xwOBA and runs per PA, and the pitch
type with the best (lowest) run value against him: the "pitch to lean on".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from model.outcome import CLASSES, OutcomeModel, RunValues, add_features, label, load_pitches

IDX = {c: i for i, c in enumerate(CLASSES)}
SWING_IDX = [IDX[c] for c in ("whiff", "foul", "ip_out", "single", "double_triple", "home_run")]
CONTACT_IDX = [IDX[c] for c in ("foul", "ip_out", "single", "double_triple", "home_run")]
TAKE_IDX = [IDX[c] for c in ("ball", "called_strike", "hbp")]
HIT_IDX = [IDX[c] for c in ("single", "double_triple", "home_run")]
IP_IDX = [IDX["ip_out"], *HIT_IDX]

GROUPS = ["Fastball", "Breaking", "Offspeed"]
BUCKETS = ["even", "ahead", "behind", "two_strike"]   # "ahead" = pitcher ahead
# wOBA weights (college-scale; standard linear weights)
WOBA = {"Walk": 0.69, "HitByPitch": 0.72, "Single": 0.89, "Double": 1.27, "Triple": 1.62, "HomeRun": 2.10}

SHRINK = {"swing": 40.0, "whiff": 30.0, "hit": 30.0}   # pseudo-counts toward the conference rate


def count_bucket(balls, strikes):
    b, s = np.asarray(balls), np.asarray(strikes)
    return np.where(s == 2, 3, np.where(s > b, 1, np.where(b > s, 2, 0)))


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------------------
# Hitter tendencies
# ---------------------------------------------------------------------------
def batter_tendencies(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per hitter x pitch group x zone x count bucket: swing%, whiff% per
    swing, hit% on balls in play, each shrunk toward the hitter's conference
    in the same cell. Returns (hitters, league) tables."""
    d = df[df["pitch_group"].isin(GROUPS) & df["in_zone"].notna()].copy()
    y = label(d)
    d["swing"] = y.isin(["whiff", "foul", "ip_out", "single", "double_triple", "home_run"]).astype(float)
    d["whiff"] = (y == "whiff").astype(float)
    d["bip"] = y.isin(["ip_out", "single", "double_triple", "home_run"]).astype(float)
    d["hit"] = y.isin(["single", "double_triple", "home_run"]).astype(float)
    d["zone"] = d["in_zone"].astype(int)
    d["bucket"] = count_bucket(d["balls"], d["strikes"])
    d["conf"] = d["batter_conference"].fillna("?")
    cell = ["pitch_group", "zone", "bucket"]
    agg = dict(n=("swing", "size"), swings=("swing", "sum"), whiffs=("whiff", "sum"),
               bip=("bip", "sum"), hits=("hit", "sum"))
    league = d.groupby(cell).agg(**agg).reset_index()
    league["l_swing"] = league["swings"] / league["n"]
    league["l_whiff"] = league["whiffs"] / league["swings"].clip(lower=1)
    league["l_hit"] = league["hits"] / league["bip"].clip(lower=1)
    conf = d.groupby(["conf", *cell]).agg(**agg).reset_index().merge(
        league[[*cell, "l_swing", "l_whiff", "l_hit"]], on=cell)
    # conference rate, itself shrunk to league (conferences are big, so lightly)
    conf["c_swing"] = (conf["swings"] + 100 * conf["l_swing"]) / (conf["n"] + 100)
    conf["c_whiff"] = (conf["whiffs"] + 100 * conf["l_whiff"]) / (conf["swings"] + 100)
    conf["c_hit"] = (conf["hits"] + 100 * conf["l_hit"]) / (conf["bip"] + 100)
    b = d.groupby(["batter_id", "conf", *cell]).agg(**agg).reset_index().merge(
        conf[["conf", *cell, "c_swing", "c_whiff", "c_hit"]], on=["conf", *cell], how="left")
    b["swing_rate"] = (b["swings"] + SHRINK["swing"] * b["c_swing"]) / (b["n"] + SHRINK["swing"])
    b["whiff_rate"] = (b["whiffs"] + SHRINK["whiff"] * b["c_whiff"]) / (b["swings"] + SHRINK["whiff"])
    b["hit_rate"] = (b["hits"] + SHRINK["hit"] * b["c_hit"]) / (b["bip"] + SHRINK["hit"])
    return b, league


@dataclass
class HitterProfile:
    """Odds-ratio adjustments vs league, as arrays [group, zone, bucket]."""
    batter_id: str
    name: str
    side: str                                # 'Right' / 'Left' / 'Switch'
    swing: np.ndarray = field(default_factory=lambda: np.zeros((3, 2, 4)))
    whiff: np.ndarray = field(default_factory=lambda: np.zeros((3, 2, 4)))
    hit: np.ndarray = field(default_factory=lambda: np.zeros((3, 2, 4)))

    @classmethod
    def build(cls, batter_id, name, side, tend: pd.DataFrame, league: pd.DataFrame, conference=None):
        h = cls(str(batter_id), name, side)
        lg = league.set_index(["pitch_group", "zone", "bucket"])
        mine = tend[tend["batter_id"] == str(batter_id)].set_index(["pitch_group", "zone", "bucket"])
        for gi, g in enumerate(GROUPS):
            for z in (0, 1):
                for k in range(4):
                    key = (g, z, k)
                    if key not in lg.index:
                        continue
                    L = lg.loc[key]
                    if key in mine.index:
                        r = mine.loc[key]
                        sw, wh, ht = r["swing_rate"], r["whiff_rate"], r["hit_rate"]
                    else:
                        continue  # unseen cell: league average (0 adjustment)
                    h.swing[gi, z, k] = _logit(sw) - _logit(L["l_swing"])
                    h.whiff[gi, z, k] = _logit(wh) - _logit(L["l_whiff"])
                    h.hit[gi, z, k] = _logit(ht) - _logit(L["l_hit"])
        return h


# ---------------------------------------------------------------------------
# Pitcher profile
# ---------------------------------------------------------------------------
@dataclass
class PitcherProfile:
    pitcher_id: str
    name: str
    throws: str
    pitch_type: np.ndarray        # (n,)
    group_idx: np.ndarray         # (n,) index into GROUPS, -1 = other
    zone: np.ndarray              # (n,) 0/1
    thrown_in: np.ndarray         # (n, 2) the count it was actually thrown in
    proba: np.ndarray             # (side 0=R 1=L, b, s, n, classes)
    pools: dict                   # (b, s) -> indices to draw from

    @classmethod
    def build(cls, pitches: pd.DataFrame, model: OutcomeModel, min_pool: int = 15) -> "PitcherProfile":
        p = pitches.dropna(subset=["plate_loc_height", "plate_loc_side", "rel_speed"]).reset_index(drop=True)
        if p.empty:
            raise ValueError("pitcher has no tracked pitches")
        n = len(p)
        proba = np.zeros((2, 4, 3, n, len(CLASSES)), dtype=np.float32)
        throws = p["pitcher_throws"].mode().iat[0]
        for si, side in enumerate(("Right", "Left")):
            q = p.copy()
            q["batter_side"] = side
            q = add_features_for_side(q)
            for b in range(4):
                for s in range(3):
                    q["balls"], q["strikes"] = b, s
                    proba[si, b, s] = model.predict_proba(q)
        gi = p["pitch_group"].map({g: i for i, g in enumerate(GROUPS)}).fillna(-1).astype(int).to_numpy()
        zone = (p["plate_loc_side"].abs().le(0.83) & p["plate_loc_height"].between(1.5, 3.5)).astype(int).to_numpy()
        thrown = p[["balls", "strikes"]].fillna(0).astype(int).to_numpy()
        pools = {}
        bucket = count_bucket(thrown[:, 0], thrown[:, 1])
        for b in range(4):
            for s in range(3):
                exact = np.flatnonzero((thrown[:, 0] == b) & (thrown[:, 1] == s))
                if len(exact) >= min_pool:
                    pools[(b, s)] = exact
                    continue
                same_bucket = np.flatnonzero(bucket == count_bucket(b, s))
                pools[(b, s)] = same_bucket if len(same_bucket) >= min_pool else np.arange(n)
        return cls(str(p["pitcher_id"].iat[0]), p["pitcher_name"].iat[0], throws,
                   p["pitch_type"].fillna("Other").to_numpy(), gi, zone, thrown, proba, pools)


def add_features_for_side(q: pd.DataFrame) -> pd.DataFrame:
    """Recompute the two batter-dependent features after changing batter_side."""
    q = q.copy()
    q["same_hand"] = (q["pitcher_throws"] == q["batter_side"]).astype(float)
    q["loc_side_batter"] = q["plate_loc_side"] * np.where(q["batter_side"] == "Left", -1.0, 1.0)
    return q


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
def adjust(base: np.ndarray, h: HitterProfile | None, group: np.ndarray, zone: np.ndarray,
           bucket: np.ndarray) -> np.ndarray:
    """Tilt model probabilities toward this hitter's tendencies (rows = pitches)."""
    if h is None:
        return base
    p = base.astype(np.float64).copy()
    ok = group >= 0
    g, z, k = np.where(ok, group, 0), zone, bucket
    a_sw = np.where(ok, h.swing[g, z, k], 0.0)
    a_wh = np.where(ok, h.whiff[g, z, k], 0.0)
    a_ht = np.where(ok, h.hit[g, z, k], 0.0)

    swing = p[:, SWING_IDX].sum(1)
    new_swing = 1 / (1 + np.exp(-(_logit(swing) + a_sw)))
    take = 1 - swing
    p[:, SWING_IDX] *= (new_swing / np.clip(swing, 1e-6, None))[:, None]
    p[:, TAKE_IDX] *= ((1 - new_swing) / np.clip(take, 1e-6, None))[:, None]

    sw = p[:, SWING_IDX].sum(1)
    whiff = p[:, IDX["whiff"]] / np.clip(sw, 1e-9, None)
    new_whiff = 1 / (1 + np.exp(-(_logit(whiff) + a_wh)))
    contact = p[:, CONTACT_IDX].sum(1)
    p[:, IDX["whiff"]] = new_whiff * sw
    p[:, CONTACT_IDX] *= ((1 - new_whiff) * sw / np.clip(contact, 1e-9, None))[:, None]

    ip = p[:, IP_IDX].sum(1)
    hits = p[:, HIT_IDX].sum(1)
    hr = hits / np.clip(ip, 1e-9, None)
    new_hr = 1 / (1 + np.exp(-(_logit(hr) + a_ht)))
    p[:, HIT_IDX] *= (new_hr * ip / np.clip(hits, 1e-9, None))[:, None]
    p[:, IDX["ip_out"]] = (1 - new_hr) * ip
    return p / p.sum(1, keepdims=True)


@dataclass
class SimResult:
    pa: int
    k_pct: float
    bb_pct: float
    hbp_pct: float
    avg: float
    xwoba: float
    runs_per_pa: float
    pitches_per_pa: float
    hit_mix: dict
    by_pitch: pd.DataFrame       # pitch type -> usage, run value per 100, whiff%

    @property
    def best_pitch(self) -> str | None:
        t = self.by_pitch[self.by_pitch["usage_pct"] >= 5]
        return None if t.empty else t["rv100"].idxmin()

    def as_dict(self) -> dict:
        return {"pa": self.pa, "k_pct": round(self.k_pct, 1), "bb_pct": round(self.bb_pct, 1),
                "avg": round(self.avg, 3), "xwoba": round(self.xwoba, 3),
                "runs_per_pa": round(self.runs_per_pa, 4), "pitches_per_pa": round(self.pitches_per_pa, 2),
                "best_pitch": self.best_pitch,
                "by_pitch": self.by_pitch.reset_index().round(2).to_dict("records")}


def simulate(pitcher: PitcherProfile, hitter: HitterProfile | None, rv: RunValues,
             n: int = 10_000, seed: int = 0, hitter_side: str | None = None) -> SimResult:
    rng = np.random.default_rng(seed)
    side = hitter_side or (hitter.side if hitter else "Right")
    if side == "Switch":
        side = "Left" if pitcher.throws == "Right" else "Right"
    si = 0 if side == "Right" else 1
    rvt = rv.table()

    balls = np.zeros(n, dtype=int)
    strikes = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    result = np.full(n, -1)
    pitches = np.zeros(n, dtype=int)
    log_type, log_rv, log_whiff, log_swing = [], [], [], []

    for _ in range(30):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        choice = np.empty(idx.size, dtype=int)
        for b in range(4):
            for s in range(3):
                m = (balls[idx] == b) & (strikes[idx] == s)
                if m.any():
                    pool = pitcher.pools[(b, s)]
                    choice[m] = pool[rng.integers(0, len(pool), m.sum())]
        b_, s_ = balls[idx], strikes[idx]
        base = pitcher.proba[si, b_, s_, choice]
        p = adjust(base, hitter, pitcher.group_idx[choice], pitcher.zone[choice], count_bucket(b_, s_))
        cum = p.cumsum(1)
        out = (rng.random((idx.size, 1)) > cum).sum(1).clip(0, len(CLASSES) - 1)
        pitches[idx] += 1
        log_type.append(pitcher.pitch_type[choice])
        log_rv.append((p * rvt[b_, s_]).sum(1))
        log_whiff.append(out == IDX["whiff"])
        log_swing.append(np.isin(out, SWING_IDX))

        is_ball = out == IDX["ball"]
        is_strike = np.isin(out, [IDX["called_strike"], IDX["whiff"]])
        is_foul = out == IDX["foul"]
        walk = is_ball & (b_ == 3)
        k = (is_strike & (s_ == 2))
        balls[idx[is_ball & ~walk]] += 1
        strikes[idx[(is_strike & ~k) | (is_foul & (s_ < 2))]] += 1
        ended = walk | k | np.isin(out, [IDX["hbp"], *IP_IDX])
        result[idx[walk]] = 100          # walk
        result[idx[k]] = 101             # strikeout
        other = ended & ~walk & ~k
        result[idx[other]] = out[other]
        active[idx[ended]] = False

    done = result >= 0
    res = result[done]
    N = done.sum()
    walks, ks = (res == 100).sum(), (res == 101).sum()
    hbp = (res == IDX["hbp"]).sum()
    singles, xbh, hrs = (res == IDX["single"]).sum(), (res == IDX["double_triple"]).sum(), (res == IDX["home_run"]).sum()
    ab = N - walks - hbp
    dt_woba = (6 * WOBA["Double"] + WOBA["Triple"]) / 7
    woba = (walks * WOBA["Walk"] + hbp * WOBA["HitByPitch"] + singles * WOBA["Single"]
            + xbh * dt_woba + hrs * WOBA["HomeRun"]) / max(N, 1)
    ev = rv.events
    runs = (walks * ev["Walk"] + ks * ev["Strikeout"] + hbp * ev["HitByPitch"]
            + (res == IDX["ip_out"]).sum() * ev["Out"] + singles * ev["Single"]
            + xbh * rv.double_triple + hrs * ev["HomeRun"]) / max(N, 1)

    t = np.concatenate(log_type)
    bp = pd.DataFrame({"pitch_type": t, "rv": np.concatenate(log_rv),
                       "whiff": np.concatenate(log_whiff), "swing": np.concatenate(log_swing)})
    by = bp.groupby("pitch_type").agg(n=("rv", "size"), rv100=("rv", "mean"),
                                      whiffs=("whiff", "sum"), swings=("swing", "sum"))
    by["usage_pct"] = 100 * by["n"] / by["n"].sum()
    by["rv100"] *= 100
    by["whiff_pct"] = 100 * by["whiffs"] / by["swings"].clip(lower=1)
    by = by[["usage_pct", "rv100", "whiff_pct"]].sort_values("usage_pct", ascending=False)
    return SimResult(
        pa=int(N), k_pct=100 * ks / max(N, 1), bb_pct=100 * walks / max(N, 1), hbp_pct=100 * hbp / max(N, 1),
        avg=(singles + xbh + hrs) / max(ab, 1), xwoba=float(woba), runs_per_pa=float(runs),
        pitches_per_pa=float(pitches[done].mean()) if N else 0.0,
        hit_mix={"single": int(singles), "double_triple": int(xbh), "home_run": int(hrs)}, by_pitch=by)


# ---------------------------------------------------------------------------
# Convenience: build everything from the database
# ---------------------------------------------------------------------------
# Calibration of the lineup numbers (backtest on real 2025 -> 2026 D1 data, 300
# pitchers): the raw simulator ran about 1 point of K% low across the league
# (19.0 vs 19.9), and an even blend of the simulated K% with the pitcher's own
# K% cut the next-season miss from 4.73 to 4.48 points (BB%: 3/4 simulated,
# 3.14 -> 3.12). `k_pct` / `bb_pct` in vs_lineup() are these calibrated rates;
# the raw simulator rates stay in `k_pct_sim` / `bb_pct_sim`.
K_BLEND, K_OFFSET = 0.5, 0.9       # weight on the simulator, points added
BB_BLEND, BB_OFFSET = 0.75, 0.0
OWN_RATE_PA = 60                   # pitcher's own rate is shrunk toward the league by this many PA


class Matchups:
    """Loads pitches, the full outcome model and hitter tendencies once, then
    answers matchups. `before` limits all inputs to games before a date (for
    backtests)."""

    def __init__(self, before: str | None = None, seasons: list[int] | None = None, model: OutcomeModel | None = None):
        df = load_pitches(seasons)
        if before is not None:
            df = df[df["game_date"] < pd.Timestamp(before)]
        df = add_features(df)
        df["in_zone"] = np.where(df["plate_loc_side"].isna() | df["plate_loc_height"].isna(), np.nan,
                                 (df["plate_loc_side"].abs() <= 0.83) & df["plate_loc_height"].between(1.5, 3.5))
        self.df = df
        self.model = model or OutcomeModel.load("full")
        self.rv = self.model.run_values
        self.tend, self.league = batter_tendencies(df)
        self._pitchers: dict[str, PitcherProfile] = {}
        self._hitters: dict[str, HitterProfile] = {}

    def pitcher(self, pitcher_id: str, season: int | None = None) -> PitcherProfile:
        key = f"{pitcher_id}:{season}"
        if key not in self._pitchers:
            p = self.df[self.df["pitcher_id"] == str(pitcher_id)]
            if season is not None and (p["season"] == season).any():
                p = p[p["season"] == season]
            elif not p.empty:
                p = p[p["season"] == p["season"].max()]
            if p.empty:
                raise KeyError(f"no pitches for pitcher {pitcher_id}")
            self._pitchers[key] = PitcherProfile.build(p, self.model)
        return self._pitchers[key]

    def hitter(self, batter_id: str) -> HitterProfile:
        if batter_id not in self._hitters:
            rows = self.df[self.df["batter_id"] == str(batter_id)]
            if rows.empty:
                raise KeyError(f"no pitches for batter {batter_id}")
            sides = rows["batter_side"].dropna().unique()
            side = "Switch" if len(sides) > 1 else (sides[0] if len(sides) else "Right")
            self._hitters[batter_id] = HitterProfile.build(batter_id, rows["batter_name"].iat[-1], side,
                                                          self.tend, self.league)
        return self._hitters[batter_id]

    def lineup(self, team: str, season: int | None = None, size: int = 9) -> list[str]:
        """The team's most-used hitters (by PA) in the season."""
        d = self.df[self.df["batter_team"] == team]
        if season is not None:
            d = d[d["season"] == season]
        elif not d.empty:
            d = d[d["season"] == d["season"].max()]
        pa = d[d["is_pa_end"] == 1].groupby("batter_id").size().sort_values(ascending=False)
        return list(pa.index[:size])

    def own_rates(self, pitcher_id: str, season: int | None = None) -> tuple[float, float]:
        """The pitcher's K% and BB% in the season his profile uses, shrunk toward the league."""
        pa = self.df[self.df["is_pa_end"] == 1]
        lg_k = 100 * (pa["korbb"] == "Strikeout").mean(); lg_bb = 100 * (pa["korbb"] == "Walk").mean()
        p = pa[pa["pitcher_id"] == str(pitcher_id)]
        if season is not None and (p["season"] == season).any():
            p = p[p["season"] == season]
        elif not p.empty:
            p = p[p["season"] == p["season"].max()]
        n, k, bb = len(p), (p["korbb"] == "Strikeout").sum(), (p["korbb"] == "Walk").sum()
        w = OWN_RATE_PA
        return (100 * k + w * lg_k) / (n + w), (100 * bb + w * lg_bb) / (n + w)

    def vs_lineup(self, pitcher_id: str, batter_ids: list[str], n: int = 10_000, season: int | None = None) -> dict:
        pp = self.pitcher(pitcher_id, season)
        own_k, own_bb = self.own_rates(pitcher_id, season)
        rows = []
        for i, bid in enumerate(batter_ids):
            h = self.hitter(bid)
            r = simulate(pp, h, self.rv, n=n, seed=i).as_dict()
            r["k_pct_sim"], r["bb_pct_sim"] = r["k_pct"], r["bb_pct"]
            r["k_pct"] = round(K_BLEND * r["k_pct_sim"] + (1 - K_BLEND) * own_k + K_OFFSET, 1)
            r["bb_pct"] = round(BB_BLEND * r["bb_pct_sim"] + (1 - BB_BLEND) * own_bb + BB_OFFSET, 1)
            rows.append({"batter_id": bid, "batter": h.name, "bats": h.side, **r})
        threat = sorted(rows, key=lambda r: -r["xwoba"])
        for rank, r in enumerate(threat, 1):
            r["threat_rank"] = rank
        tot = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in ("k_pct", "bb_pct", "xwoba", "runs_per_pa")}
        return {"pitcher_id": pp.pitcher_id, "pitcher": pp.name, "throws": pp.throws, "pa_per_hitter": n,
                "lineup": rows, "lineup_average": tot}
