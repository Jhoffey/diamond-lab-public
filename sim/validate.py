"""Calibrate and backtest the matchup simulator.

    python -m sim.validate                 # writes reports/matchup_backtest.md

Everything the simulator uses (pitches, hitter tendencies) comes from games
BEFORE the cutoff, and the outcome model it loads was trained on the same
side of the same cutoff (`python -m model.train` uses the same rule). Then:

1. Calibration: for each pitcher, simulate him against the hitters he
   actually faced before the cutoff, weighted by how often he faced them.
   Simulated K% and BB% should line up with his real ones.
2. Out of sample: do those simulated rates predict his K% and BB% AFTER
   the cutoff better than just carrying his pre-cutoff rates forward?
3. Game backtest: for every start after the cutoff, predicted strikeouts =
   the sum over the hitters he faced that day of their simulated K rate,
   vs the baseline of his pre-cutoff K% x batters faced.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import config
from model.outcome import load_pitches
from sim.matchup import Matchups, simulate

REPORTS = config.PROJECT_DIR / "reports"
N_PER_MATCHUP = 1_500


def cutoff(df: pd.DataFrame) -> pd.Timestamp:
    """Same rule as model.train: first day of the last season, or with a
    single season, the 70th-percentile date."""
    seasons = sorted(df["season"].unique())
    if len(seasons) > 1:
        return df.loc[df["season"] == seasons[-1], "game_date"].min()
    return df["game_date"].quantile(0.7)


def pa_table(df: pd.DataFrame) -> pd.DataFrame:
    pa = df[df["is_pa_end"] == 1].copy()
    pa["k"] = (pa["korbb"] == "Strikeout").astype(int)
    pa["bb"] = (pa["korbb"] == "Walk").astype(int)
    return pa


def stats_line(pred: pd.Series, actual: pd.Series) -> str:
    err = pred - actual
    return (f"r = {np.corrcoef(pred, actual)[0, 1]:.2f}, mean abs error {err.abs().mean():.2f}, "
            f"bias {err.mean():+.2f}")


def main(min_bf: int = 60) -> None:
    t0 = time.time()
    allp = load_pitches()
    cut = cutoff(allp)
    pa = pa_table(allp)
    pre, post = pa[pa["game_date"] < cut], pa[pa["game_date"] >= cut]
    m = Matchups(before=str(cut.date()))
    cache: dict[tuple[str, str], tuple[float, float]] = {}

    def rates(pid: str, bid: str) -> tuple[float, float] | None:
        key = (pid, bid)
        if key not in cache:
            try:
                r = simulate(m.pitcher(pid), m.hitter(bid), m.rv, n=N_PER_MATCHUP, seed=hash(key) % 2**32)
                cache[key] = (r.k_pct / 100, r.bb_pct / 100)
            except KeyError:
                cache[key] = None   # hitter with no pre-cutoff pitches
        return cache[key]

    def expected(pid: str, faced: pd.Series) -> tuple[float, float, int]:
        k = bb = 0.0
        n = 0
        for bid, cnt in faced.items():
            r = rates(pid, bid)
            if r is None:
                r = rates_league(pid)
            k, bb, n = k + cnt * r[0], bb + cnt * r[1], n + cnt
        return k, bb, n

    league_cache: dict[str, tuple[float, float]] = {}

    def rates_league(pid: str) -> tuple[float, float]:
        if pid not in league_cache:
            r = simulate(m.pitcher(pid), None, m.rv, n=N_PER_MATCHUP, hitter_side="Right")
            league_cache[pid] = (r.k_pct / 100, r.bb_pct / 100)
        return league_cache[pid]

    # 1 + 2: calibration and out-of-sample by pitcher
    rows = []
    for pid, g in pre.groupby("pitcher_id"):
        if len(g) < min_bf:
            continue
        k, bb, n = expected(pid, g["batter_id"].value_counts())
        after = post[post["pitcher_id"] == pid]
        rows.append({"pitcher_id": pid, "bf": len(g), "sim_k": 100 * k / n, "sim_bb": 100 * bb / n,
                     "real_k": 100 * g["k"].mean(), "real_bb": 100 * g["bb"].mean(),
                     "post_bf": len(after),
                     "post_k": 100 * after["k"].mean() if len(after) else np.nan,
                     "post_bb": 100 * after["bb"].mean() if len(after) else np.nan})
    cal = pd.DataFrame(rows)
    oos = cal[cal["post_bf"] >= min_bf // 2]

    # 3: game-level strikeouts for starters after the cutoff
    starts = []
    for (gid, pid), g in post.groupby(["game_uid", "pitcher_id"]):
        first = allp[(allp["game_uid"] == gid) & (allp["pitcher_team"] == g["pitcher_team"].iat[0])]
        if first.sort_values("pitch_no")["pitcher_id"].iat[0] != pid or len(g) < 12:
            continue
        hist = pre[pre["pitcher_id"] == pid]
        if len(hist) < min_bf:
            continue
        k, _, n = expected(pid, g["batter_id"].value_counts())
        starts.append({"game_uid": gid, "pitcher_id": pid, "bf": n, "actual_k": int(g["k"].sum()),
                       "sim_k": k, "baseline_k": hist["k"].mean() * n})
    bt = pd.DataFrame(starts)

    REPORTS.mkdir(exist_ok=True)
    lines = ["# Matchup simulator: calibration and backtest", "",
             f"Cutoff {cut.date()}: the simulator, its hitter tendencies and the outcome model only "
             f"see games before it. {N_PER_MATCHUP:,} simulated PA per pitcher-hitter pair.", "",
             "## 1. Calibration (before the cutoff)", "",
             f"{len(cal)} pitchers with {min_bf}+ batters faced, each simulated against the hitters he really faced.", "",
             f"- K%: {stats_line(cal['sim_k'], cal['real_k'])} (points)",
             f"- BB%: {stats_line(cal['sim_bb'], cal['real_bb'])} (points)",
             f"- League K%: simulated {np.average(cal['sim_k'], weights=cal['bf']):.1f}, "
             f"real {np.average(cal['real_k'], weights=cal['bf']):.1f}. "
             f"BB%: simulated {np.average(cal['sim_bb'], weights=cal['bf']):.1f}, "
             f"real {np.average(cal['real_bb'], weights=cal['bf']):.1f}.", "",
             "## 2. Predicting each pitcher's rates after the cutoff", "",
             f"{len(oos)} pitchers with {min_bf // 2}+ batters faced after the cutoff.", "",
             "| Predictor | K% | BB% |", "|---|---|---|",
             f"| Simulator | {stats_line(oos['sim_k'], oos['post_k'])} | {stats_line(oos['sim_bb'], oos['post_bb'])} |",
             f"| His pre-cutoff rate | {stats_line(oos['real_k'], oos['post_k'])} | {stats_line(oos['real_bb'], oos['post_bb'])} |", ""]
    if len(bt):
        mae_s = (bt["sim_k"] - bt["actual_k"]).abs().mean()
        mae_b = (bt["baseline_k"] - bt["actual_k"]).abs().mean()
        rmse_s = np.sqrt(((bt["sim_k"] - bt["actual_k"]) ** 2).mean())
        rmse_b = np.sqrt(((bt["baseline_k"] - bt["actual_k"]) ** 2).mean())
        lines += ["## 3. Strikeouts per start", "",
                  f"{len(bt)} starts after the cutoff (12+ batters faced, pitcher with {min_bf}+ BF before it). "
                  "Both predictions are given the batters he actually faced that day.", "",
                  "| Predictor | MAE (K) | RMSE (K) | Bias |", "|---|---|---|---|",
                  f"| Simulator vs that day's hitters | {mae_s:.2f} | {rmse_s:.2f} | {(bt['sim_k'] - bt['actual_k']).mean():+.2f} |",
                  f"| Season K% x batters faced | {mae_b:.2f} | {rmse_b:.2f} | {(bt['baseline_k'] - bt['actual_k']).mean():+.2f} |", "",
                  (f"The simulator beats the season-rate baseline by {mae_b - mae_s:.2f} strikeouts per start on MAE."
                   if mae_s < mae_b else
                   f"The simulator trails the season-rate baseline by {mae_s - mae_b:.2f} strikeouts per start on MAE."), ""]
    lines += ["## Notes", "",
              "- Hitter tendencies are swing%, whiff% per swing and hit% on balls in play by pitch group, "
              "in/out of zone and count bucket (even, pitcher ahead, behind, two strikes), shrunk toward "
              "the hitter's conference (40 / 30 / 30 pseudo-observations).",
              "- Pitch selection draws the pitcher's real pitches from the same count, so usage by count, "
              "shape and command all carry over.",
              f"- Built in {time.time() - t0:.0f} s."]
    (REPORTS / "matchup_backtest.md").write_text("\n".join(lines), encoding="utf-8")
    cal.to_csv(REPORTS / "matchup_calibration.csv", index=False)
    if len(bt):
        bt.to_csv(REPORTS / "matchup_backtest_starts.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
