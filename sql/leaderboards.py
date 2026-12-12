"""Run the SQL leaderboards, and check them against the R site.

    python -m sql.leaderboards pitchers --season 2025              # print the top of the board
    python -m sql.leaderboards pitchers --season 2025 --csv out.csv
    python -m sql.leaderboards pitchers --season 2025 --check site_pitchers.csv

--check compares with a CSV exported from the R app, column by column,
matched on player name. Export it in R with the season's data loaded:

    write.csv(compute_pitcher_pool(df), "site_pitchers.csv", row.names = FALSE)
    write.csv(compute_hitter_pool(df),  "site_hitters.csv",  row.names = FALSE)

It prints, per stat, how many players match to the displayed decimal and
the worst gap, which is the milestone-3 goal: "matches the site to the decimal".
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

import config

HERE = Path(__file__).resolve().parent / "leaderboards"

# SQL column -> R column, and how many decimals the site shows
R_COLUMNS = {
    "pitchers": {"pitcher": "Pitcher", "pa": ("PA", 0), "pitches": ("Pitches", 0),
                 "fast_velo": ("FastVelo", 1), "avg_ev": ("AvgEV", 1), "hard_hit_pct": ("HardHitP", 1),
                 "barrel_pct": ("BarrelP", 1), "chase_pct": ("ChaseP", 1), "whiff_pct": ("WhiffP", 1),
                 "k_pct": ("KP", 1), "bb_pct": ("BBP", 1), "extension": ("Extension", 2)},
    "hitters": {"batter": "Batter", "pa": ("PA", 0), "pitches": ("Pitches", 0), "avg_ev": ("AvgEV", 1),
                "avg_dist": ("AvgDist", 1), "hard_hit_pct": ("HardHitP", 1), "barrel_pct": ("BarrelP", 1),
                "sweet_spot_pct": ("SweetSpotP", 1), "zone_pct": ("ZoneP", 1), "chase_pct": ("ChaseP", 1),
                "whiff_pct": ("WhiffP", 1), "k_pct": ("KP", 1), "bb_pct": ("BBP", 1),
                "avg": ("AVG", 3), "ops": ("OPS", 3)},
}


def leaderboard(board: str, season: int, database_url: str | None = None) -> pd.DataFrame:
    sql = (HERE / f"{board}.sql").read_text()
    engine = create_engine(database_url or config.DATABASE_URL)
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn, params={"season": season})


def check(board: str, ours: pd.DataFrame, site_csv: Path) -> pd.DataFrame:
    site = pd.read_csv(site_csv)
    cols = R_COLUMNS[board]
    key, rkey = next(iter(cols.items()))
    merged = ours.merge(site, left_on=key, right_on=rkey, how="inner")
    print(f"{len(merged)} players in both ({len(ours)} in SQL, {len(site)} on the site)\n")
    rows = []
    for col, (rcol, dec) in list(cols.items())[1:]:
        if rcol not in merged:
            continue
        a, b = merged[col].astype(float), merged[rcol].astype(float).round(dec)
        both = a.notna() & b.notna()
        same = (a[both].round(dec) == b[both]).sum()
        worst = (a[both] - b[both]).abs().max() if both.any() else float("nan")
        rows.append({"stat": col, "match": f"{same}/{both.sum()}", "worst_gap": worst})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("board", choices=["pitchers", "hitters"])
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--csv", type=Path, help="write the board to this file")
    ap.add_argument("--check", type=Path, help="compare with a CSV exported from the R app")
    a = ap.parse_args()
    df = leaderboard(a.board, a.season)
    if a.csv:
        df.to_csv(a.csv, index=False)
    if a.check:
        check(a.board, df, a.check)
    else:
        print(df.head(25).to_string(index=False))


if __name__ == "__main__":
    main()
