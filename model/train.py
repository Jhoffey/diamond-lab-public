"""Train and validate the pitch-outcome models, then score every pitch.

    python -m model.train                       # both models, default split
    python -m model.train --test-season 2026    # train on earlier seasons, test on 2026
    python -m model.train --compare-stuff site_stuff.csv   # also compare with the R Stuff+

Writes:
    data/models/outcome_{stuff,full}.json        the models (+ .meta.json)
    reports/outcome_model.md                     validation write-up
    reports/outcome_calibration.png              calibration plots
    tables pitch_xrv and pitch_type_stuff        scores, for the API and Ask page

--compare-stuff takes a CSV with columns Pitcher, PitchType (or
TaggedPitchType) and Stuff, exported from the R pipeline, and reports how
well the two Stuff grades agree.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

import config
from model.outcome import (CLASSES, FEATURES, MODEL_DIR, OutcomeModel, actual_rv,
                           add_features, estimate_run_values, label, load_pitches)

REPORTS = config.PROJECT_DIR / "reports"
PARAMS = {
    "objective": "multi:softprob", "num_class": len(CLASSES), "eval_metric": "mlogloss",
    "tree_method": "hist", "max_depth": 6, "eta": 0.06, "subsample": 0.8,
    "colsample_bytree": 0.8, "min_child_weight": 20, "lambda": 2.0, "seed": 7,
}


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def baseline_proba(train: pd.DataFrame, ytr: np.ndarray, test: pd.DataFrame) -> np.ndarray:
    """What you'd predict knowing only the count: outcome rates by count."""
    t = pd.DataFrame({"b": train["balls"].values, "s": train["strikes"].values, "y": ytr})
    rates = (pd.crosstab([t.b, t.s], t.y, normalize="index")
             .reindex(columns=range(len(CLASSES)), fill_value=0))
    overall = np.bincount(ytr, minlength=len(CLASSES)) / len(ytr)
    keys = list(zip(test["balls"], test["strikes"]))
    return np.array([rates.loc[k].to_numpy() if k in rates.index else overall for k in keys])


def split(df: pd.DataFrame, test_season: int | None) -> tuple[pd.Series, str]:
    seasons = sorted(df["season"].unique())
    if test_season is None and len(seasons) > 1:
        test_season = seasons[-1]
    if test_season is not None:
        train_seasons = ", ".join(str(int(s)) for s in seasons if s != test_season)
        return df["season"] == test_season, f"trained on {train_seasons}, tested on {int(test_season)}"
    cut = df["game_date"].quantile(0.7)
    return df["game_date"] > cut, f"one season: trained before {cut.date()}, tested after"


def fit(kind: str, Xtr: pd.DataFrame, ytr: np.ndarray, groups: np.ndarray, rounds: int | None = None):
    import xgboost as xgb
    feats = FEATURES[kind]
    if rounds is None:
        # early stopping on a pitcher-grouped 15% slice of the training set
        rng = np.random.default_rng(7)
        uniq = np.unique(groups)
        val_groups = set(rng.choice(uniq, size=max(1, len(uniq) // 7), replace=False))
        v = np.isin(groups, list(val_groups))
        dtr = xgb.DMatrix(Xtr[feats][~v].astype(float), label=ytr[~v], feature_names=feats)
        dva = xgb.DMatrix(Xtr[feats][v].astype(float), label=ytr[v], feature_names=feats)
        bst = xgb.train(PARAMS, dtr, 2000, evals=[(dva, "val")], early_stopping_rounds=50, verbose_eval=False)
        rounds = bst.best_iteration + 1
    dall = xgb.DMatrix(Xtr[feats].astype(float), label=ytr, feature_names=feats)
    return xgb.train(PARAMS, dall, rounds), rounds


def grouped_cv(kind: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, rounds: int, k: int = 3) -> list[float]:
    """Log loss with pitchers held out whole: can the model grade a pitcher
    it has never seen? (Matters for freshmen and transfers.)"""
    import xgboost as xgb
    from sklearn.model_selection import GroupKFold
    feats = FEATURES[kind]
    out = []
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        d = xgb.DMatrix(X.iloc[tr][feats].astype(float), label=y[tr], feature_names=feats)
        b = xgb.train(PARAMS, d, rounds)
        p = b.predict(xgb.DMatrix(X.iloc[te][feats].astype(float), feature_names=feats))
        out.append(log_loss(y[te], p))
    return out


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict[str, pd.DataFrame]:
    tabs = {}
    for i, c in enumerate(CLASSES):
        d = pd.DataFrame({"pred": p[:, i], "hit": (y == i).astype(float)})
        d["bin"] = pd.qcut(d["pred"].rank(method="first"), bins, labels=False)
        tabs[c] = d.groupby("bin").agg(pred=("pred", "mean"), actual=("hit", "mean"), n=("hit", "size"))
    return tabs


def plot_calibration(tabs: dict[str, pd.DataFrame], xrv_tab: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.6))
    for ax, (c, t) in zip(axes.flat, tabs.items()):
        hi = max(t["pred"].max(), t["actual"].max()) * 1.08
        ax.plot([0, hi], [0, hi], color="#bbb", lw=1)
        ax.plot(t["pred"], t["actual"], "o-", color="#1f5f8b", ms=4)
        ax.set_title(c.replace("_", " "), fontsize=10)
        ax.set_xlim(0, hi), ax.set_ylim(0, hi)
        ax.tick_params(labelsize=8)
    ax = axes.flat[-1]
    lo, hi = min(xrv_tab.min()), max(xrv_tab.max())
    ax.plot([lo, hi], [lo, hi], color="#bbb", lw=1)
    ax.plot(xrv_tab["xrv"], xrv_tab["actual_rv"], "o-", color="#b5562b", ms=4)
    ax.set_title("xRV vs actual RV", fontsize=10)
    ax.tick_params(labelsize=8)
    fig.supxlabel("predicted (test set, deciles)")
    fig.supylabel("actual")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def stuff_plus_table(df: pd.DataFrame, xrv: np.ndarray, min_pitches: int = 50) -> pd.DataFrame:
    """Per pitcher, season, team and pitch type: xRV per 100 pitches from the
    stuff model, scaled so 100 = average and every 10 points = 1 SD better."""
    d = df.assign(xrv=xrv).dropna(subset=["pitch_type"])
    g = (d.groupby(["pitcher_id", "pitcher_name", "season", "pitcher_team", "pitch_type"])
         .agg(pitches=("xrv", "size"), xrv100=("xrv", "mean")).reset_index())
    g["xrv100"] *= 100
    ok = g["pitches"] >= min_pitches
    mu, sd = g.loc[ok, "xrv100"].mean(), g.loc[ok, "xrv100"].std()
    g["stuff_plus"] = (100 - 10 * (g["xrv100"] - mu) / sd).round(0)
    g["xrv100"] = g["xrv100"].round(3)
    return g.rename(columns={"pitcher_team": "team"})


def compare_with_r(stuff: pd.DataFrame, csv: Path) -> str:
    r = pd.read_csv(csv)
    pt = "PitchType" if "PitchType" in r else "TaggedPitchType"
    m = stuff.merge(r.rename(columns={"Pitcher": "pitcher_name", pt: "pitch_type", "Stuff": "r_stuff"}),
                    on=["pitcher_name", "pitch_type"])
    m = m[m["pitches"] >= 50]
    if m.empty:
        return "No pitcher/pitch-type pairs matched the R file."
    pear = m["stuff_plus"].corr(m["r_stuff"])
    spear = m["stuff_plus"].corr(m["r_stuff"], method="spearman")
    by_type = m.groupby("pitch_type").apply(lambda x: x["stuff_plus"].corr(x["r_stuff"]), include_groups=False)
    return (f"{len(m)} pitcher/pitch types (50+ pitches) matched. Correlation with the R Stuff+: "
            f"Pearson {pear:.2f}, Spearman {spear:.2f}.\n\nBy pitch type: "
            + ", ".join(f"{k} {v:.2f}" for k, v in by_type.dropna().items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-season", type=int)
    ap.add_argument("--kinds", nargs="+", default=["stuff", "full"], choices=["stuff", "full"])
    ap.add_argument("--compare-stuff", type=Path)
    ap.add_argument("--no-cv", action="store_true", help="skip the grouped CV (faster)")
    a = ap.parse_args()
    t0 = time.time()

    df = add_features(load_pitches())
    df["y"] = label(df)
    df = df.dropna(subset=["y", "balls", "strikes"]).reset_index(drop=True)
    df = df[(df["balls"] <= 3) & (df["strikes"] <= 2)].reset_index(drop=True)
    y = df["y"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    is_test, split_desc = split(df, a.test_season)
    tr, te = ~is_test.to_numpy(), is_test.to_numpy()
    rv = estimate_run_values(df[tr])
    print(f"{len(df):,} pitches; {split_desc}; {tr.sum():,} train / {te.sum():,} test")

    REPORTS.mkdir(exist_ok=True)
    lines = ["# Pitch-outcome model: validation", "",
             f"{len(df):,} labeled pitches. {split_desc.capitalize()} "
             f"({tr.sum():,} train / {te.sum():,} test pitches).", "",
             "Outcomes: " + ", ".join(CLASSES) + ".", "",
             "## Run values", "",
             "Event values (from `model/rv_weights.json`): "
             + ", ".join(f"{k} {v:+.2f}" for k, v in rv.events.items()) + ".", "",
             "Count values (estimated from the training pitches, 0-0 = 0):", "",
             "| balls \\ strikes | 0 | 1 | 2 |", "|---|---|---|---|",
             *[f"| {b} | " + " | ".join(f"{rv.counts[(b, s)]:+.3f}" for s in range(3)) + " |" for b in range(4)], ""]
    engine = create_engine(config.DATABASE_URL)
    scores = df[["pitch_uid"]].copy()
    for kind in a.kinds:
        booster, rounds = fit(kind, df[tr], y[tr], df.loc[tr, "pitcher_id"].to_numpy())
        model = OutcomeModel(kind, booster, rv, {"rounds": rounds, "split": split_desc,
                                                 "trained": time.strftime("%Y-%m-%d")})
        p = model.predict_proba(df[te])
        base = baseline_proba(df[tr], y[tr], df[te])
        ll, ll0 = log_loss(y[te], p), log_loss(y[te], base)
        xrv_te = model.expected_rv(df[te], p)
        arv_te = actual_rv(df[te], y[te], rv)
        dec = pd.DataFrame({"xrv": xrv_te, "actual_rv": arv_te})
        dec["bin"] = pd.qcut(dec["xrv"].rank(method="first"), 10, labels=False)
        xrv_tab = dec.groupby("bin")[["xrv", "actual_rv"]].mean()
        tabs = calibration(y[te], p)
        ece = {c: float((t["n"] * (t["pred"] - t["actual"]).abs()).sum() / t["n"].sum()) for c, t in tabs.items()}
        cv = [] if a.no_cv else grouped_cv(kind, df[tr].reset_index(drop=True), y[tr],
                                           df.loc[tr, "pitcher_id"].to_numpy(), rounds)
        imp = pd.Series(booster.get_score(importance_type="gain")).sort_values(ascending=False)
        model.meta.update({"test_logloss": ll, "baseline_logloss": ll0})
        model.save()
        if kind == "full":
            plot_calibration(tabs, xrv_tab, REPORTS / "outcome_calibration.png")
        scores[f"xrv_{kind}"] = model.expected_rv(df)
        print(f"  {kind}: {rounds} trees, test log loss {ll:.4f} vs count-only {ll0:.4f}")

        lines += [f"## `{kind}` model", "",
                  f"Features: {', '.join(FEATURES[kind])}. {rounds} trees (early stopping, pitcher-grouped).", "",
                  "| | Log loss (lower is better) |", "|---|---|",
                  f"| Count-only baseline | {ll0:.4f} |",
                  f"| This model, test set | {ll:.4f} ({100 * (ll0 - ll) / ll0:.1f}% better) |",
                  *([f"| Pitcher-grouped {len(cv)}-fold CV (train set) | {np.mean(cv):.4f} ± {np.std(cv):.4f} |"] if cv else []),
                  "", "Calibration error by outcome (average gap between predicted and actual rate, test set):", "",
                  "| " + " | ".join(CLASSES) + " |", "|" + "---|" * len(CLASSES),
                  "| " + " | ".join(f"{100 * ece[c]:.2f} pts" for c in CLASSES) + " |", "",
                  "xRV by predicted decile vs what happened (runs per pitch):", "",
                  "| decile | xRV | actual RV |", "|---|---|---|",
                  *[f"| {i + 1} | {r.xrv:+.4f} | {r.actual_rv:+.4f} |" for i, r in xrv_tab.iterrows()], "",
                  "Top features by gain: " + ", ".join(f"{k} ({v:.0f})" for k, v in imp.head(8).items()) + ".", ""]
        if kind == "full":
            lines += ["![calibration](outcome_calibration.png)", ""]
        if kind == "stuff":
            stuff = stuff_plus_table(df, scores["xrv_stuff"].to_numpy())
            stuff.to_sql("pitch_type_stuff", engine, if_exists="replace", index=False)
            if a.compare_stuff:
                lines += ["### Compared with the R Stuff+", "", compare_with_r(stuff, a.compare_stuff), ""]

    scores.to_sql("pitch_xrv", engine, if_exists="replace", index=False, chunksize=50_000)
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE INDEX IF NOT EXISTS idx_pitch_xrv_uid ON pitch_xrv(pitch_uid)")
    engine.dispose()
    lines += ["## Notes", "",
              "- xRV is from the hitter's side: negative is good for the pitcher.",
              "- Stuff+ (table `pitch_type_stuff`) = 100 - 10 x (pitch xRV/100 minus average) / SD, "
              "over pitcher pitch types with 50+ pitches. 110 = one SD better than average.",
              "- Event run values are D1 RE24 values (2023/2025/2026 average) from the college site, "
              "which rebuilds the bases play by play; count values are re-estimated from the training data.",
              f"- Built in {time.time() - t0:.0f} s."]
    (REPORTS / "outcome_model.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {REPORTS / 'outcome_model.md'}; models in {MODEL_DIR}")


if __name__ == "__main__":
    main()
