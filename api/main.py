"""diamond-lab API.

    uvicorn api.main:app --reload        then open http://127.0.0.1:8000

Pages:      /            the Ask page (type a question, see the SQL and the table)
            /docs        every endpoint, try-it-out (FastAPI builds this for free)
Endpoints:  POST /ask                       question -> SQL, note, table, cost
            GET  /players/search?q=        find a player id by name
            GET  /pitchers/{id}            season lines
            GET  /pitchers/{id}/arsenal    pitch by pitch type, with Stuff+ once the model is trained
            GET  /leaderboards/pitchers    the site's pitcher board, rebuilt in SQL
            GET  /leaderboards/hitters     the site's hitter board, rebuilt in SQL
            GET  /leaderboards/stuff       pitch types ranked by model Stuff+
            GET  /matchup?pitcher_id=&team=   simulate a pitcher vs a lineup (#13)
            /matchup-page                  the Matchup page
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ask import guard, llm
from ask.service import ask as ask_question
from api import db
from sql.leaderboards import leaderboard

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="diamond-lab", version="0.4.0")


class AskBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=500,
                          examples=["Lefty relievers in the SEC with 95+ velo and a 35% whiff slider"])


@app.get("/", include_in_schema=False)
def ask_page():
    return FileResponse(STATIC / "ask.html")


@app.post("/ask", tags=["ask"])
def ask(body: AskBody):
    """Turn a question into read-only SQL, run it, return the table."""
    try:
        return ask_question(body.question)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e
    except llm.AskRefused as e:
        raise HTTPException(422, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/ask/examples", tags=["ask"])
def ask_examples():
    return [e["question"] for e in llm.load_examples()]


@app.get("/health", tags=["meta"])
def health():
    try:
        r = guard.run_query("SELECT COUNT(*) FROM pitches")
        return {"ok": True, "pitches": r.rows[0][0]}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}


# --- milestone 4: data endpoints ----------------------------------------------

def _season(season: int | None) -> int:
    return season or db.latest_season()


@app.get("/players/search", tags=["players"])
def search_players(q: str = Query(..., min_length=2), limit: int = Query(20, le=100)):
    """Players whose name contains q, with the seasons and teams they appear for."""
    return db.rows(
        """SELECT pl.player_id, pl.name,
                  GROUP_CONCAT(DISTINCT ps.team) AS pitched_for,
                  GROUP_CONCAT(DISTINCT bs.team) AS hit_for
           FROM players pl
           LEFT JOIN pitcher_season ps ON ps.pitcher_id = pl.player_id
           LEFT JOIN batter_season bs ON bs.batter_id = pl.player_id
           WHERE pl.name LIKE ? GROUP BY pl.player_id ORDER BY pl.name LIMIT ?""",
        (f"%{q}%", limit))


@app.get("/pitchers/{pitcher_id}", tags=["pitchers"])
def pitcher(pitcher_id: str):
    seasons = db.rows("SELECT * FROM pitcher_season WHERE pitcher_id = ? ORDER BY season", (pitcher_id,))
    if not seasons:
        raise HTTPException(404, f"no pitcher {pitcher_id}")
    return {"pitcher_id": pitcher_id, "name": seasons[-1]["pitcher_name"], "seasons": seasons}


@app.get("/pitchers/{pitcher_id}/arsenal", tags=["pitchers"])
def arsenal(pitcher_id: str, season: int | None = None):
    """Usage, shape and results by pitch type; stuff_plus and xrv100 when the
    outcome model has been trained (`python -m model.train`)."""
    season = season or (db.rows("SELECT MAX(season) AS s FROM pitch_type_season WHERE pitcher_id = ?",
                                (pitcher_id,))[0]["s"])
    has_stuff = db.table_exists("pitch_type_stuff")
    sql = ("SELECT t.*" + (", s.stuff_plus, s.xrv100" if has_stuff else "") +
           " FROM pitch_type_season t" +
           (" LEFT JOIN pitch_type_stuff s ON s.pitcher_id = t.pitcher_id AND s.season = t.season"
            " AND s.team = t.team AND s.pitch_type = t.pitch_type" if has_stuff else "") +
           " WHERE t.pitcher_id = ? AND t.season = ? ORDER BY t.usage_pct DESC")
    pitches = db.rows(sql, (pitcher_id, season))
    if not pitches:
        raise HTTPException(404, f"no pitches for pitcher {pitcher_id} in {season}")
    return {"pitcher_id": pitcher_id, "name": pitches[0]["pitcher_name"], "season": season,
            "team": pitches[0]["team"], "throws": pitches[0]["throws"], "pitches": pitches}


@app.get("/leaderboards/pitchers", tags=["leaderboards"])
def pitchers_board(season: int | None = None, min_pa: int = 0, limit: int = Query(500, le=5000)):
    df = leaderboard("pitchers", _season(season))
    df = df[df["pa"].fillna(0) >= min_pa].head(limit)
    return {"season": _season(season), "rows": df.astype(object).where(df.notna(), None).to_dict("records")}


@app.get("/leaderboards/hitters", tags=["leaderboards"])
def hitters_board(season: int | None = None, min_pa: int = 0, limit: int = Query(500, le=5000)):
    df = leaderboard("hitters", _season(season))
    df = df[df["pa"].fillna(0) >= min_pa].head(limit)
    return {"season": _season(season), "rows": df.astype(object).where(df.notna(), None).to_dict("records")}


@app.get("/leaderboards/stuff", tags=["leaderboards"])
def stuff_board(season: int | None = None, pitch_type: str | None = None,
                min_pitches: int = 50, limit: int = Query(50, le=1000)):
    """Pitch types ranked by the model's Stuff+ (100 = average, 10 = one SD)."""
    if not db.table_exists("pitch_type_stuff"):
        raise HTTPException(503, "Stuff+ isn't built yet: run `python -m model.train`")
    season = _season(season)
    where, params = "season = ? AND pitches >= ?", [season, min_pitches]
    if pitch_type:
        where += " AND pitch_type = ?"
        params.append(pitch_type)
    return {"season": season, "rows": db.rows(
        f"SELECT pitcher_id, pitcher_name, team, pitch_type, pitches, stuff_plus, xrv100 "
        f"FROM pitch_type_stuff WHERE {where} ORDER BY stuff_plus DESC, pitcher_name LIMIT ?",
        (*params, limit))}


# --- #13: matchup simulator ------------------------------------------------------

_matchups = None


def _get_matchups():
    global _matchups
    if _matchups is None:
        from sim.matchup import Matchups
        _matchups = Matchups()
    return _matchups


@app.get("/matchup-page", include_in_schema=False)
def matchup_page():
    return FileResponse(STATIC / "matchup.html")


@app.get("/teams", tags=["matchup"])
def teams(season: int | None = None):
    return db.rows("SELECT team, MAX(conference) AS conference, COUNT(*) AS hitters FROM batter_season "
                   "WHERE season = ? GROUP BY team ORDER BY team", (_season(season),))


@app.get("/matchup", tags=["matchup"])
def matchup(pitcher_id: str, team: str | None = None, batter_ids: str | None = None,
            n: int = Query(10_000, ge=500, le=20_000), season: int | None = None):
    """Simulate a pitcher against a lineup: the team's 9 most-used hitters,
    or a comma-separated batter_ids list in batting order."""
    try:
        m = _get_matchups()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e)) from e
    ids = [b.strip() for b in batter_ids.split(",")] if batter_ids else m.lineup(team, season) if team else []
    if not ids:
        raise HTTPException(400, "give a team or batter_ids")
    try:
        out = m.vs_lineup(pitcher_id, ids, n=n, season=season)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    out["team"] = team
    return out
