import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import pandas as pd
from etl.pull_statcast import afl_game_rows
from etl.statcast_to_trackman import convert

def pitch(n, call, b, s, typ="FF", hit=None):
    e = {"isPitch": True, "pitchNumber": n, "details": {"call": {"code": call}, "type": {"code": typ}},
         "count": {"balls": b, "strikes": s},
         "pitchData": {"startSpeed": 95.1, "extension": 6.3, "strikeZoneTop": 3.4, "strikeZoneBottom": 1.6,
                       "coordinates": {"x0": -1.5, "y0": 50, "z0": 5.6, "vX0": 6.0, "vY0": -135.0, "vZ0": -5.0,
                                       "aX": -10.0, "aY": 28.0, "aZ": -15.0, "pX": 0.1, "pZ": 2.5},
                       "breaks": {"spinRate": 2350, "spinDirection": 210}}}
    if hit: e["hitData"] = hit
    return e
def play(i, inning, top, batter, pitches, des, outs_after, away, home, post=None):
    return {"about": {"atBatIndex": i, "inning": inning, "isTopInning": top},
            "result": {"description": des, "awayScore": away, "homeScore": home},
            "count": {"outs": outs_after},
            "matchup": {"pitcher": {"id": 1, "fullName": "Chase Burns"}, "batter": {"id": 10 + i, "fullName": f"Hitter{i} Smith Jr."},
                        "pitchHand": {"code": "R"}, "batSide": {"code": "L"}, **(post or {})},
            "playEvents": [{"isPitch": False, "details": {"description": "Mound visit"}}] + pitches}
feed = {"gameData": {"game": {"pk": 777, "type": "R"}, "datetime": {"officialDate": "2026-10-14"},
                     "teams": {"home": {"abbreviation": "SRR", "name": "Salt River Rafters"}, "away": {"abbreviation": "SCO", "name": "Scottsdale Scorpions"}}},
        "liveData": {"plays": {"allPlays": [
    play(0, 1, True, 0, [pitch(1, "C", 0, 1), pitch(2, "F", 0, 2), pitch(3, "X", 0, 2, hit={"launchSpeed": 101.2, "launchAngle": 12, "totalDistance": 210, "trajectory": "line_drive", "coordinates": {"coordX": 100, "coordY": 120}})],
         "Hitter0 Smith Jr. singles on a line drive to right fielder Bob Jones.", 0, 0, 0, {"postOnFirst": {"id": 10}}),
    play(1, 1, True, 1, [pitch(1, "B", 1, 0, "SL"), pitch(2, "S", 1, 1, "SL"), pitch(3, "W", 1, 2, "SL"), pitch(4, "S", 1, 3, "SL")],
         "Hitter1 Smith Jr. strikes out swinging.", 1, 0, 0, {"postOnFirst": {"id": 10}}),
    play(2, 1, True, 2, [pitch(1, "X", 0, 0, hit={"launchSpeed": 104, "launchAngle": 28, "totalDistance": 410, "trajectory": "fly_ball", "coordinates": {"coordX": 125, "coordY": 40}})],
         "Hitter2 Smith Jr. homers (1) on a fly ball to center field. Hitter0 Smith Jr. scores.", 1, 2, 0),
    play(3, 1, False, 3, [pitch(1, "B", 1, 0), pitch(2, "B", 2, 0), pitch(3, "B", 3, 0), pitch(4, "B", 4, 0)],
         "Hitter3 Smith Jr. walks.", 0, 2, 0, {"postOnFirst": {"id": 13}}),
]}}}


def test_afl_feed_converts_to_trackman():
    """One synthetic AFL game feed through afl_game_rows() and convert()."""
    out = convert(pd.DataFrame(afl_game_rows(feed)), "AFL")
    assert len(out) == 12                                   # the mound visit is not a pitch
    assert set(out["PitcherTeam"]) == {"SRR_AFL", "SCO_AFL"}  # AFL team codes are tagged
    assert out["Batter"].iloc[0] == "Smith Jr., Hitter0"
    # counts are BEFORE the pitch, like TrackMan
    assert out["Balls"].tolist()[8:] == [0, 1, 2, 3]
    assert out["Strikes"].tolist()[3:7] == [0, 0, 1, 2]
    assert out["PlayResult"].iloc[2] == "Single"
    assert out["PlayResult"].iloc[7] == "HomeRun"
    assert out["RunsScored"].iloc[7] == 2
    assert out["KorBB"].iloc[6] == "Strikeout"
    assert out["KorBB"].iloc[11] == "Walk"
    assert out["Outs"].iloc[7] == 1
    # movement and release come back in TrackMan units
    assert out["RelHeight"].between(5, 6.5).all()
    assert out["InducedVertBreak"].between(5, 25).all()
