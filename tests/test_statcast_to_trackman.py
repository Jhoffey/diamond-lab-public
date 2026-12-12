"""Tests for etl/statcast_to_trackman.py, on small hand-made Statcast rows."""
import numpy as np
import pandas as pd

from etl.statcast_to_trackman import convert, detect_format, last_first

# A 92 mph RHP four-seamer: ~16" IVB, ~8" arm-side run, typical 9-parameter fit
FB = dict(vx0=6.5, vy0=-134.0, vz0=-5.5, ax=-12.0, ay=29.0, az=-14.0,
          release_speed=92.0, release_spin_rate=2300, spin_axis=210,
          release_pos_x=-1.9, release_pos_z=5.8, release_extension=6.3,
          plate_x=0.3, plate_z=2.6, sz_top=3.4, sz_bot=1.6, pitch_type="FF")


def savant_pa():
    base = dict(game_pk=1, game_date="2024-06-01", game_type="R", at_bat_number=1,
                inning=1, inning_topbot="Top", home_team="NYY", away_team="BOS",
                batter=10, pitcher=20, player_name="Cole, Gerrit", stand="L", p_throws="R",
                outs_when_up=0, bat_score=0, post_bat_score=0, events=np.nan,
                des="Rafael Devers strikes out swinging.", **FB)
    rows = [
        dict(base, pitch_number=1, balls=0, strikes=0, description="ball"),
        dict(base, pitch_number=2, balls=1, strikes=0, description="called_strike"),
        dict(base, pitch_number=3, balls=1, strikes=1, description="foul"),
        dict(base, pitch_number=4, balls=1, strikes=2, description="swinging_strike", events="strikeout"),
    ]
    return pd.DataFrame(rows)


def statsapi_pa():
    # Stats API: count AFTER the pitch, pitch-call codes in `type`, movement in inches
    df = savant_pa().drop(columns=["description", "events"]).rename(columns={"inning_topbot": "inning_top_bot"})
    df["balls"] = [1, 1, 1, 1]
    df["strikes"] = [0, 1, 2, 3]
    df["type"] = ["B", "C", "F", "S"]
    df["player_name"] = "Gerrit Cole"
    return df


def test_detects_both_formats():
    assert detect_format(savant_pa()) == "savant"
    assert detect_format(statsapi_pa()) == "statsapi"


def test_savant_pitch_calls_counts_and_strikeout():
    out = convert(savant_pa(), "MLB")
    assert out["PitchCall"].tolist() == ["BallCalled", "StrikeCalled", "FoulBallNotFieldable", "StrikeSwinging"]
    assert out["Balls"].tolist() == [0, 1, 1, 1]
    assert out["Strikes"].tolist() == [0, 0, 1, 2]
    assert out["KorBB"].tolist()[-1] == "Strikeout"
    assert out["PitcherThrows"].iloc[0] == "Right" and out["BatterSide"].iloc[0] == "Left"
    assert out["PitcherTeam"].iloc[0] == "NYY" and out["BatterTeam"].iloc[0] == "BOS"


def test_statsapi_count_is_shifted_to_before_the_pitch():
    out = convert(statsapi_pa(), "AAA")
    assert out["Balls"].tolist() == [0, 1, 1, 1]
    assert out["Strikes"].tolist() == [0, 0, 1, 2]
    assert out["Pitcher"].iloc[0] == "Cole, Gerrit"


def test_movement_and_release_use_trackman_signs():
    out = convert(savant_pa(), "MLB").iloc[0]
    assert 14 < out["InducedVertBreak"] < 20          # rising fastball
    assert out["HorzBreak"] > 5                        # arm side is + for a RHP
    assert out["RelSide"] > 0                          # RHP releases on the + side
    assert -7 < out["VertApprAngle"] < -3


def test_batter_name_comes_from_pa_text():
    out = convert(savant_pa(), "MLB")
    assert out["Batter"].iloc[0] == "Devers, Rafael"   # a name, never a bare number


def test_last_first():
    s = last_first(pd.Series(["Luis Robert Jr.", "Cole, Gerrit", "Ichiro"]))
    assert s.tolist() == ["Robert Jr., Luis", "Cole, Gerrit", "Ichiro"]
