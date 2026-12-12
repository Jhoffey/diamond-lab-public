-- diamond-lab database schema
--
-- Your season CSV is one wide table with ~170 columns, and every row repeats
-- the game's date, teams and stadium, and the pitcher's and batter's names.
-- A database splits that into tables so each fact is stored ONCE:
--
--   games    one row per game
--   players  one row per TrackMan player id
--   pitches  one row per pitch, pointing at a game and two players
--   team_seasons  one row per team per season, with its conference
--
-- To get the wide view back you JOIN them. That is milestone 3.

CREATE TABLE IF NOT EXISTS games (
    game_uid     TEXT PRIMARY KEY,   -- TrackMan GameUID
    game_date    DATE NOT NULL,
    season       INTEGER NOT NULL,
    home_team    TEXT,
    away_team    TEXT,
    stadium      TEXT,
    level        TEXT                -- 'D1' now; 'MLB'/'AAA' once Statcast arrives
);

CREATE TABLE IF NOT EXISTS players (
    player_id    TEXT PRIMARY KEY,   -- TrackMan PitcherId / BatterId
    name         TEXT NOT NULL       -- "Last, First" as TrackMan writes it
);

CREATE TABLE IF NOT EXISTS pitches (
    pitch_uid          TEXT PRIMARY KEY,                      -- TrackMan PitchUID
    game_uid           TEXT NOT NULL REFERENCES games(game_uid),
    pitcher_id         TEXT NOT NULL REFERENCES players(player_id),
    batter_id          TEXT REFERENCES players(player_id),
    pitcher_team       TEXT,
    batter_team        TEXT,
    pitcher_throws     TEXT,     -- 'Right' / 'Left'
    batter_side        TEXT,     -- 'Right' / 'Left'

    -- situation
    pitch_no           INTEGER,
    pitch_of_pa        INTEGER,  -- 1 = first pitch of the plate appearance
    inning             INTEGER,
    top_bottom         TEXT,
    outs               INTEGER,
    balls              INTEGER,
    strikes            INTEGER,

    -- what happened
    tagged_pitch_type  TEXT,
    auto_pitch_type    TEXT,
    pitch_call         TEXT,     -- StrikeCalled, BallCalled, StrikeSwinging, FoulBall, InPlay...
    korbb              TEXT,
    play_result        TEXT,
    tagged_hit_type    TEXT,     -- GroundBall, LineDrive, FlyBall, Popup, Bunt
    outs_on_play       INTEGER,
    runs_scored        INTEGER,

    -- pitch shape and release
    rel_speed          REAL,
    spin_rate          REAL,
    spin_axis          REAL,
    induced_vert_break REAL,
    horz_break         REAL,
    rel_height         REAL,
    rel_side           REAL,
    extension          REAL,
    vert_appr_angle    REAL,

    -- location
    plate_loc_height   REAL,
    plate_loc_side     REAL,

    -- batted ball
    exit_speed         REAL,
    launch_angle       REAL,
    distance           REAL
);

CREATE TABLE IF NOT EXISTS team_seasons (
    team_code    TEXT NOT NULL,      -- TrackMan team code, e.g. 'GCU_ANT'
    season       INTEGER NOT NULL,
    conference   TEXT,               -- short name: 'SEC', 'ACC', 'Big 12'...
    PRIMARY KEY (team_code, season)
);

-- Indexes make the lookups you will do most often fast.
CREATE INDEX IF NOT EXISTS idx_pitches_pitcher ON pitches(pitcher_id);
CREATE INDEX IF NOT EXISTS idx_pitches_batter  ON pitches(batter_id);
CREATE INDEX IF NOT EXISTS idx_pitches_game    ON pitches(game_uid);
