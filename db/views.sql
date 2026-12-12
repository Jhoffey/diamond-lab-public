-- diamond-lab analysis views
--
-- The three base tables store facts once. These views add the baseball on
-- top: swing/whiff/zone flags per pitch, then season lines per pitcher,
-- per pitch type and per hitter. Definitions match the R site (FanGraphs
-- plate discipline, zone |side| <= 0.83 ft and 1.5-3.5 ft high, hard hit =
-- 95+ mph EV).
--
-- The v_* views compute on the fly. etl/summaries.py copies the season
-- ones into real tables (pitcher_games, pitcher_season, pitch_type_season,
-- batter_season)
-- after each load, because aggregating 1.5M pitches on every query is slow.
--
-- Every percentage is 0-100, rounded to one decimal.

DROP VIEW IF EXISTS pitch_events;
CREATE VIEW pitch_events AS
WITH base AS (
    SELECT
        p.*,
        g.game_date, g.season, g.level, g.home_team, g.away_team,
        pp.name AS pitcher_name,
        bp.name AS batter_name,
        pc.conference AS pitcher_conference,
        bc.conference AS batter_conference,
        CASE
            WHEN p.tagged_pitch_type IS NULL
              OR p.tagged_pitch_type IN ('Undefined', 'Other', '') THEN p.auto_pitch_type
            ELSE p.tagged_pitch_type
        END AS pitch_type
    FROM pitches p
    JOIN games g ON g.game_uid = p.game_uid
    LEFT JOIN players pp ON pp.player_id = p.pitcher_id
    LEFT JOIN players bp ON bp.player_id = p.batter_id
    LEFT JOIN team_seasons pc ON pc.team_code = p.pitcher_team AND pc.season = g.season
    LEFT JOIN team_seasons bc ON bc.team_code = p.batter_team  AND bc.season = g.season
)
SELECT
    base.*,
    CASE
        WHEN pitch_type IN ('Fastball', 'FourSeamFastBall', 'Four-Seam', 'Sinker',
                            'TwoSeamFastBall', 'OneSeamFastBall') THEN 'Fastball'
        WHEN pitch_type IN ('Slider', 'Sweeper', 'Curveball', 'Cutter', 'Slurve',
                            'KnuckleCurve', 'Knuckle Curve') THEN 'Breaking'
        WHEN pitch_type IN ('ChangeUp', 'Changeup', 'Splitter', 'Knuckleball') THEN 'Offspeed'
        ELSE NULL
    END AS pitch_group,
    (pitch_call IN ('StrikeSwinging', 'InPlay') OR pitch_call LIKE 'Foul%')       AS is_swing,
    (pitch_call = 'StrikeSwinging')                                               AS is_whiff,
    (pitch_call IN ('StrikeCalled', 'StrikeSwinging'))                            AS is_csw,
    CASE WHEN plate_loc_side IS NULL OR plate_loc_height IS NULL THEN NULL
         ELSE (ABS(plate_loc_side) <= 0.83 AND plate_loc_height BETWEEN 1.5 AND 3.5)
    END                                                                           AS in_zone,
    (pitch_call = 'InPlay')                                                       AS is_bip,
    (korbb IN ('Strikeout', 'Walk') OR pitch_call IN ('InPlay', 'HitByPitch'))    AS is_pa_end,
    (korbb = 'Strikeout')                                                         AS is_k,
    (korbb = 'Walk')                                                              AS is_bb,
    (pitch_call = 'HitByPitch')                                                   AS is_hbp,
    (pitch_call = 'InPlay' AND play_result IN ('Single', 'Double', 'Triple', 'HomeRun')) AS is_hit,
    CASE WHEN pitch_call <> 'InPlay' THEN 0
         WHEN play_result = 'Single' THEN 1 WHEN play_result = 'Double' THEN 2
         WHEN play_result = 'Triple' THEN 3 WHEN play_result = 'HomeRun' THEN 4
         ELSE 0 END                                                               AS total_bases,
    CASE WHEN pitch_call = 'InPlay' AND exit_speed IS NOT NULL
         THEN exit_speed >= 95 END                                                AS is_hard_hit
FROM base;


-- One row per pitcher per game. started = threw his team's first pitch.
DROP VIEW IF EXISTS v_pitcher_games;
CREATE VIEW v_pitcher_games AS
WITH firsts AS (
    SELECT game_uid, pitcher_team, pitcher_id
    FROM (
        SELECT game_uid, pitcher_team, pitcher_id,
               ROW_NUMBER() OVER (PARTITION BY game_uid, pitcher_team ORDER BY pitch_no) AS rn
        FROM pitches
    )
    WHERE rn = 1
)
SELECT
    e.game_uid, e.game_date, e.season, e.pitcher_id, e.pitcher_name, e.pitcher_team,
    MAX(e.pitcher_conference)                          AS conference,
    MAX(f.pitcher_id IS NOT NULL)                      AS started,
    COUNT(*)                                           AS pitches,
    SUM(e.is_pa_end)                                   AS batters_faced,
    SUM(e.is_k)                                        AS strikeouts,
    SUM(e.is_bb)                                       AS walks,
    SUM(e.is_hit)                                      AS hits_allowed,
    SUM(COALESCE(e.runs_scored, 0))                    AS runs_allowed,
    SUM(e.is_k) + SUM(COALESCE(e.outs_on_play, 0))     AS outs_recorded
FROM pitch_events e
LEFT JOIN firsts f
       ON f.game_uid = e.game_uid AND f.pitcher_team = e.pitcher_team AND f.pitcher_id = e.pitcher_id
GROUP BY e.game_uid, e.pitcher_id;


-- One row per pitcher per season per team.
DROP VIEW IF EXISTS v_pitcher_season;
CREATE VIEW v_pitcher_season AS
WITH g AS (
    SELECT pitcher_id, season, pitcher_team,
           COUNT(*) AS games, SUM(started) AS games_started
    FROM v_pitcher_games
    GROUP BY pitcher_id, season, pitcher_team
),
s AS (
    SELECT
        pitcher_id, season, pitcher_team,
        MAX(pitcher_name)                                      AS pitcher_name,
        MAX(pitcher_conference)                                AS conference,
        MAX(pitcher_throws)                                    AS throws,
        COUNT(*)                                               AS pitches,
        SUM(is_pa_end)                                         AS batters_faced,
        SUM(is_k)                                              AS strikeouts,
        SUM(is_bb)                                             AS walks,
        SUM(is_hit)                                            AS hits_allowed,
        SUM(COALESCE(runs_scored, 0))                          AS runs_allowed,
        SUM(is_k) + SUM(COALESCE(outs_on_play, 0))             AS outs_recorded,
        SUM(is_swing) AS swings, SUM(is_whiff) AS whiffs, SUM(is_csw) AS csw,
        SUM(in_zone) AS zone_pitches, COUNT(in_zone) AS located,
        SUM(CASE WHEN in_zone = 0 THEN is_swing END)           AS chases,
        AVG(CASE WHEN pitch_group = 'Fastball' THEN rel_speed END) AS fb_velo,
        MAX(rel_speed)                                         AS max_velo,
        AVG(CASE WHEN is_bip THEN exit_speed END)              AS avg_ev_against,
        AVG(is_hard_hit)                                       AS hard_hit_rate,
        SUM(is_pa_end) - SUM(is_bb) - SUM(is_hbp)
            - COALESCE(SUM(play_result = 'Sacrifice'), 0)     AS at_bats_against
    FROM pitch_events
    GROUP BY pitcher_id, season, pitcher_team
)
SELECT
    s.pitcher_id, s.pitcher_name, s.season, s.pitcher_team AS team, s.conference, s.throws,
    g.games, g.games_started,
    CASE WHEN g.games_started * 2 >= g.games THEN 'SP' ELSE 'RP' END    AS role,
    s.pitches, s.batters_faced, s.strikeouts, s.walks, s.hits_allowed, s.runs_allowed,
    ROUND(s.outs_recorded / 3.0, 1)                                     AS innings,
    ROUND(27.0 * s.runs_allowed / NULLIF(s.outs_recorded, 0), 2)        AS ra9,
    ROUND(100.0 * s.strikeouts / NULLIF(s.batters_faced, 0), 1)         AS k_pct,
    ROUND(100.0 * s.walks / NULLIF(s.batters_faced, 0), 1)              AS bb_pct,
    ROUND(100.0 * (s.strikeouts - s.walks) / NULLIF(s.batters_faced, 0), 1) AS k_minus_bb_pct,
    ROUND(100.0 * s.whiffs / NULLIF(s.swings, 0), 1)                    AS whiff_pct,
    ROUND(100.0 * s.chases / NULLIF(s.located - s.zone_pitches, 0), 1)  AS chase_pct,
    ROUND(100.0 * s.zone_pitches / NULLIF(s.located, 0), 1)             AS zone_pct,
    ROUND(100.0 * s.csw / NULLIF(s.pitches, 0), 1)                      AS csw_pct,
    ROUND(1.0 * s.hits_allowed / NULLIF(s.at_bats_against, 0), 3)       AS opp_avg,
    ROUND(s.fb_velo, 1)                                                 AS fb_velo,
    ROUND(s.max_velo, 1)                                                AS max_velo,
    ROUND(s.avg_ev_against, 1)                                          AS avg_ev_against,
    ROUND(100.0 * s.hard_hit_rate, 1)                                   AS hard_hit_pct_against
FROM s
JOIN g USING (pitcher_id, season, pitcher_team);


-- One row per pitcher per season per pitch type: the arsenal table.
DROP VIEW IF EXISTS v_pitch_type_season;
CREATE VIEW v_pitch_type_season AS
WITH t AS (
    SELECT
        pitcher_id, season, pitcher_team, pitch_type,
        MAX(pitch_group) AS pitch_group,
        MAX(pitcher_name) AS pitcher_name, MAX(pitcher_conference) AS conference,
        MAX(pitcher_throws) AS throws,
        COUNT(*) AS pitches,
        AVG(rel_speed) AS avg_velo, MAX(rel_speed) AS max_velo,
        AVG(spin_rate) AS avg_spin, AVG(induced_vert_break) AS avg_ivb,
        AVG(horz_break) AS avg_hb, AVG(vert_appr_angle) AS avg_vaa,
        AVG(rel_height) AS avg_rel_height, AVG(rel_side) AS avg_rel_side,
        AVG(extension) AS avg_extension,
        SUM(is_swing) AS swings, SUM(is_whiff) AS whiffs, SUM(is_csw) AS csw,
        SUM(in_zone) AS zone_pitches, COUNT(in_zone) AS located,
        SUM(CASE WHEN in_zone = 0 THEN is_swing END) AS chases,
        AVG(CASE WHEN is_bip THEN exit_speed END) AS avg_ev,
        AVG(is_hard_hit) AS hard_hit_rate
    FROM pitch_events
    WHERE pitch_type IS NOT NULL
    GROUP BY pitcher_id, season, pitcher_team, pitch_type
)
SELECT
    pitcher_id, pitcher_name, season, pitcher_team AS team, conference, throws,
    pitch_type, pitch_group, pitches,
    ROUND(100.0 * pitches / SUM(pitches) OVER (PARTITION BY pitcher_id, season, pitcher_team), 1) AS usage_pct,
    ROUND(avg_velo, 1) AS avg_velo, ROUND(max_velo, 1) AS max_velo,
    ROUND(avg_spin, 0) AS avg_spin, ROUND(avg_ivb, 1) AS avg_ivb, ROUND(avg_hb, 1) AS avg_hb,
    ROUND(avg_vaa, 2) AS avg_vaa, ROUND(avg_rel_height, 2) AS avg_rel_height,
    ROUND(avg_rel_side, 2) AS avg_rel_side, ROUND(avg_extension, 2) AS avg_extension,
    ROUND(100.0 * whiffs / NULLIF(swings, 0), 1) AS whiff_pct,
    ROUND(100.0 * chases / NULLIF(located - zone_pitches, 0), 1) AS chase_pct,
    ROUND(100.0 * zone_pitches / NULLIF(located, 0), 1) AS zone_pct,
    ROUND(100.0 * csw / NULLIF(pitches, 0), 1) AS csw_pct,
    ROUND(avg_ev, 1) AS avg_ev, ROUND(100.0 * hard_hit_rate, 1) AS hard_hit_pct
FROM t;


-- One row per hitter per season per team.
DROP VIEW IF EXISTS v_batter_season;
CREATE VIEW v_batter_season AS
WITH s AS (
    SELECT
        batter_id, season, batter_team,
        MAX(batter_name) AS batter_name, MAX(batter_conference) AS conference,
        CASE WHEN COUNT(DISTINCT batter_side) > 1 THEN 'Switch' ELSE MAX(batter_side) END AS bats,
        COUNT(DISTINCT game_uid) AS games,
        COUNT(*) AS pitches_seen,
        SUM(is_pa_end) AS pa,
        SUM(is_pa_end) - SUM(is_bb) - SUM(is_hbp) - COALESCE(SUM(play_result = 'Sacrifice'), 0) AS ab,
        SUM(is_hit) AS hits,
        SUM(is_bip AND play_result = 'Double') AS doubles,
        SUM(is_bip AND play_result = 'Triple') AS triples,
        SUM(is_bip AND play_result = 'HomeRun') AS home_runs,
        SUM(total_bases) AS total_bases,
        SUM(is_bb) AS walks, SUM(is_k) AS strikeouts, SUM(is_hbp) AS hbp,
        SUM(is_swing) AS swings, SUM(is_whiff) AS whiffs,
        SUM(in_zone) AS zone_pitches, COUNT(in_zone) AS located,
        SUM(CASE WHEN in_zone = 0 THEN is_swing END) AS chases,
        SUM(CASE WHEN in_zone = 1 THEN is_swing END) AS zone_swings,
        SUM(CASE WHEN in_zone = 1 THEN is_whiff END) AS zone_whiffs,
        AVG(CASE WHEN is_bip THEN exit_speed END) AS avg_ev,
        MAX(CASE WHEN is_bip THEN exit_speed END) AS max_ev,
        AVG(CASE WHEN is_bip THEN launch_angle END) AS avg_la,
        AVG(is_hard_hit) AS hard_hit_rate,
        SUM(is_bip) AS bip,
        SUM(is_bip AND tagged_hit_type = 'GroundBall') AS gb,
        SUM(is_bip AND tagged_hit_type = 'LineDrive') AS ld,
        SUM(is_bip AND tagged_hit_type IN ('FlyBall', 'Popup')) AS fb
    FROM pitch_events
    WHERE batter_id IS NOT NULL
    GROUP BY batter_id, season, batter_team
)
SELECT
    batter_id, batter_name, season, batter_team AS team, conference, bats, games, pitches_seen,
    pa, ab, hits, doubles, triples, home_runs, walks, strikeouts, hbp,
    ROUND(1.0 * hits / NULLIF(ab, 0), 3) AS avg,
    ROUND(1.0 * (hits + walks + hbp) / NULLIF(pa, 0), 3) AS obp,
    ROUND(1.0 * total_bases / NULLIF(ab, 0), 3) AS slg,
    ROUND(1.0 * (hits + walks + hbp) / NULLIF(pa, 0) + 1.0 * total_bases / NULLIF(ab, 0), 3) AS ops,
    ROUND(100.0 * strikeouts / NULLIF(pa, 0), 1) AS k_pct,
    ROUND(100.0 * walks / NULLIF(pa, 0), 1) AS bb_pct,
    ROUND(100.0 * swings / NULLIF(pitches_seen, 0), 1) AS swing_pct,
    ROUND(100.0 * chases / NULLIF(located - zone_pitches, 0), 1) AS chase_pct,
    ROUND(100.0 * whiffs / NULLIF(swings, 0), 1) AS whiff_pct,
    ROUND(100.0 * (zone_swings - zone_whiffs) / NULLIF(zone_swings, 0), 1) AS z_contact_pct,
    ROUND(avg_ev, 1) AS avg_ev, ROUND(max_ev, 1) AS max_ev, ROUND(avg_la, 1) AS avg_la,
    ROUND(100.0 * hard_hit_rate, 1) AS hard_hit_pct,
    ROUND(100.0 * gb / NULLIF(bip, 0), 1) AS gb_pct,
    ROUND(100.0 * ld / NULLIF(bip, 0), 1) AS ld_pct,
    ROUND(100.0 * fb / NULLIF(bip, 0), 1) AS fb_pct
FROM s;
