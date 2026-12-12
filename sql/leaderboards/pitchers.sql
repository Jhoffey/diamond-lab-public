-- Pitcher leaderboard: the SQL version of compute_pitcher_pool() in the R
-- site's app.R. Same definitions, same grouping (by pitcher name, as the
-- site does), so the numbers should match the site's Pitchers table.
-- Not here: xBA/xSLG/xwOBA (the R x-stat model) and Stuff/Location/Pitching
-- (the R Stuff+ pipeline); those come from models, not from SQL.
--
-- The season is a bound parameter filled in by sql/leaderboards.py.
WITH p AS (
    SELECT * FROM pitch_events WHERE season = :season
),
base AS (
    SELECT
        pitcher_name                                                   AS pitcher,
        COUNT(*)                                                       AS pitches,
        AVG(CASE WHEN pitch_group = 'Fastball' THEN rel_speed END)     AS fast_velo,
        AVG(extension)                                                 AS extension,
        SUM(is_swing)                                                  AS n_swings,
        SUM(in_zone = 0)                                               AS n_out_zone,
        SUM(is_whiff)                                                  AS n_whiffs,
        SUM(is_swing AND in_zone = 0)                                  AS n_chase
    FROM p
    GROUP BY pitcher_name
),
ip AS (   -- balls in play with a tracked exit velo
    SELECT
        pitcher_name AS pitcher,
        AVG(exit_speed)                                                AS avg_ev,
        AVG(exit_speed >= 95) * 100                                    AS hard_hit_pct,
        AVG(exit_speed >= 98
            AND launch_angle IS NOT NULL
            AND launch_angle >= MAX(26 - (exit_speed - 98), 8)
            AND launch_angle <= CASE WHEN exit_speed < 100 THEN 30 + (exit_speed - 98)
                                     ELSE MIN(33 + (exit_speed - 100) * 17.0 / 16, 50) END
        ) * 100                                                        AS barrel_pct
    FROM p
    WHERE pitch_call = 'InPlay' AND exit_speed IS NOT NULL
    GROUP BY pitcher_name
),
pa AS (   -- completed plate appearances
    SELECT pitcher_name AS pitcher, COUNT(*) AS pa, SUM(is_k) AS so, SUM(is_bb) AS bb
    FROM p
    WHERE is_pa_end = 1
    GROUP BY pitcher_name
)
SELECT
    base.pitcher,
    pa.pa,
    base.pitches,
    ROUND(base.fast_velo, 1)                                          AS fast_velo,
    ROUND(ip.avg_ev, 1)                                               AS avg_ev,
    ROUND(ip.hard_hit_pct, 1)                                         AS hard_hit_pct,
    ROUND(ip.barrel_pct, 1)                                           AS barrel_pct,
    ROUND(100.0 * base.n_chase / NULLIF(base.n_out_zone, 0), 1)       AS chase_pct,
    ROUND(100.0 * base.n_whiffs / NULLIF(base.n_swings, 0), 1)        AS whiff_pct,
    ROUND(100.0 * pa.so / NULLIF(pa.pa, 0), 1)                        AS k_pct,
    ROUND(100.0 * pa.bb / NULLIF(pa.pa, 0), 1)                        AS bb_pct,
    ROUND(base.extension, 2)                                          AS extension
FROM base
LEFT JOIN ip USING (pitcher)
LEFT JOIN pa USING (pitcher)
ORDER BY pa.pa DESC, base.pitcher;
