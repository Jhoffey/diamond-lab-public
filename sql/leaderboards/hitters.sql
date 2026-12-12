-- Hitter leaderboard: the SQL version of compute_hitter_pool() in the R
-- site's app.R. Same definitions and grouping (by batter name). Not here:
-- the x-stats, which come from the R x-stat model.
--
-- Note ZoneP: the site computes it as 100 - out-of-zone / ALL pitches, so
-- untracked pitches count as in the zone. Kept that way to match.
WITH p AS (
    SELECT * FROM pitch_events WHERE season = :season AND batter_name IS NOT NULL
),
base AS (
    SELECT
        batter_name                                AS batter,
        COUNT(*)                                   AS pitches,
        SUM(is_swing)                              AS n_swings,
        SUM(in_zone = 0)                           AS n_out_zone,
        SUM(is_whiff)                              AS n_whiffs,
        SUM(is_swing AND in_zone = 0)              AS n_chase
    FROM p
    GROUP BY batter_name
),
ip AS (
    SELECT
        batter_name AS batter,
        AVG(exit_speed)                            AS avg_ev,
        AVG(distance)                              AS avg_dist,
        AVG(exit_speed >= 95) * 100                AS hard_hit_pct,
        AVG(exit_speed >= 98
            AND launch_angle IS NOT NULL
            AND launch_angle >= MAX(26 - (exit_speed - 98), 8)
            AND launch_angle <= CASE WHEN exit_speed < 100 THEN 30 + (exit_speed - 98)
                                     ELSE MIN(33 + (exit_speed - 100) * 17.0 / 16, 50) END
        ) * 100                                    AS barrel_pct,
        AVG(CASE WHEN launch_angle IS NOT NULL
                 THEN launch_angle BETWEEN 8 AND 32 END) * 100 AS sweet_spot_pct
    FROM p
    WHERE pitch_call = 'InPlay' AND exit_speed IS NOT NULL
    GROUP BY batter_name
),
pa AS (
    SELECT
        batter_name AS batter,
        COUNT(*)                                   AS pa,
        SUM(is_bb)                                 AS bb,
        SUM(is_hbp)                                AS hbp,
        SUM(play_result = 'Sacrifice')             AS sac,
        SUM(is_hit)                                AS hits,
        SUM(total_bases)                           AS tb,
        SUM(is_k)                                  AS so
    FROM p
    WHERE is_pa_end = 1
    GROUP BY batter_name
)
SELECT
    base.batter,
    pa.pa,
    base.pitches,
    ROUND(ip.avg_ev, 1)                                                   AS avg_ev,
    ROUND(ip.avg_dist, 1)                                                 AS avg_dist,
    ROUND(ip.hard_hit_pct, 1)                                             AS hard_hit_pct,
    ROUND(ip.barrel_pct, 1)                                               AS barrel_pct,
    ROUND(ip.sweet_spot_pct, 1)                                           AS sweet_spot_pct,
    ROUND(100 - 100.0 * base.n_out_zone / NULLIF(base.pitches, 0), 1)     AS zone_pct,
    ROUND(100.0 * base.n_chase / NULLIF(base.n_out_zone, 0), 1)           AS chase_pct,
    ROUND(100.0 * base.n_whiffs / NULLIF(base.n_swings, 0), 1)            AS whiff_pct,
    ROUND(100.0 * pa.so / NULLIF(pa.pa, 0), 1)                            AS k_pct,
    ROUND(100.0 * pa.bb / NULLIF(pa.pa, 0), 1)                            AS bb_pct,
    ROUND(1.0 * pa.hits / NULLIF(pa.pa - pa.bb - pa.hbp - pa.sac, 0), 3)  AS avg,
    ROUND(1.0 * (pa.hits + pa.bb + pa.hbp) / NULLIF(pa.pa, 0)
          + 1.0 * pa.tb / NULLIF(pa.pa - pa.bb - pa.hbp - pa.sac, 0), 3)  AS ops
FROM base
LEFT JOIN ip USING (batter)
LEFT JOIN pa USING (batter)
ORDER BY pa.pa DESC, base.batter;
