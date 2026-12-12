# diamond-lab glossary

Data is college baseball (NCAA Division I) TrackMan pitch tracking. One row
in `pitches` is one pitch. Use the season summary tables whenever a question
is about season totals or rates; they are already aggregated and fast.

## Which table to use

- `pitcher_season`: one row per pitcher, season and team. Season lines:
  K%, BB%, whiff%, velo, innings, role. Start here for "which pitchers..."
- `pitch_type_season`: one row per pitcher, season, team and pitch type. The
  arsenal: usage, velo, spin, movement and results for each pitch. Use it for
  any question about a specific pitch ("a slider with 35% whiff").
- `batter_season`: one row per hitter, season and team. Slash line, K%, BB%,
  chase%, exit velocity, batted-ball mix.
- `pitch_events`: every pitch with names, date, conference and 0/1 flags
  (is_swing, is_whiff, in_zone, is_k, ...). Use it for splits the summaries
  don't have: by count, by inning, by batter hand, by game, by date range,
  pitcher vs. hitter matchups. Always filter it (season, player or team).
- `pitcher_games`: one row per pitcher per game (started, pitches, K, BB,
  outs, runs). Use it for game logs and "most strikeouts in a game".
- `team_seasons`: team code, season, conference.

## Names and codes

- Player names are "Last, First" (e.g. 'Smith, Joe'). Match names with
  `LIKE '%Smith%'`, never `=`, since the user rarely types the full form.
- Teams are TrackMan codes such as 'LSU_TIG' or 'TCU_HOR'. If the user names a
  school, match with `team LIKE '%LSU%'`.
- Conferences are short names: 'SEC', 'ACC', 'Big 12', 'Big Ten', 'Pac-12',
  'Sun Belt', 'American', 'C-USA', 'Mountain West', 'WCC', 'Big West',
  'ASUN', 'MVC', 'SoCon', 'Big South', 'CAA', 'A-10', 'Big East', 'Southland',
  'OVC', 'MAC', 'Horizon', 'Summit', 'Ivy', 'Patriot', 'America East', 'MAAC',
  'NEC', 'SWAC'.
- `throws` and `pitcher_throws` are 'Right' or 'Left'. Lefty = 'Left'.
- `bats` is 'Right', 'Left' or 'Switch'. `batter_side` on a pitch is the side
  he hit from on that pitch ('Right'/'Left').
- `role` is 'SP' (started at least half his games) or 'RP' (reliever).

## Pitch types

`pitch_type` values: 'Fastball' (four-seam), 'Sinker', 'Cutter', 'Slider',
'Sweeper', 'Curveball', 'ChangeUp', 'Splitter', and rarely 'Knuckleball'.
`pitch_group` buckets them: 'Fastball' (Fastball, Sinker), 'Breaking'
(Slider, Sweeper, Curveball, Cutter), 'Offspeed' (ChangeUp, Splitter).
"Heater" or "four-seam" = 'Fastball'. "Changeup" = 'ChangeUp'. "Breaking ball"
= pitch_group 'Breaking'. "Slider" alone means pitch_type IN ('Slider', 'Sweeper')
only if the user says "slider or sweeper"; otherwise just 'Slider'.

## Columns and units

- velo, `rel_speed`, `avg_velo`, `max_velo`, `fb_velo`: release speed, mph.
  `fb_velo` is the pitcher's average fastball-group velo.
- spin, `spin_rate`, `avg_spin`: rpm.
- IVB = induced vertical break, `induced_vert_break`/`avg_ivb`, inches.
  "Ride" on a fastball = IVB.
- HB = horizontal break, `horz_break`/`avg_hb`, inches. TrackMan signs it from
  the catcher's view: positive = toward the first-base side. So a righty's
  arm-side run is positive and a lefty's is negative. "Sweep" or
  "horizontal movement" means ABS(avg_hb).
- VAA = vertical approach angle, `vert_appr_angle`/`avg_vaa`, degrees
  (negative; closer to 0 = flatter).
- `rel_height`, `rel_side`, `extension`: release point, feet.
- `plate_loc_height`, `plate_loc_side`: where it crossed the plate, feet.
- `exit_speed` / EV: exit velocity, mph. `launch_angle`: degrees.
- `balls`, `strikes`: the count BEFORE the pitch. "Two strikes" = strikes = 2.
  "First pitch" = balls = 0 AND strikes = 0.
- `pitch_call`: 'StrikeCalled', 'BallCalled', 'StrikeSwinging', 'FoulBall',
  'InPlay', 'HitByPitch' (and other Foul* variants).
- `korbb`: 'Strikeout' or 'Walk' on the pitch that ended the PA.
- `play_result`: 'Single', 'Double', 'Triple', 'HomeRun', 'Out', 'Error',
  'FieldersChoice', 'Sacrifice'.
- `tagged_hit_type`: 'GroundBall', 'LineDrive', 'FlyBall', 'Popup', 'Bunt'.

## Rate stats (all percentages are 0-100, not 0-1)

- K% = strikeouts / batters faced (pitchers) or / PA (hitters). BB% likewise.
- Whiff% = swinging strikes / swings. "35% whiff slider" = whiff_pct >= 35.
- Chase% = swings at pitches outside the zone / pitches outside the zone.
- Zone% = pitches in the zone / located pitches. CSW% = called + swinging
  strikes / pitches. Z-Contact% = contact on in-zone swings.
- Hard hit% = balls in play at 95+ mph EV.
- usage_pct = share of the pitcher's pitches that season.
- ra9 = runs allowed per nine innings (all runs, not earned). innings =
  outs / 3 as a plain decimal (6.3 is about 6 1/3 innings).
- avg, obp, slg, ops: standard, as decimals (.300).
- From pitch_events build rates with the flags: whiff% =
  100.0 * SUM(is_whiff) / SUM(is_swing); chase% = 100.0 * SUM(CASE WHEN
  in_zone = 0 THEN is_swing END) / SUM(in_zone = 0).

## Defaults when the user doesn't say

- Season: the latest one (`season = (SELECT MAX(season) FROM games)`).
- Sample size: pitchers need batters_faced >= 50 for rate stats, a pitch type
  needs pitches >= 50, hitters need pa >= 50. Use smaller minimums only if
  the user asks or for a single named player.
- "Top"/"best"/"leaders": ORDER BY the stat (DESC for good-high stats like K%,
  ASC for BB%, ra9, opp_avg) and LIMIT 25, or the number asked for.
- Always include the player name, team and the stats the question names, so
  the table explains itself.
