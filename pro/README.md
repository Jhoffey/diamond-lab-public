# Pro-site builds (R)

These scripts build the MLB, Triple-A, Single-A (Florida State League) and
Arizona Fall League sites from Statcast data converted to TrackMan columns by
`etl/statcast_to_trackman.py`. They reuse the college pipeline, so each level
gets its own Stuff+, Location+ and Pitching+ models, graded on its own scale.

| File | What it does |
|---|---|
| `build_pro.R` | Reads each level's converted seasons, trains or loads the level's models, writes the site data. The Fall League (about 25k pitches a season) is pooled with Triple-A and scored on the Triple-A scale. |
| `make_pro_app.R` | Generates each level's Shiny app from the college app. |
| `pro_team_names.R` | Team names for every pro level. |
| `make_hf_spaces.R` | Packages a site for hosting. |

Set `DC2_ROOT` to the folder that holds the college app and the `pro/` data.
