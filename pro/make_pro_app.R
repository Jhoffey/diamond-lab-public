# ============================================================
# make_pro_app.R — refresh the pro (MLB / Triple-A) site's app code
#   Rscript make_pro_app.R
# Copies the app CODE (never data, and never redeploy.ps1, which pushes to
# d1dashboard) from deploy_d1dashboard_logos into pro\app, then applies the
# pro changes below to those COPIES. Nothing in the college folders changes.
# Rerun it after college app updates so the pro site gets them too.
# ============================================================
DC2 <- Sys.getenv("DC2_ROOT", file.path(Sys.getenv("USERPROFILE", path.expand("~")), "OneDrive", "Documents", "DiamondCloud2"))
SRC <- Sys.getenv("APP_SRC", file.path(DC2, "deploy_d1dashboard_logos"))
OVR <- file.path(DC2, "pro", "scripts", "pro_app")
# Two separate sites, one per level, plus the combined one (pro\app, which
# build_pro.R also uses as its model folder):
SITES <- list(
  list(dir = file.path(DC2, "pro", "app_mlb"), name = "MLB",      long = "MLB"),
  list(dir = file.path(DC2, "pro", "app_aaa"), name = "Triple-A", long = "Triple-A"),
  list(dir = file.path(DC2, "pro", "app_a"),   name = "Single-A", long = "Single-A (Florida State League)"),
  list(dir = file.path(DC2, "pro", "app_afl"), name = "Fall League", long = "Arizona Fall League",
       note = " (Stuff+, Location+, Pitching+ and xStats are on the Triple-A scale: 100 = average Triple-A pitch)"),
  list(dir = file.path(DC2, "pro", "app"),     name = "MLB & Triple-A", long = "MLB and Triple-A"))
code <- list.files(SRC, pattern = "[.]R$|^player_name_aliases[.]csv$")

for (site in SITES) {
DST <- site$dir
dir.create(DST, recursive = TRUE, showWarnings = FALSE)
file.copy(file.path(SRC, code), DST, overwrite = TRUE)
if (dir.exists(file.path(SRC, "www"))) file.copy(file.path(SRC, "www"), DST, recursive = TRUE, overwrite = TRUE)

# exact text swap in a pro copy; stops if the college code changed under it
patch <- function(file, old, new) {
  f <- file.path(DST, file); x <- paste(readLines(f, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  n <- lengths(regmatches(x, gregexpr(old, x, fixed = TRUE)))
  if (n != 1) stop(file, ": expected the text once, found it ", n, " times -- update make_pro_app.R:\n  ", old)
  writeLines(sub(old, new, x, fixed = TRUE), f, useBytes = TRUE)
}

# 1. No Draft tab (college draft data)
file.copy(file.path(OVR, "draft_page.R"), DST, overwrite = TRUE)
# 1b. No Projections tab (college draft/portal boards; needs projections.rds)
file.copy(file.path(OVR, "projections_page.R"), DST, overwrite = TRUE)
# 2. MLB, Triple-A, Single-A and Fall League team names
cat("\n", readLines(file.path(OVR, "pro_team_names.R")), sep = "\n", file = file.path(DST, "team_names.R"), append = TRUE)
# 3. Player names are already one-per-MLB-ID (duplicates carry their ID), and
#    pros change teams mid-season, so skip the college name merging and the
#    "same name on two teams = two players" split
patch("build_player_pages.R",
      'if (all(c("Pitcher", "Batter") %in% names(raw))) {',
      'if (FALSE) {  # pro: names are unique per MLB player ID')
patch("build_player_pages.R",
      'if (all(c("Pitcher", "Batter", "PitcherTeam", "BatterTeam", "Date") %in% names(raw))) {',
      'if (FALSE) {  # pro: players change teams mid-season')
# 4. Header line on the About page
patch("app.R", '"D1 baseball analytics built on TrackMan pitch-tracking data"',
      paste0('"', site$long, ' analytics built on Statcast pitch-tracking data', if (is.null(site$note)) "" else site$note, '"'))
# 5. Site header and browser-tab title
patch("app.R", '"dc-brand-sub", "D1 Baseball Analytics")', paste0('"dc-brand-sub", "', site$name, ' Analytics")'))
patch("app.R", '"DiamondCloud — D1 Baseball Analytics"', paste0('"DiamondCloud — ', site$name, ' Analytics"'))
# 6. Remaining "D1" wording in the help text (soft: no stop if the text moved)
for (f in c("app.R", "player_page.R", "savant_pages.R", "teams_page.R", "view_upgrades.R")) {
  fp <- file.path(DST, f); if (!file.exists(fp)) next
  x <- readLines(fp, warn = FALSE, encoding = "UTF-8")
  x <- gsub("D1 Baseball Analytics", paste(site$name, "Analytics"), x, fixed = TRUE)
  x <- gsub("D1 baseball leaderboards from TrackMan data", paste(site$name, "leaderboards from Statcast data"), x, fixed = TRUE)
  x <- gsub("\\bD1 averages?\\b", "league average", x, perl = TRUE)
  x <- gsub("D1 umpires", "umpires", x, fixed = TRUE)
  x <- gsub("every D1 pitch", paste("every", site$name, "pitch"), x, fixed = TRUE)
  x <- gsub("Every D1 team and player in our TrackMan data", paste("Every", site$name, "team and player in our Statcast data"), x, fixed = TRUE)
  x <- gsub(" D1 season", paste0(" ", site$name, " season"), x, fixed = TRUE)
  x <- gsub("Around D1", paste("Around", site$name), x, fixed = TRUE)
  x <- gsub("D1 avg", "Lg avg", x, fixed = TRUE)
  x <- gsub("vs D1 with", "vs league with", x, fixed = TRUE)
  x <- gsub("\\bD1 (pitchers|pitches|players|hitters|catchers|batters)\\b", paste(site$name, "\\1"), x, perl = TRUE)
  writeLines(x, fp, useBytes = TRUE)
}
cat(site$name, "site code refreshed in", DST, ":", length(code), "files + pro changes\n")
}
