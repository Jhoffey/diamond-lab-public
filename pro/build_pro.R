# ============================================================
# build_pro.R — the MLB / Triple-A site build (the pro twin of build_pooled.R)
# ------------------------------------------------------------
#   Rscript build_pro.R                 (resumes: finished steps are skipped)
#   set DC_FRESH=yes & Rscript build_pro.R   (redo everything)
#
# Everything lives under DiamondCloud2\pro\ and NOTHING in the college build
# is written to. The college pipeline scripts are reused read-only from
# trackman_server_handoff\pipeline (they only use relative file names).
#
#   pro\seasons\<YEAR>\mlb_trackman.csv, aaa_trackman.csv, fsl_trackman.csv (Single-A FSL),
#        afl_trackman.csv (Arizona Fall League)
#        <- statcast_to_trackman.py (Statcast -> Trackman columns)
#   pro\seasons\<YEAR>\...            per-season pipeline files
#   pro\seasons\models_MLB\, models_AAA\  Stuff+ / Location+ / Pitching+ / xStats
#                                     trained per level on every season, so
#                                     100 = average MLB (or Triple-A) pitch
#   pro\app\                          the pro site (app code + data)
#
# Steps per season: raw -> (no 1.8: MLB's own pitch tags are already clean)
#   2 trim -> [pooled 3, 4, 4b] -> 5 join -> 6 trim -> [pooled 6 xStats]
#   -> 7 join -> 9 final -> re-attach the Statcast-only columns (bat
#   tracking, Level, Savant xStats, per-batter zone) that step 9 trims off
# Then combine seasons and build player pages in pro\app (same
# build_player_pages.R as d1dashboard, copied into pro\app).
# ============================================================
suppressPackageStartupMessages(library(data.table))
say <- function(...) cat(sprintf("[%s] ", format(Sys.time(), "%H:%M:%S")), ..., "\n", sep = "")

DC2_ROOT  <- Sys.getenv("DC2_ROOT", file.path(Sys.getenv("USERPROFILE", path.expand("~")), "OneDrive", "Documents", "DiamondCloud2"))
PRO       <- file.path(DC2_ROOT, "pro")
SEASONS   <- file.path(PRO, "seasons")
# Models are trained separately per level, so on the MLB site 100 = average
# MLB pitch and on the Triple-A site 100 = average Triple-A pitch
LEVELS    <- c("MLB", "AAA", "A", "AFL")   # A = Single-A Florida State League, AFL = Arizona Fall League
# The Fall League is too small (~25k pitches a season) for models of its own,
# so its pitches go into the Triple-A pool: AFL Stuff+ / Pitching+ / xStats are
# on the Triple-A scale (100 = average Triple-A pitch). AFL is ~3% of that pool.
MODEL_OF  <- c(MLB = "MLB", AAA = "AAA", A = "A", AFL = "AAA")
MODEL_LEVELS <- unique(unname(MODEL_OF))
POOLS     <- setNames(file.path(SEASONS, paste0("models_", MODEL_LEVELS)), MODEL_LEVELS)
APP_DIR   <- Sys.getenv("PRO_APP_DIR", file.path(PRO, "app"))
PIPE_DIR  <- Sys.getenv("PIPE_DIR", file.path(DC2_ROOT, "trackman_server_handoff", "pipeline"))
FRESH     <- identical(Sys.getenv("DC_FRESH"), "yes")
LEVEL_SITES <- c(MLB = file.path(PRO, "app_mlb"), AAA = file.path(PRO, "app_aaa"), A = file.path(PRO, "app_a"),
                 AFL = file.path(PRO, "app_afl"))
for (p in c(POOLS, LEVEL_SITES)) dir.create(p, recursive = TRUE, showWarnings = FALSE)

# Statcast columns the college pipeline doesn't know about; step 9 trims them,
# so they're joined back on afterwards by PitchUID
EXTRA_COLS <- c("Level", "PitcherId", "BatterId", "BatSpeed", "SwingLength", "AttackAngle",
                "AttackDirection", "SwingPathTilt", "InterceptX", "InterceptY", "SquaredUp",
                "SavantxBA", "SavantxwOBA", "SavantxSLG", "sz_top", "sz_bot", "SpinAxis",
                "VertApprAngle", "HorzApprAngle", "Stadium")

years <- sort(basename(list.dirs(SEASONS, recursive = FALSE)))
years <- years[grepl("^[0-9]{4}$", years)]
if (!length(years)) stop("No season folders in ", SEASONS)
say("pro seasons: ", paste(years, collapse = ", "))

run_step <- function(dir, st) {
  mark <- file.path(dir, paste0(".done_", st))
  if (FRESH && file.exists(mark)) unlink(mark)
  if (file.exists(mark)) { say(basename(dir), ": ", st, " already done"); return(invisible(FALSE)) }
  if (st == "6.theexpectedstats.R") unlink(file.path(dir, "trackman_reduced_cache.rds"))
  t0 <- Sys.time(); say(basename(dir), ": ", st)
  old <- setwd(dir); on.exit(setwd(old), add = TRUE)
  sys.source(file.path(PIPE_DIR, st), envir = new.env(parent = globalenv()))
  invisible(gc()); file.create(mark)
  say("    done in ", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), " min")
  invisible(TRUE)
}
# which level each pitch is (PitchUID -> Level), from the raw files
level_of <- NULL
get_levels <- function() {
  if (is.null(level_of)) level_of <<- unique(rbindlist(lapply(years, function(y)
    fread(file.path(SEASONS, y, "trackman_combined.csv"), select = c("PitchUID", "Level")))), by = "PitchUID")
  level_of
}
pool_files <- function(name) {
  d <- rbindlist(lapply(years, function(y) fread(file.path(SEASONS, y, name))), fill = TRUE)
  lv <- get_levels()[d[, .(PitchUID)], on = "PitchUID"]$Level
  lv <- unname(MODEL_OF[lv])          # AFL pitches pool with Triple-A
  MODEL_LEVELS <<- MODEL_LEVELS[MODEL_LEVELS %in% lv]   # a level with no pitches gets no models
  for (L in MODEL_LEVELS) {
    f <- file.path(POOLS[[L]], name)
    # new pitches in the pool (e.g. the Fall League added to Triple-A): retrain that pool
    if (file.exists(f) && nrow(fread(f, select = 1L)) != sum(lv %in% L)) {
      say(L, ": pool changed, its models will retrain")
      unlink(Sys.glob(file.path(POOLS[[L]], ".done_*")))
    }
    fwrite(d[lv %in% L], f)
    say("pooled ", name, " for ", L, ": ", format(sum(lv %in% L), big.mark = ","), " rows")
  }
}
# run a model step once per level; Stuff+ / Pitching+ read that level's RE24 weights
run_models <- function(st) {
  ran <- FALSE
  for (L in MODEL_LEVELS) { Sys.setenv(DC_APP_DIR = LEVEL_SITES[[L]]); ran <- run_step(POOLS[[L]], st) || ran }
  ran
}
split_back <- function(name, key_file) {
  d <- rbindlist(lapply(POOLS[MODEL_LEVELS], function(p) fread(file.path(p, name))), fill = TRUE)
  for (y in years) {
    keys <- fread(file.path(SEASONS, y, key_file), select = "PitchUID")$PitchUID
    fwrite(d[PitchUID %in% keys], file.path(SEASONS, y, name))
  }
}

# ── RE24 run values straight from the data (base/out states are in Statcast) ─
# Stuff+ and Pitching+ read rv_weights from player_pages_<year>.rds. The first
# build has none yet, so a seed file is written; build_player_pages.R replaces
# it with its own fit at the end, and the next build uses that.
re24_weights <- function(d) {
  d <- d[order(GameID, at_bat_number, PitchofPA)]
  pa <- d[, .(Inning = Inning[1], half = `Top/Bottom`[1], outs = Outs[1],
              st = paste0(Outs[1], as.integer(!is.na(on_1b[1])), as.integer(!is.na(on_2b[1])), as.integer(!is.na(on_3b[1]))),
              score = bat_score[1], post = post_bat_score[.N], call = PitchCall[.N], play = PlayResult[.N], korbb = KorBB[.N]),
          by = .(GameID, at_bat_number)]
  pa[, Event := fifelse(korbb == "Strikeout", "Strikeout", fifelse(korbb == "Walk", "Walk",
                fifelse(call == "HitByPitch", "HitByPitch", fifelse(call == "InPlay", play, NA_character_))))]
  pa[, inn_end := max(post), by = .(GameID, Inning, half)]
  re <- pa[!(half == "Bottom" & Inning >= 9), .(RE = mean(inn_end - score)), by = st]
  pa <- re[pa, on = "st"]
  setorder(pa, GameID, at_bat_number)
  pa[, `:=`(RE_next = shift(RE, -1, fill = 0), score_next = shift(score, -1)), by = .(GameID, Inning, half)]
  pa[, RE24 := RE_next - RE + fifelse(is.na(score_next), inn_end, score_next) - score]
  ev <- pa[!is.na(Event), .(v = mean(RE24)), by = Event]
  w <- setNames(ev$v, ev$Event)
  cnt <- unique(d[, .(GameID, at_bat_number, Balls, Strikes)])[pa[!is.na(Event), .(GameID, at_bat_number, RE24)], on = .(GameID, at_bat_number), nomatch = 0]
  cv <- cnt[, .(v = mean(RE24)), by = .(Balls, Strikes)]
  c(w, setNames(cv$v, paste0("CV_", cv$Balls, "_", cv$Strikes)))
}

# ── 0. raw: both levels -> trackman_combined(_normalized).csv ────────────────
for (y in years) {
  dir <- file.path(SEASONS, y); mark <- file.path(dir, ".done_raw")
  srcs <- Sys.glob(file.path(dir, c("mlb_trackman.csv", "aaa_trackman.csv", "fsl_trackman.csv", "afl_trackman.csv")))
  if (FRESH) unlink(mark)
  # a level file added or replaced since the last build: redo this season's steps
  if (file.exists(mark) && length(srcs) && max(file.mtime(srcs)) > file.mtime(mark)) {
    say(y, ": new or updated level files, redoing this season")
    unlink(c(mark, Sys.glob(file.path(dir, ".done_*"))))
  }
  if (file.exists(mark)) next
  if (!length(srcs)) stop("No mlb_trackman.csv / aaa_trackman.csv in ", dir, " (run statcast_to_trackman.py first)")
  d <- rbindlist(lapply(srcs, fread), fill = TRUE)
  d <- unique(d, by = "PitchUID")
  say(y, ": ", format(nrow(d), big.mark = ","), " pitches (", paste(names(table(d$Level)), table(d$Level), collapse = ", "), ")")
  fwrite(d, file.path(dir, "trackman_combined.csv"))
  # no step 1.8: Statcast pitch types are MLB's own tags, and 1.8's other
  # jobs (merge columns, test players) don't apply to Statcast files
  fwrite(d, file.path(dir, "trackman_combined_normalized.csv"))
  rm(d); invisible(gc()); file.create(mark)
}

# ── RE24 seed weights per level (only where a site has none yet) ─────────────
for (y in years) for (L in LEVELS) {
  pp <- file.path(LEVEL_SITES[[L]], paste0("player_pages_", y, ".rds"))
  if (file.exists(pp)) next
  d <- fread(file.path(SEASONS, y, "trackman_combined.csv"))[Level == L]
  if (!nrow(d)) next
  w <- re24_weights(d); saveRDS(list(rv_weights = w), pp)
  say(y, " ", L, ": seeded RE24 weights (walk ", round(w["Walk"], 2), ", HR ", round(w["HomeRun"], 2), ")")
  rm(d); invisible(gc())
}

for (y in years) run_step(file.path(SEASONS, y), "2.trim_for_stuff.R")
# when a model is (re)trained, the season steps after it must rerun too
redo_seasons <- function(steps) for (y in years) unlink(file.path(SEASONS, y, paste0(".done_", steps)))
pool_files("trackman_stuff_input.csv")
ran <- FALSE
for (st in c("3.RVHandednessStuff__4.R", "4.RVLocation_2.R", "4b.PitchingPlus.R")) ran <- run_models(st) || ran
if (ran) redo_seasons(c("5.join_trackman_plus.R", "6.Trim_fir_xstats.R", "7.teamspecific_join_trackman_xstats.r", "9.Final_trackman_rds.R"))
split_back("combined_stuff_location.csv", "trackman_stuff_input.csv")
for (y in years) for (st in c("5.join_trackman_plus.R", "6.Trim_fir_xstats.R")) run_step(file.path(SEASONS, y), st)
pool_files("trackman_xstat_input.csv")
if (run_models("6.theexpectedstats.R")) redo_seasons(c("7.teamspecific_join_trackman_xstats.r", "9.Final_trackman_rds.R"))
split_back("xstats_by_ball.csv", "trackman_xstat_input.csv")
for (y in years) for (st in c("7.teamspecific_join_trackman_xstats.r", "9.Final_trackman_rds.R")) run_step(file.path(SEASONS, y), st)

# ── re-attach the Statcast-only columns step 9 trimmed ───────────────────────
for (y in years) {
  dir <- file.path(SEASONS, y)
  d <- as.data.table(readRDS(file.path(dir, "trackman_complete.rds")))
  # step 9 keeps rows in order but drops PitchUID; take it back from its input
  if (!"PitchUID" %in% names(d)) {
    uid <- readRDS(file.path(dir, "trackman_combined_plus_xstats.rds"))$PitchUID
    stopifnot(length(uid) == nrow(d))
    d[, PitchUID := uid]
  }
  hdr <- names(fread(file.path(dir, "trackman_combined.csv"), nrows = 0))
  keep <- intersect(setdiff(EXTRA_COLS, names(d)), hdr)
  if (length(keep)) {
    x <- fread(file.path(dir, "trackman_combined.csv"), select = c("PitchUID", keep))
    d <- x[d, on = "PitchUID"]
    stopifnot(!anyDuplicated(d$PitchUID))
    saveRDS(as.data.frame(d), file.path(dir, "trackman_complete.rds"))
    say(y, ": re-attached ", paste(keep, collapse = ", "))
  }
  # the converter wrote League "MLB" on every row; the real level is in Level
  if ("Level" %in% names(d) && any(d$League != d$Level, na.rm = TRUE)) {
    d[, League := Level]; saveRDS(as.data.frame(d), file.path(dir, "trackman_complete.rds"))
    say(y, ": League set from Level")
  }
}

# ── combine + player pages: the combined site (pro\app) and one site per
#    level (pro\app_mlb, pro\app_aaa), each built only from its own pitches
files <- file.path(SEASONS, years, "trackman_complete.rds")
all <- rbindlist(lapply(seq_along(files), function(k) { d <- as.data.table(readRDS(files[k])); d[, Season := as.integer(years[k])]; d }), fill = TRUE)
say(format(nrow(all), big.mark = ","), " pitches total")
saveRDS(as.data.frame(all), file.path(APP_DIR, "trackman_complete.rds"))
for (lv in names(LEVEL_SITES)) {
  dir.create(LEVEL_SITES[[lv]], showWarnings = FALSE, recursive = TRUE)
  x <- all[Level == lv]
  if (!nrow(x)) { LEVEL_SITES <- LEVEL_SITES[names(LEVEL_SITES) != lv]; say(lv, ": no pitches, site skipped"); next }
  saveRDS(as.data.frame(x), file.path(LEVEL_SITES[[lv]], "trackman_complete.rds"))
  for (y in years) saveRDS(as.data.frame(x[Season == as.integer(y)]), file.path(LEVEL_SITES[[lv]], paste0("season_", y, ".rds")))
  say(lv, ": ", format(nrow(x), big.mark = ","), " pitches")
}
rm(all, x); invisible(gc())

build_site <- function(site, season_file) {
  if (!file.exists(file.path(site, "build_player_pages.R"))) {
    say(site, " has no app code yet -- run make_pro_app.R first, then rerun"); return(invisible())
  }
  build <- function(input, out, write_fst) {
    Sys.setenv(DC_INPUT = input, DC_PP_OUT = out, DC_WRITE_FST = if (write_fst) "yes" else "no")
    old <- setwd(site); on.exit(setwd(old))
    sys.source("build_player_pages.R", envir = new.env(parent = globalenv()))
    invisible(gc())
  }
  say(basename(site), ": career build ..."); build("trackman_complete.rds", "player_pages_career.rds", TRUE)
  for (y in rev(years)) { say(basename(site), ": season build ", y, " ..."); build(season_file(y), paste0("player_pages_", y, ".rds"), FALSE) }
  file.copy(file.path(site, paste0("player_pages_", max(years), ".rds")), file.path(site, "player_pages.rds"), overwrite = TRUE)
  # Pulse tab data, when the app has it
  if (file.exists(file.path(site, "build_pulse.R")) && file.exists(file.path(site, "trackman_ready.fst"))) {
    old <- setwd(site); on.exit(setwd(old))
    system2(file.path(R.home("bin"), "Rscript"), c("build_pulse.R", "trackman_ready.fst", "pulse.rds"))
    say(basename(site), ": pulse.rds built")
  }
}
build_site(APP_DIR, function(y) file.path(SEASONS, y, "trackman_complete.rds"))
for (lv in names(LEVEL_SITES)) build_site(LEVEL_SITES[[lv]], function(y) file.path(LEVEL_SITES[[lv]], paste0("season_", y, ".rds")))
say("done")
