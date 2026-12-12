# ============================================================
# make_hf_spaces.R — package each pro site as a Hugging Face Space folder
#   Rscript make_hf_spaces.R
# Writes pro\hf\<mlb|aaa|a|afl>\ with only what the running site needs (app code,
# www, trackman_ready.fst, player pages, pulse.rds) plus the Dockerfile and
# the Space's README. Then upload with:  python upload_hf_spaces.py
# Reads the site folders only.
# ============================================================
DC2 <- Sys.getenv("DC2_ROOT", file.path(Sys.getenv("USERPROFILE", path.expand("~")), "OneDrive", "Documents", "DiamondCloud2"))
PRO <- file.path(DC2, "pro")
KIT <- file.path(PRO, "scripts", "hf_space")
SITES <- list(mlb = list(dir = "app_mlb", title = "MLB Analytics"),
              aaa = list(dir = "app_aaa", title = "Triple-A Analytics"),
              a   = list(dir = "app_a",   title = "Single-A FSL Analytics"),
              afl = list(dir = "app_afl", title = "Arizona Fall League Analytics"))
for (k in names(SITES)) {
  src <- file.path(PRO, SITES[[k]]$dir)
  if (!file.exists(file.path(src, "trackman_ready.fst"))) { cat(k, ": not built yet, skipped\n"); next }
  out <- file.path(PRO, "hf", k)
  unlink(out, recursive = TRUE); dir.create(out, recursive = TRUE)
  keep <- list.files(src, pattern = "[.]R$|[.]csv$|^trackman_ready[.]fst$|^player_pages.*[.]rds$|^pulse[.]rds$|^player_profiles[.]rds$")
  keep <- setdiff(keep, c("build_player_pages.R", "build_pulse.R", "app_with_pulse.R"))
  file.copy(file.path(src, keep), out)
  if (dir.exists(file.path(src, "www"))) file.copy(file.path(src, "www"), out, recursive = TRUE)
  file.copy(file.path(KIT, "Dockerfile"), out)
  writeLines(c("---", paste("title:", SITES[[k]]$title), "emoji: ⚾", "colorFrom: blue", "colorTo: gray",
               "sdk: docker", "app_port: 7860", "pinned: false", "---", "",
               paste(SITES[[k]]$title, "— Statcast pitch-tracking dashboard (DiamondCloud).")),
             file.path(out, "README.md"), useBytes = TRUE)
  mb <- sum(file.size(list.files(out, recursive = TRUE, full.names = TRUE))) / 1e6
  cat(k, ": ", length(keep), " files, ", round(mb), " MB -> ", out, "\n", sep = "")
}
