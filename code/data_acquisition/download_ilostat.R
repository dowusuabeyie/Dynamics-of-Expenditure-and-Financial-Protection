# ILOSTAT data retrieval for six-region expenditure / social protection project
# Official package: https://ilostat.github.io/Rilostat/
# Run in R/RStudio from an internet-connected computer:
#   source("code/data_acquisition/download_ilostat.R")
# R >= 4.2 recommended; raw files stored in data/raw/ilostat_output/raw/
# Observations are NOT pooled before reviewing each indicator's metadata.

options(timeout = max(600, getOption("timeout")))
if (!requireNamespace("Rilostat", quietly = TRUE)) {
  install.packages("Rilostat", repos = "https://cloud.r-project.org")
}

out <- file.path("data", "raw", "ilostat_output")
raw <- file.path(out, "raw")
cache <- file.path(out, "cache")
for (d in c(out, raw, cache)) dir.create(d, recursive = TRUE, showWarnings = FALSE)

message("Reading current official ILOSTAT table of contents...")
toc <- Rilostat::get_ilostat_toc(segment = "indicator", lang = "en", quiet = TRUE,
                                  cache_dir = cache, cache_update = TRUE)
stopifnot(all(c("id", "indicator.label") %in% names(toc)))
write.csv(toc, file.path(out, "ilostat_full_catalog.csv"), row.names = FALSE, na = "")
annual <- toc[!is.na(toc$id) & grepl("_A$", toc$id), , drop = FALSE]

# Record candidate indicators with their official titles before downloading.
# Only exact SDG 1.3.1 is mandatory. Other matches are limited to one table per
# interpretation; codes are discovered, never guessed.
themes <- list(
  social_protection_sdg131 = "SDG_0131_SEX_SOC_RT_A",
  informal_employment = "(SDG indicator 8\\.3\\.1: Proportion of informal employment in total employment|^Proportion of informal employment in total employment)",
  status_in_employment = "^Employment by sex and status in employment.*ILO modelled estimates",
  labour_force = "^Labour force by sex and age.*ILO modelled estimates"
)
find_candidates <- function(theme, pattern) {
  if (theme == "social_protection_sdg131") {
    return(annual[annual$id == pattern, , drop = FALSE])
  }
  annual[grepl(pattern, annual$indicator.label, ignore.case = TRUE, perl = TRUE), , drop = FALSE]
}

candidates <- do.call(rbind, lapply(names(themes), function(k) {
  z <- find_candidates(k, themes[[k]])
  if (nrow(z) == 0L) return(NULL)
  z$research_theme <- k
  z
}))
if (is.null(candidates)) stop("No matching ILOSTAT indicators found; inspect catalog")
write.csv(candidates, file.path(out,"candidate_indicators.csv"), row.names = FALSE, na = "")

# Select a candidate ILO modelled estimate for status/labour force; historical time
# coverage is saved alongside download metadata. For informal work, select a
# single SDG 8.3.1 series, preferring the first non-19th-ICLS series.
selected <- do.call(rbind, lapply(names(themes), function(theme) {
  z <- candidates[candidates$research_theme == theme, , drop = FALSE]
  if (!nrow(z)) {
    message("No series currently found for: ", theme)
    return(NULL)
  }
  if (theme == "informal_employment") {
    z <- z[order(grepl("19th ICLS", z$indicator.label, ignore.case=TRUE)), , drop=FALSE]
  }
  z[1, , drop = FALSE]
}))
if (is.null(selected) || !nrow(selected)) stop("No series selected")
write.csv(selected, file.path(out,"selected_indicators.csv"), row.names = FALSE, na = "")

runlog <- data.frame(theme=character(), id=character(), rows=integer(),
                     countries=integer(), earliest_year=character(),
                     latest_year=character(), status=character(), stringsAsFactors=FALSE)

for (i in seq_len(nrow(selected))) {
  item <- selected[i,, drop=FALSE]
  theme <- as.character(item$research_theme)
  id <- as.character(item$id)
  message("Downloading ", theme, " : ", id)
  d <- tryCatch(
    Rilostat::get_ilostat(id, segment="indicator", type="code",
       time_format="raw", filters=list(timefrom="2000", timeto="2026"),
       cache=TRUE, cache_dir=cache, best_source="yes", quiet=TRUE),
    error=function(e) { message("FAILED: ", conditionMessage(e)); NULL }
  )
  if (is.null(d) || !nrow(d)) {
    runlog <- rbind(runlog, data.frame(theme=theme,id=id,rows=0L,
      countries=0L,earliest_year="",latest_year="",status="FAILED_OR_EMPTY"))
    next
  }
  fn <- file.path(raw, paste0(theme, "_", id, ".csv"))
  write.csv(as.data.frame(d), fn, row.names=FALSE, na="")
  times <- if ("time" %in% names(d)) as.character(d$time) else character(0)
  areas <- if ("ref_area" %in% names(d)) unique(as.character(d$ref_area)) else character(0)
  runlog <- rbind(runlog, data.frame(theme=theme,id=id,rows=nrow(d),
    countries=length(areas),
    earliest_year=if(length(times)) min(times,na.rm=TRUE) else "",
    latest_year=if(length(times)) max(times,na.rm=TRUE) else "",
    status="DOWNLOADED"))
  message("Saved ", fn, " (", nrow(d), " rows)")
}
write.csv(runlog, file.path(out,"download_log.csv"), row.names=FALSE,na="")

# IMPORTANT: Active pension-contributor coverage is NOT the same as SDG 1.3.1
# old-age benefit receipt. Confirm its current availability in ILO's World Social
# Protection Database (WSPDB): https://wspdb.social-protection.org/
# The script also saves any annual ILOSTAT catalog entries mentioning pension,
# contribution, or social insurance; this is a discovery aid, NOT an automatic merge.
pension_terms <- annual[grepl("pension|contribut|social insurance|old.age", 
                                 annual$indicator.label, ignore.case=TRUE), , drop=FALSE]
write.csv(pension_terms, file.path(out,"pension_related_catalog_entries.csv"),
          row.names=FALSE,na="")
message("Completed. See ",normalizePath(out),". Review disaggregation codes, units, and sources before merging.")
