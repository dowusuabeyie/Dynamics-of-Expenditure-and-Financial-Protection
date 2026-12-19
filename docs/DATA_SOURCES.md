# Data sources, provenance and coverage

The study uses international datasets with different units of observation and access conditions. The ICP benchmark extracts and analysis-ready datasets are included. Additional source files are available from their respective providers under applicable terms. Selected upstream transformations are represented by the supplied analytical datasets.

| Source | Period / observation unit | Original filename | Included? |
| --- | --- | --- | --- |
| [World Bank: International Comparison Program (ICP)](https://www.worldbank.org/en/programs/icp) | 2011, 2017, 2021; economy/category; 146 matched economies | `P_Data_Extract_From_ICP_2017.xlsx`; `P_Data_Extract_From_ICP_2021.xlsx` | Yes, original extracts |
| [World Bank: Global Consumption Database](https://datatopics.worldbank.org/consumption/) | 2010; expenditure category and consumption segment | `WB_GCD_2010_v2014-03_data.zip` | Aggregate outputs only |
| [World Bank: Global Findex Database](https://www.worldbank.org/en/publication/globalfindex/download-data) | 2011, 2014, 2017, 2021, 2024; economy and survey respondents | `GlobalFindexDatabase2025.xlsx`; `WLD_2011_FINDEX_v02_M_CSV.zip`; `WLD_2024_FINDEX_v02_M_CSV.zip` | Aggregate outputs only |
| [World Bank: Microdata Library](https://microdata.worldbank.org/) | Individual-level Findex survey files | `findex_microdata_2025_labelled_update112425.csv` (inside 2024 archive) | No; obtain through provider |
| [World Bank: World Development Indicators](https://databank.worldbank.org/source/world-development-indicators) | Annual macroeconomic and demographic indicators | `WDI_EXCEL.zip` | Processed indicator tables and selected ICP covariates |
| [World Bank: ASPIRE](https://www.worldbank.org/en/data/datatopics/aspire) | Social protection program indicators | `ASPIRE_performance_indicators.zip` | No |
| [ILOSTAT](https://ilostat.ilo.org/data/) | Annual social protection, employment and labor force indicators | `ilostat_output/raw/*.csv` | Retrieval script and download records and processed indicators |
| [OECD Data Explorer](https://data-explorer.oecd.org/) | Distributional household income accounts, 1999–2023; paired 78 country-year accounts in eight economies | `OECD.SDD.NAD,DSD_EGDNA_INC_MSI@DF_INC_MSI,1.0,complete,2026-11-07 23-38-00.csv` | Aggregate outputs only |

**Attribution:** The World Bank: International Comparison Program (ICP), 2017 and 2021 publication releases; The World Bank: Global Findex Database; The World Bank: Global Consumption Database; The World Bank: World Development Indicators; The World Bank: ASPIRE; International Labour Organization: ILOSTAT; OECD: Distributional household income accounts. The derived tables represent the authors' transformations and do not imply endorsement by the data providers. See [World Bank dataset terms](https://www.worldbank.org/ext/en/legal/terms-conditions/datasets) and [Microdata Library terms](https://microdata.worldbank.org/terms-of-use). Source-specific terms apply.

## Processed tables and figure dependencies

`data/processed/analysis_inputs/icp_expenditure_panel.csv` is the analysis-ready panel with 584 country-year-vintage records and 27 columns, including 8 budget shares, diversity measures and selected covariates. The country list and region labels are taken from this panel. The ICP expenditure measures are calculated from the benchmark extracts and checked against this panel. The supplied macroeconomic covariates and country selection are used as analytical inputs.

| Figure | Input files in `output/figure_data/` | Available reproducibility |
| --- | --- | --- |
| 1 | `Fig_1_regional_mean_shares.csv`; supplementary country and change tables | Raw ICP shares and regional means verified |
| 2 | `Fig_2_regional_mean_annual_diversity_changes.csv`; supplementary country changes | Calculated from country diversity changes and normal confidence intervals |
| 3 | `Fig_3_shannon_decomposition_annual_changes.csv` | Calculated from entropy components, rounded to manuscript precision |
| 4 | `Fig_4_expenditure_elasticities.csv` | Calculated from GCD fixed-effect regression results |
| 5 | `Fig_5_country_rank_dispersion.csv`, `Fig_5_median_ranks.csv` | Calculated from GCD country ranks; median ranks match but reference point distribution differs |
| 6 | `Fig_6_dispersion_changes.csv` | Calculated from the paired-country bootstrap |
| 7 | `Fig_7_balanced_country_summary.csv` | Calculated from matched 71-economy Findex panel |
| 8 | `Fig_8_pathway_transition_matrix.csv` | Calculated from matched 94-country transitions |
| 9 | `Fig_9_summary.csv`, `Fig_9_country_quintile_weighted_means.csv` | Calculated from microdata when available, otherwise from survey-weighted country estimates |
| 10 | `Fig_10_resilience_associations.csv` | Estimated when microdata available; reference aggregate coefficients otherwise |
| 11 | `Fig_11_contribution_scenarios.csv` | Calculated from contribution scenarios |
| C.1 | `Fig_C_1_pairwise_hierarchy_data.csv` | Calculated from GCD country dyads; reference point distribution differs |
| D.1 | `Fig_D_1_regional_medians.csv` and `Fig_D_1_country_rank_reversals.csv` | Calculated from seven-category ICP rank reversals |
| F.1 (A–C) | `Fig_F_1_country_source_series.csv` | Three plots from calculated OECD household accounts |
| F.2 | `Fig_F_2_risk_probabilities.csv` | Calculated from lognormal risk scenarios |

The figure data in `output/figure_data/` support the manuscript exports. Plotting scripts use the estimates assembled in `output/replication/figure_data/`. See the replication checks for numerical discrepancies and survey-data requirements.
