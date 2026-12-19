# Dynamics of Expenditure and Financial Protection

Dominic Owusu Abeyie · Collins Abaitey · Gabriel Asare Okyere

Department of Statistics and Actuarial Science, Kwame Nkrumah University of Science and Technology, Ghana

Correspondence: [Dominic Owusu Abeyie](mailto:dowusuabeyie@gmail.com) · [ORCID](https://orcid.org/0009-0007-9335-4543)

**Research in progress · December 2026**

## Overview

This study examines how household expenditure composition evolves with economic development and how these changes relate to saving, insurance participation, and the capacity to sustain financial protection contributions. The empirical analysis combines international expenditure accounts, financial inclusion surveys, social protection indicators, and distributional household accounts.

The International Comparison Program (ICP) analysis follows 146 economies across six world regions over the 2011–2017 and 2017–2021 benchmarks. Five Global Findex waves cover 2011–2024 comprising of 71 economies. The analysis also draws on the Global Consumption Database (GCD), World Development Indicators (WDI), ILOSTAT, and OECD distributional accounts.

## Repository structure

```text
.
├── code/
│   ├── data_acquisition/    # Extract or retrieve source data
│   ├── data_preparation/    # Assemble analytical inputs and validate keys
│   ├── analysis/            # Estimate models and construct analytical results
│   ├── validation/          # Independent numerical checks
│   └── figures/             # Manuscript figure scripts
├── data/
│   ├── raw/                 # Original ICP extracts
│   └── processed/
│       ├── analysis_inputs/  # Archived source-derived analysis datasets
│       ├── reference_tables/ # Archived aggregate numerical results
│       └── figure_inputs/    # Data underlying manuscript figures
├── docs/                   # Data sources and reproducibility notes
├── output/
│   ├── figures/             # Original manuscript figures (PDF, SVG, JPG)
│   ├── analysis/            # Analytical datasets and results
│   ├── checks/              # Numerical validation results
│   └── generated/           # Plotting inputs and rendered figures
├── requirements.txt
└── run_all.py
```

Directories containing generated results are created during execution. Original manuscript figures and archived data are not overwritten.

## Data and analytical workflow

| Stage | Scripts | Description |
| --- | --- | --- |
| Data acquisition | `code/data_acquisition/extract_wdi.py`, `extract_findex.py`, `download_ilostat.R` | Extract WDI and Findex records from original workbooks; retrieve ILOSTAT series (optional). |
| Data preparation | `code/data_preparation/01_prepare_analysis_inputs.py` | Assemble a writable working copy of archived source-derived analysis datasets. |
| | `02_prepare_icp_expenditure.py` | Reconstruct comparable expenditure shares and diversity measures from the ICP workbooks. |
| | `03_validate_analysis_inputs.py` | Validate observation keys, coverage and country-only Findex records. |
| Analysis | `code/analysis/01_expenditure_hierarchies.py` | Estimate expenditure elasticities and examine cross-country hierarchies and rank stability. |
| | `02_expenditure_determinants.py` | Estimate associations of expenditure changes with economic growth, relative prices and structural conditions. |
| | `03_joint_tests_and_dispersion.py` | Test joint expenditure responses, regional heterogeneity and compositional dispersion. |
| | `04_cross_validation.py` | Compare predictive performance using country-grouped cross-validation. |
| | `05_financial_protection.py` | Analyze financial inclusion, matched expenditure–saving transitions and protection outcomes. |
| | `06_findex_microdata.py` | Estimate individual-level income gradients and within-country associations using survey weights. |
| | `07_financial_resilience.py` | Estimate conditional associations of financial resilience with old-age saving and insurance payments. |
| | `08_contribution_capacity.py` | Assess contribution feasibility using OECD household accounts by main income source. |
| | `09_income_risk_scenarios.py` | Evaluate alternative contribution rules under illustrative earnings shocks. |
| | `10_country_pathways.py` | Construct the matched-country transition matrix. |
| Validation | `code/validation/validate_expenditure_transitions.py`, `validate_financial_protection.py` | Compare calculated summaries and numerical tables with archived reference values. |
| Figures | `code/figures/Fig_*.py` | Generate each manuscript figure using the calculated plotting inputs and original plotting configuration. |

The scripts follow the research sequence from expenditure patterns and determinants through financial participation, contribution capacity and uncertainty. The archived analysis inputs preserve the data vintages and analytical samples used during the study. For data access and the precise input-to-figure mapping, see [Data sources](docs/DATA_SOURCES.md).

## Reproduction

Python 3.11 or later is recommended. Install the dependencies from the repository root.

Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
```

macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
```

With the environment activated, individual stages can be executed as follows:

```bash
python run_all.py --stage prepare
python run_all.py --stage analysis
python run_all.py --stage validation
python run_all.py --stage figures
python code/figures/Fig_1.py  # after the figure-data stage has run
```

The default workflow uses the archived aggregate analysis inputs, reconstructs the ICP expenditure measures from the included raw files, validates the inputs, executes the available models, prepares new plotting inputs, and renders the figures. Numerical differences against the archived tables and figure data are recorded in `output/checks/`. The individual-level Findex scripts run only when the required provider microdata ZIP is present in `data/raw/`. Obtain it directly from the provider; no respondent-level records are distributed here.

To refresh the WDI and Findex aggregate extracts, obtain the original workbooks as specified in [data/raw/README.md](data/raw/README.md), then run:

```bash
python run_all.py --stage analysis --refresh
```

The optional ILOSTAT retrieval requires R, an internet connection, and the Rilostat package:

```bash
Rscript code/data_acquisition/download_ilostat.R
```

Live provider revisions may differ from the archived research vintages. The optional extraction scripts do not reconstruct every intermediate transformation for all providers.

## Figures

Figure filenames match their numbering in the manuscript, including the appendix figures. The original PDF, SVG and JPG files are provided in [`output/figures/`](output/figures/). The `Fig_*.py` scripts read the numerical inputs in `output/generated/figure_data/`, constructed by `code/validation/prepare_figure_data.py` from the current analysis results. The output plots are written separately to `output/generated/figures/`. The original plotting configurations, numbering, and PDF, SVG and JPG exports are retained. The shared style uses SciencePlots, serif typography, and the manuscript plotting settings.

**Figure reconciliation:** Figures 5 and C.1 are regenerated from the recovered country-level rank and dyadic calculations. Their original archived point distributions do not match those calculations, even though the median ranks and reported dyadic coefficients agree. The original manuscript exports are preserved as historical reference files, not certified replications of these two plots. The new C.1 fitted lines are estimated from the same plotted dyads. The two regenerated plots should be reviewed before replacing the manuscript originals. With the provider microdata omitted, Figure 9 is recomputed from archived country-quintile means and Figure 10 uses archived aggregate coefficients; obtain the microdata to re-estimate both directly.

## Reproducibility and scope

The repository contains the available analysis scripts, original ICP workbooks, archived aggregate inputs, numerical reference tables, and original manuscript figures. The workflow reproduces the available estimates from the supplied analysis inputs and independently verifies selected source-to-summary calculations. Some upstream data preparation steps are preserved as archived analytical inputs rather than reconstructed from every provider's raw files. The figure-data stage constructs plotting inputs from the new estimates and records any differences from archived inputs. Only Figure 10 uses archived coefficients when provider microdata are absent. Figure 9 can still be aggregated from saved country-level means. The checks are not a claim of complete raw-source-to-manuscript replication. See [Validation](docs/VALIDATION.md) for the tested scope and limitations.

Key methodological decisions include maintaining the two 2017 ICP publication vintages separately, restricting country comparisons to matched economies, distinguishing equal-country aggregation from individual survey weighting, and interpreting observational regressions as associations rather than causal effects. The contribution simulations are illustrative scenarios, not estimated individual participation probabilities.

## Data access and use

Third-party data remain subject to their providers' terms. Additional raw downloads and survey microdata should be obtained directly from the relevant provider and kept outside version control. The numerical estimates are part of ongoing research and are subject to revision.
