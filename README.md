# The Core of Goal-Based Rankings in Football Championships

This repository contains the data and code associated with the manuscript:

**The Core of Goal-Based Rankings in Football Championships**

The manuscript is currently under review. The material is shared to support transparency and reproducibility during the review process.

The repository will be updated and finalised upon acceptance of the paper, including any revisions to the code, data documentation, replication files, and citation details.

## Repository content

The repository includes the material used to reproduce the empirical analysis presented in the manuscript: three rank-size laws — the Exponential Law (EL), the Zipf–Mandelbrot Law (ZML), and a custom Universal Law (UL) — fitted to Serie A season standings (Points, Goals For, Goals Against by rank) for all 94 Serie A seasons from 1929-30 to 2024-25, plus the resulting θ-core index comparing the official (points-based) ranking against a goal-based ranking.

```
Code/       Analysis pipeline (see "Which script to run" below) and the R script used
            to clean the raw Squadra/Team column
Data/       Raw input data (Footballdata_24.xlsx and related files)
Table/      LaTeX table fragments \input by the manuscript
Plots/      Figures referenced by the manuscript, plus supplementary per-season
            θ-core diagnostic plots under Plots/Areas/ and Plots/Season_Theta_Analysis/
Files/      Supplementary CSV/diagnostic output (fitting-method comparisons, R²
            selection diagnostics)
revised_accepted_18082026.tex   Manuscript preamble; compiles the clean, accepted
                                 manuscript standalone (\input{body_accepted_18082026})
body_accepted_18082026.tex      Manuscript body
bibtex.bib                      Bibliography
```

`Table/` and `Plots/` here are the exact files bundled with the submitted manuscript, so compiling `revised_accepted_18082026.tex` reproduces the submitted PDF. `Plots/Areas/`, `Plots/Season_Theta_Analysis/`, and `Files/` are supplementary outputs regenerated from a from-scratch pipeline run and are not otherwise part of the manuscript.

### Which script to run

`Code/complete_pipeline_030926.py` is the pipeline — see the header comment at the top of the file for the full method description, the exact reproduction environment, and the checkpoint numbers to verify a run against.

Other files in `Code/` are distinct supporting tools, not alternate pipeline versions: `build_submission_versions_030926.py` generates the manuscript build variants from the tracked-changes source; `complete_team_harmonization.py` / `team_name_report.py` handle team-name cleaning; `football_14042025.R` does the raw Unicode/points cleaning upstream of the pipeline; `analysis_140425.py` is a parallelized (multiprocessing) variant of the core methodology; `generate_results.py` regenerates tables/figures from already-computed results; `test_underscore_fix.py` is a standalone test for a LaTeX-escaping helper.

`Code/compare_fitting_methods_190826.py` and `_full_190826.py` were written for the reviewer-requested comparison between the current two-tier fitting method and the original single-start method, and are included for reference. They aren't runnable as-is here: they load the single-start comparison from a hardcoded absolute path to a predecessor script not included in this repository (executable-code-identical to `complete_pipeline_030926.py`, differing only in comments/docstrings, so left out as redundant).

### Reproducing the results exactly

The header of `Code/complete_pipeline_030926.py` documents the exact environment the published numbers were produced with:

- Python 3.9.18
- pandas 2.1.1, numpy 1.24.4 (**numpy must be < 2.0** — the θ-core integrals call `np.trapz`, removed in numpy 2.0), scipy 1.8.1, scikit-learn 1.3.1, matplotlib 3.8.0, seaborn 0.12.2
- `openpyxl` to read the `.xlsx` input, plus `jinja2` (needed internally by `pandas.DataFrame.to_latex()`, not otherwise called out as a dependency)

```
python Code/complete_pipeline_030926.py
```

takes roughly 10–15 minutes and writes tables/figures to `Table/`, `Files/`, and `Plots/`. The fits are seeded (`seed=42`), so a run is exactly reproducible bit-for-bit within one installation.

A caveat worth knowing before checking numbers against the tables here: even with the exact package versions above, a different scipy *build* (different BLAS/LAPACK backend, different OS) can shift floating-point results in the last few bits. That's invisible almost everywhere, but in five seasons — 1946, 1948, 1954, 1988, 2021 — the UL and ZML fits are genuine near-ties (agreeing to ~13 decimal places in 1954 and 1988), so the "which law wins" label in those specific rows can flip between environments. When it does, nothing else changes: θ-core values, the tier-provenance counts, and the overall UL/ZML selection tally (89 vs. 5 of 94 seasons for the points ranking) are unaffected; only the adjusted R² in those rows shifts in the third decimal. This was verified directly: re-running the pipeline in a from-scratch, exactly-pinned Python 3.9.13 environment reproduced every headline statistic in the paper exactly, with discrepancies confined to precisely those five pre-identified rows.

## Status

This is a working research repository linked to a paper under review. Please refer to the final accepted version of the paper for the definitive methodological details and results.

## Citation

Citation details will be added after acceptance of the manuscript.

## Contact

For questions about the repository or the manuscript, please contact:

**Valerio Ficcadenti**  
London South Bank University  
