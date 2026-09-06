# -*- coding: utf-8 -*-
"""
FULL comparison: for every season (94), every ranking variable (Points,
Goals For, Goals Against), and every candidate law (EL, ZML, UL), fit with
BOTH the ORIGINAL method (fit_rank_size_laws) and the NEW three-tier method
(fit_rank_size_laws_robust), and save everything to one CSV so the two can
be compared directly - this is the file to use when responding to the
reviewer about model convergence and R^2/adjusted R^2.

WHY THIS IS SPLIT ACROSS MULTIPLE CPU CORES
------------------------------------------
Each (season, ranking) combination is completely independent of every other
one - fitting 2005-06's points has nothing to do with fitting 1998's goals
against. So instead of doing all 282 combinations one after another on a
single CPU core, this script hands them out to many CPU cores at once
(Python's multiprocessing.Pool), which finishes much faster on a machine
with many cores available. A progress bar (tqdm) shows results arriving as
each core finishes its share of the work.
"""
import importlib.util
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

PIPELINE_PATH = r"c:\Users\meval\OneDrive - London South Bank University\Research\Football_big_data\Code\complete_pipeline_180826.py"
OUT_PATH = r"c:\Users\meval\OneDrive - London South Bank University\Research\Football_big_data\Files\fitting_method_full_comparison_190826.csv"


def _load_pipeline_module():
    """
    Each worker process runs this to get its own copy of the pipeline's
    functions (fit_rank_size_laws, fit_rank_size_laws_robust, etc.). This
    has to be done inside each worker (not just once at the top of the
    file) because of how Python's multiprocessing starts new processes on
    Windows: each one starts fresh and needs to (re)import what it needs.
    """
    spec = importlib.util.spec_from_file_location('pipeline', PIPELINE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fit_one_season_ranking(args):
    """
    Does the work for ONE (season, ranking-variable) combination: fits all
    three laws with the OLD method, then all three laws again with the NEW
    method, and returns one row of results per law (6 rows total: 3 laws x
    2 methods).

    This function runs inside a worker process, once per combination that
    gets handed to it.
    """
    year, ranking_label, ranks, values = args
    mod = _load_pipeline_module()

    old_results, _ = mod.fit_rank_size_laws(values, ranks)
    new_results, _ = mod.fit_rank_size_laws_robust(values, ranks)

    rows = []
    for law in ['EL', 'ZML', 'UL']:
        old = old_results[law]
        new = new_results[law]
        rows.append({
            'Year': year,
            'Ranking': ranking_label,
            'Law': law,
            'N_Teams': len(values),
            'Old_Converged': old['params'] is not None,
            'Old_R2': old['r2'] if old['params'] is not None else None,
            'Old_RMSE': old['rmse'] if old['params'] is not None else None,
            'New_Converged': new['params'] is not None,
            'New_Tier': new.get('tier'),
            'New_Method': new.get('method'),
            'New_R2': new['r2'] if new['params'] is not None else None,
            'New_AdjR2': new['adj_r2'] if new['params'] is not None else None,
            'New_RMSE': new['rmse'] if new['params'] is not None else None,
        })
    return rows


def main():
    mod = _load_pipeline_module()
    df = mod.load_and_harmonize_data()
    seasons = sorted(df['Year'].unique())

    # Build the full list of independent (season, ranking) jobs to run.
    # For each season we need three separate rank-ordered series: teams
    # sorted by official Points, by Goals For, and by (transformed) Goals
    # Against - exactly as done elsewhere in this codebase (analyze_season).
    jobs = []
    for year in seasons:
        df_season = df[df['Year'] == year].copy()

        # Points ranking (official standings, ties broken as in the paper).
        df_pt = df_season.sort_values(by=['Pt', 'Rank'], ascending=[False, True]).reset_index(drop=True)
        jobs.append((year, 'Pt', df_pt['Rank'].values, df_pt['Pt'].values))

        # Goals For ranking (highest goals scored = rank 1).
        df_gf = df_season.sort_values('GF', ascending=False).reset_index(drop=True)
        gf_ranks = np.arange(1, len(df_season) + 1)
        jobs.append((year, 'GF', gf_ranks, df_gf['GF'].values))

        # Goals Against ranking (fewest goals conceded = rank 1; the raw GA
        # values are transformed the same way analyze_season() does, so that
        # "better" defensive performance corresponds to a larger fitted
        # value, matching the shape the rank-size laws expect).
        df_ga = df_season.sort_values('GA', ascending=True).reset_index(drop=True)
        ga_ranks = np.arange(1, len(df_season) + 1)
        max_ga = df_ga['GA'].values.max()
        ga_transformed = max_ga + 1 - df_ga['GA'].values
        jobs.append((year, 'GA', ga_ranks, ga_transformed))

    n_workers = max(1, mp.cpu_count() - 1)
    print(f"Running {len(jobs)} season/ranking combinations "
          f"({len(jobs) * 3} individual law fits per method) across {n_workers} worker processes...")

    t_start = time.time()
    all_rows = []
    with mp.Pool(processes=n_workers) as pool:
        for rows in tqdm(pool.imap_unordered(_fit_one_season_ranking, jobs),
                          total=len(jobs), desc="Season/ranking combos", unit="combo"):
            all_rows.extend(rows)
    elapsed = time.time() - t_start

    result_df = pd.DataFrame(all_rows).sort_values(['Ranking', 'Year', 'Law']).reset_index(drop=True)
    result_df.to_csv(OUT_PATH, index=False)

    print(f"\nDone in {elapsed:.1f} seconds. Saved {len(result_df)} rows to:\n  {OUT_PATH}")
    print()
    print("=== Convergence summary: OLD method vs NEW method ===")
    summary = result_df.groupby(['Ranking', 'Law']).agg(
        Old_converged=('Old_Converged', 'sum'),
        New_converged=('New_Converged', 'sum'),
        Total=('Old_Converged', 'count'),
    )
    print(summary)
    print()
    print("=== Where the NEW method's answer came from (Tier 1/2/3), among cases where Tier 1 failed ===")
    escalated = result_df[~result_df['Old_Converged']]
    print(escalated['New_Tier'].value_counts(dropna=False))


if __name__ == '__main__':
    main()
