# -*- coding: utf-8 -*-
"""
Compares the ORIGINAL rank-size law fitting method (fit_rank_size_laws) against
the NEW three-tier method (fit_rank_size_laws_robust, added 2026-08-19 in
complete_pipeline_180826.py) on a small, hand-picked set of seasons.

WHAT THIS SCRIPT DOES, IN PLAIN LANGUAGE
------------------------------------------
For each chosen football season, this script fits the three rank-size laws
(EL, ZML, UL) to that season's official points, twice: once with the OLD
method (one starting guess, may fail) and once with the NEW method (Tier 1 =
same as the old method; Tier 2/3 = a fallback explained in detail in the
code comments in complete_pipeline_180826.py, only used when Tier 1 fails).
It then prints and saves a table so the two methods can be compared side by
side: did the fit converge, and if so, what R^2/adjusted R^2/RMSE did each
one get, and (for the new method) which tier produced the answer?

This is meant as a SMALL, FAST check before running the same comparison on
every one of the 94 seasons (which takes longer). Run this first; if the
results look sensible, scale up.
"""
import importlib.util
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

# --- Load the amended pipeline file as a Python module ------------------
# (This does not run the whole analysis - it just makes its functions, like
# fit_rank_size_laws and fit_rank_size_laws_robust, available to call here.)
spec = importlib.util.spec_from_file_location(
    'pipeline', r"c:\Users\meval\OneDrive - London South Bank University\Research\Football_big_data\Code\complete_pipeline_180826.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# --- Load and clean the football results data ----------------------------
df = mod.load_and_harmonize_data()

# A small, deliberately mixed set of seasons:
#   - seasons where the OLD method is already known to fail for ZML
#     (from the earlier convergence check: 1936, 1948, 2006, 2025)
#   - seasons where the OLD method already works fine, as a sanity check
#     that the NEW method still gives EXACTLY the same answer when the old
#     one wasn't broken (2007, 1932) - it should, since Tier 1 IS the old
#     method, unchanged.
TEST_YEARS = [1932, 1936, 1948, 2006, 2007, 2025]

rows = []
print(f"Running small comparison test on {len(TEST_YEARS)} seasons (Points ranking only)...")
for year in tqdm(TEST_YEARS, desc="Seasons", unit="season"):
    df_season = df[df['Year'] == year].copy()
    df_official = df_season.sort_values(by=['Pt', 'Rank'], ascending=[False, True]).reset_index(drop=True)
    ranks = df_official['Rank'].values
    points = df_official['Pt'].values

    # --- OLD method: one fixed starting guess per law ---
    t0 = time.time()
    old_results, old_best = mod.fit_rank_size_laws(points, ranks)
    old_seconds = time.time() - t0

    # --- NEW method: Tier 1 (= old method) -> Tier 2 (DE + light polish) -> Tier 3 (DE raw) ---
    t0 = time.time()
    new_results, new_best = mod.fit_rank_size_laws_robust(points, ranks)
    new_seconds = time.time() - t0

    for law in ['EL', 'ZML', 'UL']:
        old = old_results[law]
        new = new_results[law]
        rows.append({
            'Year': year,
            'Law': law,
            'Old_Converged': old['params'] is not None,
            'Old_R2': old['r2'] if old['params'] is not None else None,
            'Old_RMSE': old['rmse'] if old['params'] is not None else None,
            'New_Converged': new['params'] is not None,
            'New_Tier': new.get('tier'),
            'New_R2': new['r2'] if new['params'] is not None else None,
            'New_AdjR2': new['adj_r2'] if new['params'] is not None else None,
            'New_RMSE': new['rmse'] if new['params'] is not None else None,
        })
    rows.append({
        'Year': year, 'Law': 'ALL_THREE_TIME_SECONDS',
        'Old_Converged': None, 'Old_R2': round(old_seconds, 2), 'Old_RMSE': None,
        'New_Converged': None, 'New_Tier': None, 'New_R2': round(new_seconds, 2),
        'New_AdjR2': None, 'New_RMSE': None,
    })

result_df = pd.DataFrame(rows)
pd.set_option('display.width', 160)
pd.set_option('display.max_columns', 20)
print()
print(result_df.to_string(index=False))

out_path = r"c:\Users\meval\OneDrive - London South Bank University\Research\Football_big_data\Files\fitting_method_smalltest_190826.csv"
result_df.to_csv(out_path, index=False)
print(f"\nSaved to {out_path}")
