# -*- coding: utf-8 -*-
"""
COMPLETE FOOTBALL ANALYSIS PIPELINE
Single script to run complete academic analysis

Replication code for "The core of goal-based rankings in football
championships".

Authors: Roy Cerqueti, Marcel Ausloos, Valerio Ficcadenti, Raffaele Mattera

The script runs the whole analysis end to end, in the order the paper
presents it:

1. Data loading and team name harmonization
2. Complete rank-size law analysis
3. θ-core calculations
4. Goal-based ranking analysis
5. Generation of all academic tables and figures
6. LaTeX output for paper presentation


REQUIREMENTS FOR REPRODUCING THE PUBLISHED RESULTS
-------------------------------------------------

Input data
    Data/Footballdata_24.xlsx, read from the first sheet. One row per team
    per season, with the columns Data, Rank, Team, Pt_adj, Pt, Played, Win,
    Tie, Loss, GF, GA, DR. The file holds 1,683 rows covering 94 Serie A
    seasons, from 1929-30 to 2024-25. The 1943-44 and 1944-45 seasons are
    absent because the championship was suspended during the war; 1945-46
    was played as regional groups and is retained but flagged in the text.
    Season size varies (14, 16, 18, 20 and, in 1947-48, 21 teams), which is
    why the θ-core ratio in Eq. (6) normalises by season length.

    The Team column in the source file carries import artefacts (repeated
    tokens such as "Roma Roma", non-breaking spaces, bracketed wiki
    references). These are cleaned in load_and_harmonize_data() rather than
    in the workbook, so the raw file stays as downloaded.

Interpreter and packages
    Python 3.9 or later. Required: pandas, numpy, scipy, scikit-learn,
    matplotlib, seaborn. The results reported in the paper were produced
    with Python 3.9.18, pandas 2.1.1, numpy 1.24.4, scipy 1.8.1,
    scikit-learn 1.3.1, matplotlib 3.8.0 and seaborn 0.12.2.

    numpy must be earlier than 2.0. The θ-core integrals call np.trapz,
    which numpy 2.0 removed in favour of np.trapezoid; under numpy 2.x the
    script raises AttributeError at the first θ-core calculation.

    Reading the .xlsx input needs openpyxl. matplotlib is switched to the
    Agg backend below, so the script runs headless and needs no display.

Determinism
    The rank-size fits are seeded (seed=42): fit_rank_size_laws() seeds both
    numpy's and the standard library's generators before fitting, and the
    same seed is handed to differential_evolution() in the Tier 2 fallback,
    so its population is identical between runs. Seasons are processed
    sequentially and no stage depends on dictionary or filesystem ordering.
    Within one installation the script is therefore exactly reproducible:
    re-running it on the same input reproduces every output bit for bit,
    and the only thing that changes is the date stamp in the filenames.

    Across scipy versions the picture is very slightly different, and it is
    worth being explicit about it. Re-running the analysis under scipy 1.8.1
    against the results reported here reproduces the tier provenance counts
    exactly, every theta-core index H_theta and ratio, every Kendall tau to
    the last bit, the team-level statistics, the selection tallies (UL in 89
    of 94 seasons, ZML in 5) and every R^2 to the three decimals the tables
    print. What moves is confined to the far decimals of the fits
    themselves: the largest discrepancy in R^2 across the 94 seasons is
    2e-05.

    That noise has one visible consequence. In a small number of seasons UL
    and ZML fit the data equally well -- in 1954 and 1988 the two agree to
    thirteen decimal places -- and the selection rule below takes whichever
    is fractionally ahead. Which one that is can flip between scipy builds,
    so the law named in the "Model" column may differ in those seasons
    (1946, 1948, 1954, 1988 and 2021 across the three ranking variables,
    when comparing scipy 1.8.1 with the environment used for the reported
    tables). Nothing measured changes when it does: the fitted curves are
    indistinguishable, so H_theta and epsilon_theta are identical in every
    one of those rows, and the overall tallies are unaffected. The one
    number that does move is the adjusted R^2 for 1954 and 1988, in the
    third decimal, because UL and ZML are penalised for a different number
    of parameters.

    This is a property of the data rather than of the code: those seasons
    genuinely do not discriminate between the two laws. It is the same
    near-tie reported in Files/r2_selection_diagnostics.txt, which records
    ZML matching or exceeding UL's raw R^2 in 5 of the 94 seasons for the
    points ranking.

Running it
    python Code/complete_pipeline_030926.py

    find_and_set_football_directory() locates the project root and makes it
    the working directory, so the script can be launched from the project
    root, from Code/, or from an IDE, and all paths below are relative to
    the root. Note that this also means importing this module for a one-off
    experiment changes the working directory as a side effect.

    A complete run takes roughly ten minutes on a desktop machine. Almost
    all of that is spent rasterising figures at 300 dpi, not on fitting:
    analysing the 94 seasons took 531 s, of which the bulk is the 282
    per-season θ-core area plots written under Plots/Areas/, while the
    manuscript tables and figures together took a further 25 s.

Checking a run against the published results
    The quickest confirmation that a run has reproduced the paper is the
    fitting provenance table, since it depends on every fit in the sample.
    Counting how many of the 94 seasons resolved at each tier should give,
    for Tier 1 and Tier 2 respectively:

        Points          EL 94 / 0     ZML 48 / 46    UL 92 / 2
        Goals For       EL 94 / 0     ZML 57 / 37    UL 94 / 0
        Goals Against   EL 94 / 0     ZML  5 / 89    UL 92 / 2

    which is what Table/fitting_tier_provenance.tex reports. Model selection
    should place UL first in 89 of the 94 seasons for the points ranking and
    ZML in the remaining 5, with mean R^2 of 0.958 and 0.983 respectively.

Outputs
    Table/    LaTeX table fragments, \\input by the manuscript
    Files/    the same tables as CSV, plus the convergence and selection
              diagnostics quoted in the response to the referees
    Plots/    figures, with the per-season θ-core area plots under
              Plots/Areas/{Pt,GF,GA}/

    Each table and figure is written twice: once under a stable name that
    the manuscript refers to, and once with the run date appended, so that
    earlier runs are not overwritten and results can be traced back to the
    run that produced them. Both copies have identical content.

    Running the script overwrites the stable-name files. If you need to
    keep the current manuscript outputs, copy Table/, Files/ and Plots/
    aside first.
"""

import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import time
import os
import re
import random
import unicodedata
from scipy.optimize import curve_fit
from scipy.optimize import differential_evolution  # a "global" search tool, explained in detail below
from sklearn.metrics import r2_score
from scipy.stats import kendalltau

warnings.filterwarnings('ignore')

# Console/log output uses Greek letters (theta, tau, epsilon) throughout this
# script's progress messages. An interactive console (e.g. Spyder's) already
# defaults to UTF-8, but a non-interactive run (CI, a scheduled task, output
# redirected to a file) can fall back to the legacy Windows codepage, which
# cannot encode them and crashes the run. Forcing UTF-8 here only affects how
# these print() messages are encoded; it changes no analysis, fitting, or
# table/figure output.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

# Round-2 reviewer comment 10: Figures 11-12 now show two seasons side by
# side rather than 2005-06 alone, so the reader can compare a typical season
# against the Calciopoli-sanctioned outlier within the same figure. 1937
# ("1936-37") is the season used as the sole illustrative example in the
# original submission; 2006 ("2005-06") is the sanctioned season, retained
# and now explicitly framed as an outlier (see the penalty-comparison table
# and the discussion of the two different sanction mechanisms used that
# season).
EXAMPLE_RANK_SIZE_YEARS = [1937, 2006]

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def save_plot_files(fig, base_filename, timestamp, plots_folder='Plots'):
    """
    Save each figure under a dated filename and a stable filename.

    The dated file preserves a reproducible run history, while the stable file
    keeps LaTeX figure references unchanged between pipeline runs.
    
    Parameters:
    - fig: matplotlib figure object
    - base_filename: base name without extension (e.g., 'rank_size_example')
    - timestamp: timestamp string for unique naming
    - plots_folder: folder to save plots in
    """
    # Ensure the target folder exists before writing image files.
    if not os.path.exists(plots_folder):
        os.makedirs(plots_folder)
    
    # Timestamped output is useful for auditing results from different runs.
    timestamped_path = f"{plots_folder}/{base_filename}_{timestamp}.png"
    fig.savefig(timestamped_path, dpi=300, bbox_inches='tight')
    
    # Generic output is the file name referenced by the manuscript.
    generic_path = f"{plots_folder}/{base_filename}.png"
    fig.savefig(generic_path, dpi=300, bbox_inches='tight')
    
    print(f"Plot saved as: {timestamped_path} and {generic_path}")
    
    return timestamped_path, generic_path

def format_table_display_text(value, preserve_latex_math=True):
    """
    Convert internal labels to presentation labels for exported tables.

    Data columns often use underscores for readability in Python. The exported
    tables use spaces instead, except for LaTeX math expressions where
    underscores are meaningful subscripts.
    """
    if not isinstance(value, str):
        return value

    # LaTeX math labels use underscores for subscripts; they do not appear as
    # literal underscores in the compiled table.
    if preserve_latex_math and value.startswith('$') and value.endswith('$'):
        return value

    text = value.replace('_', ' ')
    if not preserve_latex_math:
        latex_replacements = {
            '\\varepsilon': 'epsilon',
            '\\theta': 'theta',
            '\\tau': 'tau',
            '\\mathrm': '',
            '\\#': '#'
        }
        for source, replacement in latex_replacements.items():
            text = text.replace(source, replacement)
        text = re.sub(r'[{}$]', '', text)
        text = text.replace('\\', '')
        text = re.sub(r'\s+', ' ', text).strip()

    return text

def format_table_for_output(df, preserve_latex_math=True):
    """
    Return a display copy of a table without changing the analysis DataFrame.

    This keeps internal column names stable for computation while making CSV
    and LaTeX outputs easier to read.
    """
    display_df = df.copy()
    display_df.columns = [
        format_table_display_text(col, preserve_latex_math) for col in display_df.columns
    ]
    display_df.index = [
        format_table_display_text(idx, preserve_latex_math) for idx in display_df.index
    ]
    display_df.index.name = format_table_display_text(display_df.index.name, preserve_latex_math)

    for col in display_df.columns:
        if pd.api.types.is_object_dtype(display_df[col]) or pd.api.types.is_string_dtype(display_df[col]):
            display_df[col] = display_df[col].map(
                lambda value: format_table_display_text(value, preserve_latex_math)
            )

    return display_df

def save_display_csv(df, filepath, **kwargs):
    """Save a CSV with presentation labels while preserving the input DataFrame."""
    format_table_for_output(df, preserve_latex_math=False).to_csv(filepath, **kwargs)

def format_negative_numbers_for_latex(latex_content):
    """
    Wrap negative numeric table cells in math mode.

    LaTeX text-mode hyphens do not render as mathematical minus signs, so this
    pass improves table typography without changing the numeric values.
    """
    negative_number_cell = re.compile(
        r'(?P<prefix>(?:^|&)\s*)'
        r'(?P<number>-\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'
        r'(?P<suffix>\s*(?=&|\\\\))',
        re.MULTILINE
    )

    return negative_number_cell.sub(
        lambda match: (
            f"{match.group('prefix')}"
            f"${match.group('number')}$"
            f"{match.group('suffix')}"
        ),
        latex_content
    )

def set_rank_axis_start(ax, max_rank=None, right_padding=5):
    """
    Start the x-axis at 0 and leave padding after the last rank.

    Rank-size figures have no rank 0, so the first explicit tick is rank 1.
    The right padding leaves space for team labels near the final rank.
    """
    if max_rank is None:
        ax.set_xlim(left=0)
        upper_limit = None
    else:
        upper_limit = max_rank + right_padding
        ax.set_xlim(0, upper_limit)
    ax.margins(x=0)

    ticks = list(ax.get_xticks())
    ticks.append(1)
    if upper_limit is not None:
        ticks.append(upper_limit)
    if upper_limit is not None:
        ticks = [tick for tick in ticks if 1 <= tick <= upper_limit]
    else:
        ticks = [tick for tick in ticks if tick >= 1]
    ticks = np.array(sorted(set(ticks)))
    ax.set_xticks(ticks)

# =============================================================================
# Working Directory Setup
# =============================================================================

def find_and_set_football_directory():
    """
    Locate the project folder and make it the working directory.

    The script writes tables, figures, and CSV files using relative paths. This
    lookup allows the same script to run from the project root, the Code folder,
    or a common OneDrive location.
    """
    import os
    from pathlib import Path

    target_folder = "Football_big_data"
    required_folders = ['Data', 'Code', 'Table', 'Files', 'Plots']

    base_paths = [
        Path.cwd(),
        Path.cwd().parent,
        Path.cwd().parent.parent,
        Path.home(),
        Path.home() / "OneDrive",
        Path.home() / "OneDrive - London South Bank University",
        Path.home() / "OneDrive - London South Bank University" / "Research",
    ]

    # Search likely user and OneDrive locations on local drives.
    for drive in ['C:', 'D:', 'E:', 'F:']:
        drv = Path(f"{drive}:\\")
        users = drv / "Users"
        if users.exists():
            for u in users.iterdir():
                if u.is_dir():
                    base_paths.extend([
                        u / "OneDrive",
                        u / "OneDrive - London South Bank University",
                        u / "OneDrive - London South Bank University" / "Research",
                    ])
        # Include root-level OneDrive installs.
        base_paths.extend([
            drv / "OneDrive",
            drv / "OneDrive - London South Bank University",
            drv / "OneDrive - London South Bank University" / "Research",
        ])

    found_path = None
    for base in base_paths:
        if not base.exists():
            continue
        # Check the direct child first before walking subdirectories.
        candidate = base / target_folder
        if candidate.is_dir():
            found_path = candidate
            break
        # Limit the recursive search depth to avoid scanning entire drives.
        for root, dirs, _ in os.walk(base):
            rel_parts = Path(root).relative_to(base).parts
            if rel_parts and len(rel_parts) > 3:
                dirs[:] = []  # stop descending further
                continue
            if target_folder in dirs:
                found_path = Path(root) / target_folder
                break
        if found_path:
            break

    if found_path:
        os.chdir(found_path)
        print(f"Working directory set to: {found_path}")
        for f in required_folders:
            (found_path / f).mkdir(exist_ok=True)
        return str(found_path)

    current = Path.cwd()
    print(f"Football_big_data not found. Using current directory: {current}")
    return str(current)


PROJECT_ROOT = find_and_set_football_directory()
# Plotting style used across all figures.
plt.style.use('classic')
sns.set_palette("husl")

print("="*80)
print("COMPLETE FOOTBALL ANALYSIS PIPELINE")
print("="*80)
print("Starting comprehensive analysis...")

# =============================================================================
# Core Mathematical Functions
# =============================================================================

def exponential_law(r, A, alpha):
    """Evaluate the Exponential Law used for rank-size fitting, Equation (2)."""
    return A * np.exp(-alpha * np.array(r))

def zipf_mandelbrot_law(r, B, beta, gamma):
    """Evaluate the Zipf-Mandelbrot Law used for rank-size fitting, Equation (3)."""
    return B / ((np.array(r) + beta) ** gamma)

def universal_law(r, C, psi, zeta, phi, xi, R):
    """Evaluate the Universal Law used for rank-size fitting, Equation (4)."""
    r = np.array(r)
    numerator = C * (R + 1 - r + psi) ** zeta
    denominator = (R * (r + phi)) ** xi
    return numerator / denominator

def calculate_theta_core_index(f_values, ranks, year, theta=0.5, plot=False, savepath=None, show=False, return_theta_series=False, external_ax=None):
    """
    Compute the discrete theta-core rank index from fitted rank-size values.

    The calculation follows Definition 1 and Equation (5):
    theta = [integral_1^H f(r) dr - (H - 1) f(H) / 2]
            / [integral_1^R f(r) dr - (R - 1) f(R) / 2].

    The fitted values are used directly for the index calculation. The optional
    plot adds a visual baseline only to make the shaded regions easier to read.

    Parameters
    ----------
    f_values : array-like
        Fitted values f(r) at each rank.
    ranks : array-like
        Consecutive ranks, assumed to start at 1.
    year : int
        Season year used in plot labels and output filenames.
    theta : float
        Threshold in [0, 1] used to define H_theta.
    plot : bool
        If True, save a diagnostic figure showing the selected theta-core area.
    savepath : str or None
        Subfolder name for area plots when plot=True.
    show : bool
        If True, show the figure interactively instead of closing it.
    return_theta_series : bool
        If True, also return theta values for every feasible H_theta.
    external_ax : matplotlib Axes or None
        If provided, draw the diagnostic plot onto this existing axis
        instead of creating (and saving/closing) a new standalone figure.
        Used to combine several seasons' panels into one multi-panel figure
        (e.g. the manuscript's two-panel illustrative figure); the caller
        is then responsible for saving and closing the shared figure.

    Returns
    -------
    H_theta : int
        Smallest rank whose corrected partial area reaches the theta threshold.
    theta_series : dict, optional
        Mapping from H_theta values to their associated theta values.
    """
    R = int(max(ranks))
    
    # Use numeric arrays so integration and slicing are consistent across inputs.
    f_values = np.asarray(f_values, dtype=float)
    ranks = np.asarray(ranks, dtype=float)

    # Denominator of Equation (5), computed from the fitted rank-size curve.
    total_area = np.trapz(f_values, ranks)
    denom = total_area - ( (R - 1) * f_values[-1] ) / 2.0
    target_area = theta * denom
    
    # Optional series used by the temporal theta-evolution plots.
    theta_series = {}
    if return_theta_series and denom != 0:
        for h in range(1, R + 1):
            h_idx = h - 1
            if h_idx < len(f_values):
                partial_area = np.trapz(f_values[:h_idx+1], ranks[:h_idx+1])
                corrected_partial = partial_area - (h - 1) * f_values[h_idx] / 2.0
                theta_h = corrected_partial / denom if denom != 0 else 0
                theta_series[h] =  theta_h

    # Find the first rank where the corrected partial area reaches the threshold.
    H_theta = R
    for i, rank in enumerate(ranks[:-1]):
        partial_area = np.trapz(f_values[:i+2], ranks[:i+2])
        corrected_partial = partial_area - (rank - 1) * f_values[i+1] / 2.0

        if corrected_partial >= target_area:
            H_theta = rank + 1
            break
    
    # Skip plotting for the main batch calculations.
    if not plot:
        if return_theta_series:
            return H_theta, theta_series
        else:
            return H_theta
    
    # Plotting baseline for the shaded areas.
    baseline = 0
    f_values_corrected = f_values - baseline
    
    # Diagnostic plot for the selected season and ranking variable.
    if external_ax is not None:
        ax = external_ax
        fig = ax.figure
    else:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    
    # Fitted rank-size curve.
    ax.plot(ranks, f_values, marker='o', lw=1.5, label='f(r)', zorder=3)
    
    # Oblique reference line from the first rank baseline to f(R).
    R = int(max(ranks))
    slope = (f_values[-1] - 0) / (R - 1)   # line from (1,0) to (R,f(R))
    baseline_line = slope * (ranks - 1)

    R = int(max(ranks))
    yR = f_values[-1]
    ax.plot([1, R], [0, yR], color='black', linestyle='--',
            alpha=0.7, zorder=2)    

    # Total denominator area shown for interpretation.
    ax.fill_between(ranks, f_values, baseline_line, alpha=0.15, 
                    label=f'Total area', zorder=1)
    
    # Partial area up to H_theta.
    mask = ranks <= H_theta
    true_idx = np.flatnonzero(mask)
    if true_idx.size:
        i1 = int(true_idx[-1])  # last True
    
        ix1 = np.flatnonzero(ranks == 1.0)
        i0 = int(ix1[0]) if ix1.size else int(np.searchsorted(ranks, 1.0, side='left'))
        i0 = max(0, min(i0, i1))
    
        x0, y0 =1, baseline
        x1, y1 = ranks[i1], f_values[i1]
    
        if x1 > x0:
            y_line_all = y0 + (y1 - y0) * (ranks - x0) / (x1 - x0)
            seg_mask = mask & (ranks >= x0) & (ranks <= x1)
    
            ax.fill_between(
                ranks, f_values, y_line_all,
                where=seg_mask, interpolate=False,
                alpha=0.35, 
                label=fr'$\theta$-core area ($H_\theta$ = {int(H_theta)})',
                zorder=2
            )
    
    # Mark the estimated theta-core rank.
    ax.axvline(H_theta, linestyle='--', lw=1.2, color='red', 
               label=r'$\bar H_\theta$', zorder=4)
    
    # Horizontal zero baseline.
    ax.axhline(baseline, linestyle=':', color='gray', alpha=0.7, zorder=4)
    
    # Label the theta threshold used for this calculation. Positioned in the
    # upper-right corner, right-aligned and stacked immediately below the
    # legend (also upper-right, 4 fixed entries so its height is stable
    # across seasons), so this box never sits where the H_theta dashed
    # vertical line happens to fall. zorder is set high as a second line of
    # defence: the box's opaque background will sit in front of (and hide
    # the parts of) any line that ends up passing behind it regardless.
    ax.text(0.98, 0.73, rf'$\theta = {theta:.2f}$', transform=ax.transAxes,
            va='top', ha='right', fontsize=11, zorder=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))

    # Display the corrected area fraction from the same formula used above.
    H_theta_idx = int(H_theta - 1)
    if H_theta_idx < len(f_values):
        partial_area_original = np.trapz(f_values[:H_theta_idx+1], ranks[:H_theta_idx+1])
        corrected_partial_original = partial_area_original - (H_theta - 1) * f_values[H_theta_idx] / 2.0
        area_fraction = corrected_partial_original / denom if denom != 0 else 0
        ax.text(0.98, 0.61, f'Area fraction = {area_fraction:.3f}',
                transform=ax.transAxes, va='top', ha='right', fontsize=10, zorder=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.9))
    # Vertices:
    # A = (1, max f), B = (1, baseline), C = (H_theta, f(H_theta))
    y_max = float(np.nanmax(f_values))
    y_base = float(baseline)
    H_star = float(np.clip(H_theta, np.min(ranks), np.max(ranks)))
    y_H = float(np.interp(H_star, ranks, f_values))
    
    # Centroid of the triangle used to label region U.
    x_c = (1.0 + 1.0 + H_star) / 3.0
    y_c = (y_max + y_base + y_H) / 3.0
    
    # Place the label at the centroid in data coordinates.
    ax.text(x_c, y_c, "U", ha='center', va='center',
            fontsize=12, fontweight='bold', zorder=6, clip_on=True)

    # Vertices: A(Htheta, baseline), B(1, baseline), C(Htheta, f(Htheta)).
    def y_base_fun(x):
        """Evaluate the oblique plotting baseline at rank x."""
        return slope * (x - 1)
    H_star = float(np.clip(H_theta, np.min(ranks), np.max(ranks)))
    yH = float(np.interp(H_star, ranks, f_values))
    
    xA, yA = H_star, y_base_fun(H_theta)
    xB, yB = 1.0,  float(baseline)
    xC, yC = H_star, yH
    
    # Centroid
    xW = (xA + xB + xC) / 3.0
    yW = (yA + yB + yC) / 3.0
    
    # Draw the region label at the centroid.
    ax.text(xW, yW, "W", ha='center', va='center',
            fontsize=12, fontweight='bold', zorder=6, clip_on=True)
    
    # Triangle: A(Htheta, baseline), B(r_max, f(r_max)), C(Htheta, f(Htheta)).
    H_star = float(np.clip(H_theta, np.min(ranks), np.max(ranks)))
    x_max  = float(np.nanmax(ranks))
    y_base = y_base_fun(H_theta)
    y_H    = float(np.interp(H_star, ranks, f_values))
    
    # Centroid
    xV = (H_star + x_max + H_star) / 3.0
    yV = (y_base + y_base + y_H) / 3.0
    
    ax.text(xV, yV, "V", ha='center', va='center',
            fontsize=12, fontweight='bold', zorder=6, clip_on=True)
    
    # Y tick for baseline
    yt = list(ax.get_yticks())
    if not np.any(np.isclose(yt, baseline)):
        yt.append(baseline)
    yt = np.array(sorted(yt))
    ylabels = [f'{baseline:.1f}' if np.isclose(t, baseline) else f'{t:g}' for t in yt]
    ax.set_yticks(yt)
    ax.set_yticklabels(ylabels)
    
    # Area plots stop just after the final observed rank, but ticks end at R.
    # The axis itself starts at 0 (so rank 1's bar/point is not flush against
    # the plot frame), but 0 is never added as a tick below, so the leftmost
    # visible tick label is rank 1, exactly as before.
    x_axis_max = R + 1
    ax.set_xlim(0, x_axis_max)
    ax.margins(x=0)
    xt = [tick for tick in ax.get_xticks() if 1 <= tick <= R]
    if not np.any(np.isclose(xt, 1)):
        xt.append(1)
    if not np.any(np.isclose(xt, H_theta)):
        xt.append(H_theta)
    if not np.any(np.isclose(xt, R)):
        xt.append(R)
    xt = np.array(sorted(xt))
    fmtH = f'{H_theta:.0f}' if np.isclose(H_theta, round(H_theta)) else f'{H_theta:.2f}'
    ax.set_xticks(xt)
    ax.set_xticklabels([fmtH if np.isclose(t, H_theta) else f'{t:g}' for t in xt])
    for lbl, t in zip(ax.get_xticklabels(), xt):
        if np.isclose(t, H_theta):
            lbl.set_color('red'); lbl.set_fontweight('bold')

    ax.set_xlabel('Rank r', fontsize=12)
    ax.set_ylabel('f(r)', fontsize=12)
    ax.set_title(f'$\\theta$-core-rank index, year: {year}, Eq. (5)', fontsize=14)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(alpha=0.25)

    if external_ax is None:
        # Only save/close the figure here when we created it ourselves;
        # when drawing onto a caller-supplied axis (external_ax), the
        # caller owns the figure's file-saving and lifecycle.
        if savepath is not None:
            # Create the area-plot folder on demand.
            import os
            areas_dir = os.path.join('Plots', 'Areas', savepath)
            os.makedirs(areas_dir, exist_ok=True)
            fig.savefig(os.path.join(areas_dir, savepath + '-' + f'Area-H-{H_theta}-{year}.png'),
                       bbox_inches='tight', dpi=300)

        if show:
            plt.show()
        else:
            plt.close(fig)

    # Return the index, and optionally the full theta series.
    if return_theta_series:
        return H_theta, theta_series
    else:
        return H_theta

def calculate_theta_core_ratio(H_theta, R):
    """
    Calculate the theta-core-rank ratio epsilon_theta, Equation (6).

    The ratio normalizes H_theta by season size, allowing seasons with
    different numbers of teams to be compared.
    """
    return (H_theta - 1) / (R - 1)

# =============================================================================
# Data Loading and Harmonization
# =============================================================================

def load_and_harmonize_data():
    """
    Load the source workbook and standardize the team-season data.

    The harmonization step maps historical and variant team names to a single
    canonical label, which is required before computing season-level rankings
    and cross-season summaries.
    """
    print("\n1. LOADING AND HARMONIZING DATA")
    print("-" * 50)
    
    # The working directory is set once at startup.
    cwd = os.getcwd()
    
    # Load the source workbook from the project Data folder.
    file_path = os.path.join(cwd, "Data", "Footballdata_24.xlsx")
    print(f"Loading data from: {file_path}")
    
    if not os.path.exists(file_path):
        print(f"Error: Data file not found at {file_path}")
        print("Please ensure the Footballdata_24.xlsx file is in the Data folder")
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    df = pd.read_excel(file_path)
    
    print(f"Original data: {len(df)} records, {df['Team'].nunique()} unique teams")
    
    # Extract the season year from the source date field.
    df['Year'] = df['Data'].apply(lambda x: int(str(x).split('-')[1]) if '-' in str(x) else int(x))
    
    # Clean names before applying canonical mappings.
    print("Cleaning team names...")
    
    # Remove common imported text artefacts.
    df['Team'] = df['Team'].astype(str)
    df['Team'] = df['Team'].apply(lambda x: re.sub(r'\xa0', ' ', x))  # Remove non-breaking spaces
    df['Team'] = df['Team'].apply(lambda x: re.sub(r'\[.*?\]', '', x))  # Remove wiki references
    df['Team'] = df['Team'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())  # Normalize spaces
    
    def fix_duplicated_words(name):
        """Collapse names where the first word is repeated, for example 'Roma Roma'."""
        words = name.split()
        if len(words) >= 2 and words[0] == words[1]:
            return words[0]
        return name
    
    df['Team'] = df['Team'].apply(fix_duplicated_words)
    
    print(f"After cleaning: {df['Team'].nunique()} unique teams")
    
    # Apply Italian squadra harmonization.
    print("Applying Italian Squadra harmonization...")
    
    harmonization_rules = {
        # Major teams with canonical Italian squadra names.
        'Milan': 'AC Milan',
        'Milano': 'AC Milan',
        'Inter': 'FC Internazionale',
        'Inter Milan': 'FC Internazionale',
        'Internazionale': 'FC Internazionale',
        'Juventus': 'Juventus FC',
        'Roma': 'AS Roma',
        'Lazio': 'SS Lazio',
        'Napoli': 'SSC Napoli',
        'Fiorentina': 'ACF Fiorentina',
        'Atalanta': 'Atalanta BC',
        'Bologna': 'Bologna FC',
        'Torino': 'Torino FC',
        'Genoa': 'Genoa CFC',
        'Genova': 'Genoa CFC',  # Alternative name used in source records.
        'Sampdoria': 'UC Sampdoria',
        'Cagliari': 'Cagliari Calcio',
        'Udinese': 'Udinese Calcio',
        'Palermo': 'US Palermo',
        'Catania': 'US Catania',
        'Bari': 'AS Bari',
        'Lecce': 'US Lecce',
        'Parma': 'Parma Calcio',
        'Brescia': 'Brescia Calcio',
        'Empoli': 'Empoli FC',
        'Chievo': 'AC Chievo Verona',
        'Verona': 'Hellas Verona FC',
        'Hellas Verona': 'Hellas Verona FC',
        'Sassuolo': 'US Sassuolo',
        'Spezia': 'Spezia Calcio',
        'Venezia': 'Venezia FC',
        'Reggina': 'Reggina Calcio',
        'Pescara': 'Pescara Calcio',
        'Livorno': 'US Livorno',
        'Novara': 'US Novara',
        'Cremonese': 'US Cremonese',
        'Cesena': 'Cesena FC',
        'Carpi': 'Carpi FC',
        'Crotone': 'FC Crotone',
        'Benevento': 'Benevento Calcio',
        'Frosinone': 'Frosinone Calcio',
        'Salernitana': 'US Salernitana',
        'Monza': 'AC Monza',
        'Como': 'Como 1907',
        'Alessandria': 'US Alessandria',
        'Ambrosiana': 'FC Internazionale',
        'Ambrosiana-Inter': 'FC Internazionale',
        'Ancona': 'US Ancona',
        'Ascoli': 'Ascoli Calcio',
        'Avellino': 'US Avellino',
        'Casale': 'Casale FBC',
        'Catanzaro': 'US Catanzaro',
        'Foggia': 'US Foggia',
        'Lecco': 'Calcio Lecco',
        'Legnano': 'AC Legnano',
        'Liguria': 'US Liguria',
        'Lucchese': 'AS Lucchese',
        'Mantova': 'AC Mantova',
        'Messina': 'ACR Messina',
        'Modena': 'Modena FC',
        'Padova': 'Calcio Padova',
        'Perugia': 'AC Perugia',
        'Piacenza': 'Piacenza Calcio',
        'Pisa': 'Pisa SC',
        'Pistoiese': 'US Pistoiese',
        'Pro Patria': 'Aurora Pro Patria',
        'Pro Vercelli': 'US Pro Vercelli',
        'Reggiana': 'AC Reggiana',
        'Siena': 'AC Siena',
        'Ternana': 'Ternana Calcio',
        'Treviso': 'Treviso FBC',
        'Triestina': 'US Triestina',
        'Varese': 'AS Varese',
        'Vicenza': 'Vicenza Calcio',
        'Sampierdarenese': 'UC Sampierdarenese'
    }
    
    # Apply exact-name replacements and count affected records.
    changes_made = 0
    for original, canonical in harmonization_rules.items():
        mask = df['Team'] == original
        if mask.any():
            df.loc[mask, 'Team'] = canonical
            changes_made += mask.sum()
    
    print(f"Harmonization completed: {changes_made} records updated")
    print(f"Final unique teams: {df['Team'].nunique()}")
    
    # Create point-system and goal-balance columns used in later analysis.
    df['Pt_adj'] = df['Pt_adj'].fillna(0)
    df['Pt_No_Pen'] = df['Pt'] - df['Pt_adj']
    df['Pt_2'] = (df['Win'] * 2) + df['Tie']   # 2-point system
    df['Pt_3'] = (df['Win'] * 3) + df['Tie']   # 3-point system
    df['GD'] = df['GF'] - df['GA']             # Goal difference
    df['GT'] = df['GF'] + df['GA']             # Total goals
    
    # Reconcile the points column with the published final rank.
    #
    # The rank-size fits require points to decrease as rank increases. In a
    # handful of seasons the published table does not satisfy this, because a
    # club was sanctioned by being moved down the table rather than by having
    # points deducted. The clearest case is Juventus in 2005-06 (Calciopoli):
    # the club finished the season with the highest points total on the field
    # (91) but was legally placed last, so its official rank is 20 while its
    # points are the largest in the season.
    #
    # Where that happens the offending entry is set to 0 points and the
    # displaced amount is recorded in Pt_adj, so the ranking variable is
    # consistent with the official standings while the on-field total remains
    # recoverable. The loop repeats because zeroing one entry can expose
    # another below it. Clubs sanctioned by an ordinary points deduction
    # (Milan, Fiorentina, Lazio) need no treatment here: their published
    # points already reflect the penalty. Both mechanisms are tabulated in
    # Table/penalty_comparison.tex.
    print("Fixing ranking inconsistencies...")
    dates = df['Data'].unique()
    for date in dates:
        season_mask = df['Data'] == date
        season_data = df[season_mask].copy()
        
        # Detect cases where a lower-ranked team has more points than the row above.
        pos = season_data.sort_values('Rank')['Pt'].diff() > 0
        while pos.any():
            # Store the adjustment separately so the corrected points remain traceable.
            problem_indices = pos[pos].index
            df.loc[problem_indices, 'Pt_adj'] = - df.loc[problem_indices, 'Pt'].values
            df.loc[problem_indices, 'Pt'] = 0
            
            # Recheck the season until the ranking is monotonic.
            season_data = df[season_mask].copy()
            pos = season_data.sort_values('Rank')['Pt'].diff() > 0
    
    print(f"Data preprocessing complete!")
    print(f"Years covered: {df['Year'].min()} - {df['Year'].max()}")
    print(f"Total seasons: {df['Year'].nunique()}")
    
    return df

# =============================================================================
# Rank-Size Law Analysis
# =============================================================================

def fit_rank_size_laws(points, ranks, seed = 42):
    """
    Fit the three candidate rank-size laws and select the highest R2 model.

    Each season and ranking variable is fitted independently. Failed nonlinear
    fits are retained with sentinel values so the caller can still compare the
    remaining candidate laws.
    """
    values = points
    import numpy as np
    import random

    np.random.seed(seed)
    random.seed(seed)

    results = {}
    ranks = np.array(ranks)
    values = np.array(values)
    R = max(ranks)

    # Heuristic starting values for the nonlinear optimizers.
    A0 = max(values)
    alpha0 = 1.0 / (np.max(ranks) + 1)
    B0 = max(values)
    beta0 = 1.0
    gamma0 = 1.0
    C0 = max(values)
    psi0 = 1.0
    zeta0 = 1.0
    phi0 = 1.0
    xi0 = 1.0

    # Exponential Law fit.
    try:
        popt_el, _ = curve_fit(
            exponential_law, ranks, values,
            p0=[A0, alpha0],
            bounds=(0, np.inf), maxfev=5000
        )
        y_pred_el = exponential_law(ranks, *popt_el)
        r2_el = r2_score(values, y_pred_el)
        rmse_el = np.sqrt(np.mean((values - y_pred_el)**2))
        results['EL'] = {'params': popt_el, 'r2': r2_el, 'rmse': rmse_el, 'fitted': y_pred_el}
    except:
        results['EL'] = {'params': None, 'r2': -np.inf, 'rmse': np.inf, 'fitted': None}

    # Zipf-Mandelbrot Law fit.
    try:
        popt_zml, _ = curve_fit(
            zipf_mandelbrot_law, ranks, values,
            p0=[B0, beta0, gamma0],
            bounds=(0, np.inf), maxfev=5000
        )
        y_pred_zml = zipf_mandelbrot_law(ranks, *popt_zml)
        r2_zml = r2_score(values, y_pred_zml)
        rmse_zml = np.sqrt(np.mean((values - y_pred_zml)**2))
        results['ZML'] = {'params': popt_zml, 'r2': r2_zml, 'rmse': rmse_zml, 'fitted': y_pred_zml}
    except:
        results['ZML'] = {'params': None, 'r2': -np.inf, 'rmse': np.inf, 'fitted': None}

    # Universal Law fit.
    try:
        popt_ul, _ = curve_fit(
            lambda r, C, psi, zeta, phi, xi: universal_law(r, C, psi, zeta, phi, xi, R),
            ranks, values,
            p0=[C0, psi0, zeta0, phi0, xi0],
            bounds=(0, np.inf), maxfev=5000
        )
        y_pred_ul = universal_law(ranks, *popt_ul, R)
        r2_ul = r2_score(values, y_pred_ul)
        rmse_ul = np.sqrt(np.mean((values - y_pred_ul)**2))
        results['UL'] = {'params': list(popt_ul) + [R], 'r2': r2_ul, 'rmse': rmse_ul, 'fitted': y_pred_ul}
    except:
        results['UL'] = {'params': None, 'r2': -np.inf, 'rmse': np.inf, 'fitted': None}

    # Selection is on raw R^2, with RMSE reported as a complementary
    # diagnostic. Because the three laws are separately fitted nonlinear
    # specifications rather than a nested linear family, R^2 is not forced to
    # increase with the parameter count: ZML matches or exceeds UL in 5 of the
    # 94 seasons for the points ranking. Adjusted R^2 is computed as well (see
    # fit_rank_size_laws_robust) and the selections the two criteria imply are
    # compared in Files/r2_selection_diagnostics.txt.
    best_model = max(results.keys(), key=lambda k: results[k]['r2'])
    return results, best_model


# =============================================================================
# Robust rank-size fitting (added 2026-08-19, in response to the referees)
# =============================================================================
#
# fit_rank_size_laws() above fits each law from a single starting guess under
# a fixed evaluation budget (curve_fit, maxfev=5000). Where that local search
# does not converge, the law is stored with r2 = -inf and so drops out of the
# model comparison for that season.
#
# A convergence audit over the whole sample showed this is not a rare event.
# Under the original procedure ZML fails to converge in 46 of the 94 seasons
# for the points ranking, and in 89 of 94 for goals against; UL fails in 2
# seasons for points and goals against. The three laws were therefore being
# compared over different, and possibly not representative, subsets of
# seasons, and the mean R^2 reported per law was computed over different
# sets of seasons. The audit is saved as
# Files/model_convergence_check_18082026.csv.
#
# fit_rank_size_laws_robust() below adds a second stage, applied uniformly to
# every law in every season rather than to a hand-picked list of known
# failures:
#
#   Tier 1  the original procedure, unchanged. If it converges, its estimate
#           is kept exactly as it was and nothing further runs for that law.
#   Tier 2  differential_evolution() over a wide but finite box, run only for
#           the laws that failed at Tier 1. Being population-based, it does
#           not depend on a starting guess. Its best candidate is taken
#           directly, without further polishing (polish=False).
#
# In practice EL always converges at Tier 1 and UL nearly always does, so
# Tier 2 is reached mostly for ZML.
#
# An intermediate variant -- differential_evolution followed by a curve_fit
# polish -- was implemented and then dropped. At the same evaluation budget
# the polish step fails wherever Tier 1 has already failed, so it changed
# nothing. Given a much larger budget it does converge, but along a nearly
# flat ridge of the objective surface where parameter sets differing by many
# orders of magnitude (scale parameters of order 1e54) produce almost
# identical fitted curves. Those are marginally better numerical fits whose
# parameters cannot be reported as calibrated constants, so the two-tier
# scheme was kept.
#
# Bounds. Tier 2 constrains every parameter to be non-negative, matching
# Tier 1's bounds=(0, np.inf) exactly. For ZML this is stricter than the
# definition in the paper requires, since beta is not restricted to be
# positive there, but it guarantees that Tier 2 never succeeds under a weaker
# constraint than Tier 1 would have applied.
#
# Goodness of fit. R^2 and adjusted R^2 are computed from the residuals of
# the fit that was actually retained, in one place, rather than by
# reconstructing the fitted curve separately: Tier 1 estimates take
# curve_fit's own residuals (full_output=True), Tier 2 estimates take the
# residuals of differential_evolution's best parameter set. Adjusted R^2 is
# reported alongside raw R^2 because the three laws use 2, 3 and 5 parameters.
#
# Provenance. Every estimate records the tier and the method that produced
# it, so the composition of the final results can be audited; this is what
# Table/fitting_tier_provenance.tex reports. fit_rank_size_laws_robust() takes
# and returns the same shapes as fit_rank_size_laws(), so the two can be run
# on the same season and compared directly. See
# Code/compare_fitting_methods_190826.py for a small check on selected
# seasons, and Code/compare_fitting_methods_full_190826.py for the full
# season-by-season comparison.

def adjusted_r2_score(r2, n_points, n_params):
    """
    Adjusted R^2, penalising the number of fitted parameters.

        adjusted R^2 = 1 - (1 - R^2) * (n - 1) / (n - p - 1)

    Reported alongside the raw R^2 because the three candidate laws are not
    equally parameterised (EL 2, ZML 3, UL 5), so a comparison on raw R^2
    alone invites the objection that the criterion favours the more flexible
    specification.

    Returns NaN when n - p - 1 <= 0, which the smallest seasons in the sample
    do not reach but which would otherwise divide by zero.
    """
    if n_points - n_params - 1 <= 0:
        return float('nan')
    return 1 - (1 - r2) * (n_points - 1) / (n_points - n_params - 1)


def _sse_objective(params, model_func, ranks, values):
    """
    Sum of squared errors for one candidate parameter set.

    This is the objective minimised by differential_evolution() at Tier 2.
    Least squares is used here to match Tier 1: curve_fit minimises the same
    quantity, so an estimate obtained at either tier is the solution to the
    same optimisation problem, found by a different search.
    """
    predicted = model_func(ranks, *params)
    return np.sum((predicted - np.asarray(values, dtype=float)) ** 2)


# Tier 2 specification for each law: the model function, its parameter count,
# and the search box explored by differential_evolution().
#
# differential_evolution() requires finite bounds, so Tier 1's
# bounds=(0, np.inf) cannot be passed through as it stands. The boxes below
# express the same non-negativity constraint over a range wide enough not to
# bind in practice, scaled to the data (points run from roughly 15 to 90, and
# ranks from 1 to 21, across this sample). Only the search strategy differs
# between the two tiers, not the admissible parameter region.
#
# UL is the exception to the table: its function also takes R, the number of
# teams in the season, so it is constructed per season in the caller.
_LAW_SPECS_FOR_FALLBACK = {
    'EL': {
        'func': lambda r, A, alpha: exponential_law(r, A, alpha),
        'n_params': 2,
        'de_bounds_fn': lambda max_val: [(0, 5 * max_val), (0, 3)],
    },
    'ZML': {
        'func': lambda r, B, beta, gamma: zipf_mandelbrot_law(r, B, beta, gamma),
        'n_params': 3,
        # beta is kept non-negative, matching Tier 1's bounds exactly (see
        # note above): this is a valid, if more conservative, constraint
        # for this law, not the tightest bound its definition would permit.
        'de_bounds_fn': lambda max_val: [(0, 8 * max_val), (0, 30), (0, 8)],
    },
    'UL': {
        # UL also needs R (the number of teams that season), so its function
        # is built fresh per season further down, not fixed here.
        'func': None,
        'n_params': 5,
        'de_bounds_fn': lambda max_val: [(0, 15 * max_val), (0, 30), (0, 15), (0, 30), (0, 15)],
    },
}


def _fit_one_law_tier_2_de_search(law_name, model_func, n_params, de_bounds,
                                   ranks_arr, values, sst, n_points, seed):
    """
    Tier 2 fit for a single law, reached only when Tier 1 has failed for it.

    Runs differential_evolution() over the bounded search box and keeps its
    best candidate directly; see the section comment above for why the
    curve_fit polishing step that once followed was dropped. The returned
    dictionary has the same shape as a Tier 1 result, with 'tier' and
    'method' recording how the estimate was obtained.
    """
    # Passing the seed through fixes the initial population, so the search is
    # reproducible run to run.
    de_result = differential_evolution(
        _sse_objective,
        bounds=de_bounds,
        args=(model_func, ranks_arr, values),
        seed=seed,
        polish=False,
        maxiter=300,
        popsize=20,
        tol=1e-8,
    )
    de_params = de_result.x
    de_predicted = model_func(ranks_arr, *de_params)
    de_sse = float(np.sum((de_predicted - values) ** 2))
    de_r2 = 1 - de_sse / sst if sst > 0 else float('nan')
    de_rmse = float(np.sqrt(np.mean((de_predicted - values) ** 2)))
    return {
        'params': de_params, 'r2': de_r2, 'adj_r2': adjusted_r2_score(de_r2, n_points, n_params),
        'rmse': de_rmse, 'fitted': de_predicted,
        'tier': 2, 'method': 'DE_search',
    }


def fit_rank_size_laws_robust(points, ranks, seed=42):
    """
    Fit the three candidate rank-size laws with the two-tier procedure
    described in the section comment above:

        Tier 1 - fit_rank_size_laws() above, unchanged.
        Tier 2 - differential_evolution(), run only for the laws Tier 1
                 failed to converge on.

    Takes and returns the same shapes as fit_rank_size_laws() (one result
    dictionary per law, plus the selected law), so the two procedures can be
    run on the same season and compared. Each result additionally carries
    'tier' and 'method', which is what the provenance table reports.
    """
    values = np.asarray(points, dtype=float)
    ranks_arr = np.asarray(ranks, dtype=float)
    n_points = len(values)
    R = max(ranks_arr)

    # Total sum of squares, the denominator of R^2 = 1 - SSE / SST for every
    # law below.
    sst = np.sum((values - np.mean(values)) ** 2)

    # Tier 1: the original procedure, unmodified. Any law that converges here
    # keeps that estimate and is not refitted.
    tier1_results, _ = fit_rank_size_laws(points, ranks, seed=seed)

    final_results = {}
    for law_name, tier1_result in tier1_results.items():
        if tier1_result['params'] is not None:
            # Converged at Tier 1: keep the estimate untouched and only add
            # the 'adj_r2', 'tier' and 'method' fields, so that Tier 1 and
            # Tier 2 results have the same keys downstream.
            n_params = _LAW_SPECS_FOR_FALLBACK[law_name]['n_params']
            enriched = dict(tier1_result)
            enriched['adj_r2'] = adjusted_r2_score(tier1_result['r2'], n_points, n_params)
            enriched['tier'] = 1
            enriched['method'] = 'original_single_start'
            final_results[law_name] = enriched
        else:
            # Tier 1 failed for this law: escalate to Tier 2.
            spec = _LAW_SPECS_FOR_FALLBACK[law_name]
            model_func = spec['func']
            if law_name == 'UL':
                # UL's formula also needs R (max rank this season), so we
                # build the function here, once we know R for this season.
                model_func = lambda r, C, psi, zeta, phi, xi: universal_law(r, C, psi, zeta, phi, xi, R)
            de_bounds = spec['de_bounds_fn'](max(values))
            final_results[law_name] = _fit_one_law_tier_2_de_search(
                law_name, model_func, spec['n_params'], de_bounds,
                ranks_arr, values, sst, n_points, seed,
            )

    best_model = max(final_results.keys(), key=lambda k: final_results[k]['r2'])
    return final_results, best_model


def check_monotonic(df, rank_col="Rank", pt_col="Pt"):
    """
    Validate that ranks increase while the ranked quantity decreases.

    The rank-size fits assume an ordered rank series. This check catches data or
    sorting problems before they enter the nonlinear fitting stage.

    A failure is treated as fatal rather than warned about: it means the input
    table disagrees with the published standings, and any fit obtained from it
    would be meaningless. The offending season is plotted and the run stops,
    so the data can be inspected. On the supplied dataset the check passes for
    all 94 seasons once load_and_harmonize_data() has reconciled the
    positional sanctions described there.
    """
    errors = []
    if not df[rank_col].is_monotonic_increasing:
        errors.append(f"'{rank_col}' should be ascending")
    if not df[pt_col].is_monotonic_decreasing:
        errors.append(f"'{pt_col}' should be descending")

    if errors:
        print("ERROR:", "; ".join(errors))
        ax = df[[rank_col, pt_col]].plot(marker="o", title="Monotonicity check")
        ax.set_xlabel("Index")
        ax.set_ylabel("Value")
        plt.show()
        raise SystemExit(1)

def analyze_season(df_season, theta_values=[0.3, 0.5, 0.7]):
    """
    Analyze one season across points, goals for, goals against, and goal score.

    The output dictionary keeps the fitted laws, theta-core indices, team order,
    and rank correlations together so later table and figure functions can work
    from one season-level result object.
    """
    year = df_season['Year'].iloc[0]
    results = {'year': year, 'n_teams': len(df_season)}
    
    # Official points ranking, H_theta(P_m).
    df_official = (
        df_season
        .sort_values(by=["Pt", "Rank"], ascending=[False, True])
        .reset_index(drop=True))
    # Validate the official point ranking before fitting the rank-size laws.
    check_monotonic(df_official)
    # Use the official published ranks for the point-based analysis.
    ranks = df_official['Rank']
    points = df_official['Pt'].values
    
    # Fit rank-size laws for official points.
    # (Uses the new two-tier fallback method, added 2026-08-19, so every
    # season gets a real answer for all three laws instead of some seasons
    # silently having no result for ZML/UL - see the long comment above
    # fit_rank_size_laws_robust() for the full explanation.)
    fit_results_pt, best_model_pt = fit_rank_size_laws_robust(points, ranks)
    
    # Compute theta-core indices for the points ranking.
    cores_pt = {}
    theta_series_pt = {}
    if fit_results_pt[best_model_pt]['fitted'] is not None:
        # Store the full theta series for later evolution plots.
        f_values = fit_results_pt[best_model_pt]['fitted']
        _, theta_series_pt = calculate_theta_core_index(
            f_values, ranks, year, theta=0.5, return_theta_series=True, plot=True, savepath="Pt", show=False
        )
        
        for theta in theta_values:
            H_theta = calculate_theta_core_index(fit_results_pt[best_model_pt]['fitted'], ranks, year, theta)
            epsilon_theta = calculate_theta_core_ratio(H_theta, len(ranks))
            cores_pt[f'theta_{theta}'] = {'H_theta': H_theta, 'epsilon_theta': epsilon_theta}
    
    results['points'] = {
        'fit_results': fit_results_pt,
        'best_model': best_model_pt,
        'cores': cores_pt,
        'theta_series': theta_series_pt,
        'teams': df_official['Team'].tolist(),
        'values': points,
        'ranks': ranks
    }
    
    # Goals-for ranking, H_theta(GF_m).
    df_gf = df_season.sort_values('GF', ascending=False).reset_index(drop=True)
    ranks = list(range(1, len(df_season) + 1))
    df_gf['GF_Rank'] = ranks
    gf_values = df_gf['GF'].values
    # Validate the constructed goals-for ranking.
    check_monotonic(df_gf, rank_col="GF_Rank", pt_col="GF")
    
    # Fit rank-size laws for goals scored.
    # (Same two-tier fallback method as the Points ranking above.)
    fit_results_gf, best_model_gf = fit_rank_size_laws_robust(gf_values, ranks)
    
    # Compute theta-core indices for the goals-for ranking.
    cores_gf = {}
    theta_series_gf = {}
    if fit_results_gf[best_model_gf]['fitted'] is not None:
        # Store the full theta series for later evolution plots.
        _, theta_series_gf = calculate_theta_core_index(
            fit_results_gf[best_model_gf]['fitted'], ranks,year, theta=0.5, return_theta_series=True, plot=True, savepath="GF", show=False
        )
        
        for theta in theta_values:
            H_theta = calculate_theta_core_index(fit_results_gf[best_model_gf]['fitted'], ranks, year, theta)
            epsilon_theta = calculate_theta_core_ratio(H_theta, len(ranks))
            cores_gf[f'theta_{theta}'] = {'H_theta': H_theta, 'epsilon_theta': epsilon_theta}
    
    results['goals_for'] = {
        'fit_results': fit_results_gf,
        'best_model': best_model_gf,
        'cores': cores_gf,
        'theta_series': theta_series_gf,
        'teams': df_gf['Team'].tolist(),
        'values': gf_values,
        'ranks': ranks
    }
    
    # Goals-against ranking, H_theta(GA_m). Lower GA is better, so seasons are
    # sorted ascending and then transformed to a decreasing rank-size series.
    df_ga = df_season.sort_values('GA', ascending=True).reset_index(drop=True)
    df_ga['GA_Rank'] = ranks
    ga_values = df_ga['GA'].values
    
    # Goals against is the one ranking variable where a smaller value is the
    # better performance, so it is reflected before fitting: the best defence
    # takes the largest value and the series decreases with rank, as the
    # rank-size laws require. The +1 keeps the worst defence strictly
    # positive, which matters because ZML and UL are ratio forms and would
    # otherwise be fitted through a zero at the last rank. The transformation
    # is monotone, so it leaves the ranking, and therefore H_theta, unchanged.
    max_ga = ga_values.max()
    ga_values_transformed = max_ga + 1 - ga_values
    
    # Fit rank-size laws for the transformed goals-against series.
    # (Same two-tier fallback method as the Points ranking above.)
    fit_results_ga, best_model_ga = fit_rank_size_laws_robust(ga_values_transformed, ranks)
    
    # Compute theta-core indices for the goals-against ranking.
    cores_ga = {}
    theta_series_ga = {}
    if fit_results_ga[best_model_ga]['fitted'] is not None:
        # Store the full theta series for later evolution plots.
        f_values = fit_results_ga[best_model_ga]['fitted']
        _, theta_series_ga = calculate_theta_core_index(
            f_values, ranks, year, theta=0.5, return_theta_series=True, plot=True, savepath="GA", show=False
        )
        
        for theta in theta_values:
            H_theta = calculate_theta_core_index(fit_results_ga[best_model_ga]['fitted'], ranks, year, theta)
            epsilon_theta = calculate_theta_core_ratio(H_theta, len(ranks))
            cores_ga[f'theta_{theta}'] = {'H_theta': H_theta, 'epsilon_theta': epsilon_theta}
    
    results['goals_against'] = {
        'fit_results': fit_results_ga,
        'best_model': best_model_ga,
        'cores': cores_ga,
        'theta_series': theta_series_ga,
        'teams': df_ga['Team'].tolist(),
        'values': ga_values_transformed,
        'original_ga': ga_values,
        'ranks': ranks
    }
    
    # Combined goal-based ranking using equal weights for GF and GA.
    df_goal = df_season.copy()
    df_goal['Goal_Score'] = 0.5 * df_goal['GF'] - 0.5 * df_goal['GA']  # α = 0.5
    df_goal = df_goal.sort_values('Goal_Score', ascending=False).reset_index(drop=True)
    df_goal['Goal_Rank'] = ranks
    
    results['goal_based'] = {
        'teams': df_goal['Team'].tolist(),
        'goal_scores': df_goal['Goal_Score'].values,
        'ranks': ranks,
        'alpha': 0.5
    }
    
    # Compare all ranking methods after aligning teams within the season.
    merged = df_official[['Team', 'Rank']].rename(columns={'Rank': 'Pt_Rank'})
    merged = merged.merge(df_gf[['Team', 'GF_Rank']], on='Team')
    merged = merged.merge(df_ga[['Team', 'GA_Rank']], on='Team')
    merged = merged.merge(df_goal[['Team', 'Goal_Rank']], on='Team')
    
    # Kendall tau is used because the objects of comparison are rankings.
    tau_pt_gf, p_pt_gf = kendalltau(merged['Pt_Rank'], merged['GF_Rank'])
    tau_pt_ga, p_pt_ga = kendalltau(merged['Pt_Rank'], merged['GA_Rank'])
    tau_pt_goal, p_pt_goal = kendalltau(merged['Pt_Rank'], merged['Goal_Rank'])
    tau_gf_ga, p_gf_ga = kendalltau(merged['GF_Rank'], merged['GA_Rank'])
    
    results['correlations'] = {
        'points_vs_goals_for': {'tau': tau_pt_gf, 'p_value': p_pt_gf},
        'points_vs_goals_against': {'tau': tau_pt_ga, 'p_value': p_pt_ga},
        'points_vs_goal_based': {'tau': tau_pt_goal, 'p_value': p_pt_goal},
        'goals_for_vs_goals_against': {'tau': tau_gf_ga, 'p_value': p_gf_ga}
    }
    
    # Retain the historical keys used by downstream table and figure code.
    results['official'] = results['points']
    results['ranking_comparison'] = {
        'kendall_tau': tau_pt_goal,
        'p_value': p_pt_goal,
        'alpha': 0.5
    }
    
    return results

# =============================================================================
# Main Analysis Function
# =============================================================================

def run_complete_analysis():
    """
    Run the data preparation and season-level analysis stages.

    Table, figure, and CSV generation are kept outside this function so the
    analysis results can be inspected or reused before export.
    """
    
    start_time = time.time()
    
    # Prepare the cleaned season-level dataset.
    df = load_and_harmonize_data()
    
    # Analyze each season independently.
    print("\n2. ANALYZING ALL SEASONS")
    print("-" * 50)
    
    seasons = sorted(df['Year'].unique())
    all_results = []
    
    print(f"Analyzing {len(seasons)} seasons...")
    
    for i, year in enumerate(seasons):
        df_season = df[df['Year'] == year].copy()
        if len(df_season) >= 4:  # Four teams is the minimum useful rank-size series here.
            try:
                result = analyze_season(df_season)
                all_results.append(result)
                
                if (i + 1) % 10 == 0:
                    print(f"Completed {i + 1}/{len(seasons)} seasons...")
                    
            except Exception as e:
                print(f"Error analyzing season {year}: {e}")
        else:
            print(f"Season {year} has less than 4 teams! Check! ")
            
    print(f"Successfully analyzed {len(all_results)} seasons")
    
    # Report elapsed time for reproducibility logs.
    elapsed = time.time() - start_time
    print(f"Analysis completed in {elapsed:.2f} seconds")
    
    return df, all_results

#%%
# =============================================================================
# Results Generation
# =============================================================================

def generate_academic_tables(df, all_results):
    """
    Generate LaTeX and CSV tables used in the manuscript.

    The function writes both dated files for reproducibility and stable file
    names for LaTeX includes.
    """
    
    def escape_latex_underscores(s: str) -> str:
        """
        Escape text underscores while preserving LaTeX labels and inline math.

        Table labels and math subscripts need literal underscores, whereas
        ordinary text columns exported from DataFrames should escape them.
        """
        import re
    
        # Temporarily replace labels so their underscores remain literal.
        labels = []
        def _stash_label(m):
            """Store one label token while escaping the rest of the table text."""
            labels.append(m.group(0))
            return f"@@LABELTOK{len(labels)-1}@@"   # no underscores
    
        s = re.sub(r'\\label\{[^}]*\}', _stash_label, s)
    
        # Inline math can contain subscript underscores that should not be escaped.
        maths = []
        def _stash_math(m):
            """Store one inline math token while escaping surrounding text."""
            maths.append(m.group(0))
            return f"@@MATHTOK{len(maths)-1}@@"     # no underscores
    
        s = re.sub(r'\$[^$]*\$', _stash_math, s)
    
        # Escape remaining underscores that are not already escaped.
        s = re.sub(r'(?<!\\)_', r'\\_', s)
    
        # Restore math and labels after text escaping.
        for i, block in enumerate(maths):
            s = s.replace(f"@@MATHTOK{i}@@", block)
    
        for i, lab in enumerate(labels):
            s = s.replace(f"@@LABELTOK{i}@@", lab)
    
        return s
    
    def save_table_files(latex_content, table_dir, base_filename, timestamp):
        """
        Save a LaTeX table under dated and stable filenames.

        Final formatting is centralized here so all exported tables apply the
        same R2 notation and negative-number typography.
        """
        latex_content = re.sub(
            r'(?<![A-Za-z0-9])R2(?![A-Za-z0-9])',
            r'$R^2$',
            latex_content
        )
        latex_content = format_negative_numbers_for_latex(latex_content)

        # Dated output records the exact table exported in this run.
        with open(os.path.join(table_dir, f'{base_filename}_{timestamp}.tex'), 'w', encoding='utf-8') as f:
            f.write(latex_content)
        
        # Stable output is referenced by the manuscript.
        with open(os.path.join(table_dir, f'{base_filename}.tex'), 'w', encoding='utf-8') as f:
            f.write(latex_content)
    
    print("\n3. GENERATING ACADEMIC TABLES")
    print("-" * 50)
    
    # Create export folders before any table writes.
    import os
    cwd = os.getcwd()
    table_dir = os.path.join(cwd, 'Table')
    files_dir = os.path.join(cwd, 'Files')
    os.makedirs(table_dir, exist_ok=True)
    os.makedirs(files_dir, exist_ok=True)
    
    timestamp = pd.Timestamp.now().strftime("%Y%m%d")
    
    # Table 1: model performance summary.
    print("Creating Table 1: Model Performance Summary...")
    
    model_data = []
    for result in all_results:
        if 'official' in result:
            official = result['official']
            best_model = official['best_model']
            
            model_data.append({
                'Year': result['year'],
                'N_Teams': result['n_teams'],
                'Best_Model': best_model,
                'R2': official['fit_results'][best_model]['r2'],
                # fit_rank_size_laws_robust() already computes the adjusted
                # R^2 for every law it fits, so we reuse that value directly
                # here instead of recomputing it a second time.
                'Adjusted_R2': official['fit_results'][best_model].get('adj_r2'),
                'RMSE': official['fit_results'][best_model]['rmse'],
                '$\\tau$': result['ranking_comparison']['kendall_tau'],
                'P_Value': result['ranking_comparison']['p_value']
            })
    
    model_df = pd.DataFrame(model_data)
    
    # Split at the 1995 points-system change.
    pre_1995_data = [d for d in model_data if d['Year'] < 1995]
    post_1995_data = [d for d in model_data if d['Year'] >= 1995]
    
    pre_1995_df = pd.DataFrame(pre_1995_data)
    post_1995_df = pd.DataFrame(post_1995_data)
    
    # Create the all-period LaTeX summary.
    latex_model = format_table_for_output(model_df).to_latex(
        index=False,
        longtable = True,
        caption='Model Performance Summary and correlations with the new ranking based on GF and GA',
        label='tab:model_performance',
        float_format='%.3f',
        column_format='c|c|c|c|c|c|c|c',
        escape=False
    )
    
    # Escape non-math underscores introduced by display column names.
    latex_model = escape_latex_underscores(latex_model)
    
    # Save dated and stable versions.
    save_table_files(latex_model, table_dir, 'model_performance', timestamp)
    
    # Create period-specific tables around the rule change.
    if not pre_1995_df.empty:
        latex_pre = format_table_for_output(pre_1995_df).to_latex(
            index=False,
            longtable = True,
            caption='Model Performance Summary: Pre-1995 (2-Points System)',
            label='tab:model_performance_pre1995',
            float_format='%.3f',
            column_format='c|c|c|c|c|c|c|c',
            escape=False
        )
        
        # Escape non-math underscores introduced by display column names.
        latex_pre = escape_latex_underscores(latex_pre)
        
        # Save dated and stable versions.
        save_table_files(latex_pre, table_dir, 'model_performance_pre1995', timestamp)
    
    if not post_1995_df.empty:
        latex_post = format_table_for_output(post_1995_df).to_latex(
            index=False,
            longtable = True,
            caption='Model Performance Summary: Post-1995 (3-Points System)',
            label='tab:model_performance_post1995',
            float_format='%.3f',
            column_format='c|c|c|c|c|c|c|c',
            escape=False
        )
        
        # Escape non-math underscores introduced by display column names.
        latex_post = escape_latex_underscores(latex_post)
        
        # Save dated and stable versions.
        save_table_files(latex_post, table_dir, 'model_performance_post1995', timestamp)
    
    # Table 2: model selection frequency.
    print("Creating Table 2: Model Selection Frequency...")
    
    # Round-2 reviewer request: alongside the raw R^2 already shown here,
    # also report the adjusted R^2 (which penalises models with more
    # parameters) for the same best-fitting-model subset used in this table.
    model_counts = model_df['Best_Model'].value_counts()
    freq_data = []
    for model, count in model_counts.items():
        subset = model_df[model_df['Best_Model'] == model]
        freq_data.append({
            'Model': model,
            'Frequency': count,
            'Percentage': f"{count/len(model_df)*100:.1f}%",
            'Mean_R2': subset['R2'].mean(),
            'Mean_Adjusted_R2': subset['Adjusted_R2'].mean(),
        })

    freq_df = pd.DataFrame(freq_data)

    latex_freq = format_table_for_output(freq_df).to_latex(
        index=False,
        caption='Model Selection Frequency and Performance',
        label='tab:model_frequency',
        float_format='%.3f',
        column_format='c|c|c|c|c',
        escape=True
    )
    
    # Save dated and stable versions.
    save_table_files(latex_freq, table_dir, 'model_frequency', timestamp)

    # Table 2b: mean and full season-by-season R^2/adjusted R^2 for ALL
    # THREE laws (round-2 reviewer request). Table 1 above only reports the
    # mean R^2 of each law in the seasons where that law happened to win, so
    # the three means there are not computed over a common set of seasons.
    # This table instead reports every law's R^2 and adjusted R^2 in every
    # one of the 94 seasons, whether or not that law was the best fit that
    # season, using the fit_results already computed for each season's
    # Points ranking above (no re-fitting).
    print("Creating additional table: R^2 and adjusted R^2 for all three laws, every season...")
    _all_laws_param_count = {'EL': 2, 'ZML': 3, 'UL': 5}
    all_laws_rows = []
    for result in all_results:
        if 'official' not in result:
            continue
        fit_results = result['official']['fit_results']
        for law in _all_laws_param_count:
            law_result = fit_results.get(law, {})
            r2 = law_result.get('r2')
            adj_r2 = law_result.get('adj_r2')
            # A season/law combination that failed to converge is recorded
            # internally with r2 = -inf; treat that as missing here rather
            # than as a real (and misleadingly terrible) R^2 value.
            if r2 is None or not np.isfinite(r2):
                r2, adj_r2 = np.nan, np.nan
            all_laws_rows.append({'Year': result['year'], 'Model': law, 'R2': r2, 'AdjR2': adj_r2})
    all_laws_df = pd.DataFrame(all_laws_rows)

    # Summary: mean raw/adjusted R^2 per law across the complete sample.
    r2_summary = (all_laws_df.groupby('Model')
                  .agg(Mean_R2=('R2', 'mean'), Mean_Adjusted_R2=('AdjR2', 'mean'))
                  .reindex(['EL', 'ZML', 'UL']).reset_index())
    r2_summary['Params'] = r2_summary['Model'].map(_all_laws_param_count)
    r2_summary = r2_summary[['Model', 'Params', 'Mean_R2', 'Mean_Adjusted_R2']]

    latex_r2_summary = format_table_for_output(r2_summary).to_latex(
        index=False,
        caption='Mean raw and adjusted $R^2$ per rank-size law, averaged across all 94 seasons (points ranking).',
        label='tab:model_r2_summary',
        float_format='%.3f',
        column_format='c|c|c|c',
        escape=True
    )
    save_table_files(latex_r2_summary, table_dir, 'model_r2_summary', timestamp)

    # Full season-by-season detail for the Appendix. Within each row, the
    # winning law's raw R^2 is bolded, and separately the winning law's
    # adjusted R^2 is bolded (these are two independent formatting passes,
    # since the two criteria occasionally disagree - see the diagnostics
    # above) - two bold numbers per row, one per criterion, so the reader
    # does not have to compare three numbers by eye to see who wins.
    def _format_row_bolding_max(values_by_law):
        """
        Turn a {law: value} mapping into {law: LaTeX-ready string}, with
        the largest value (there is essentially never an exact tie between
        two different floats) wrapped in \\textbf{}. A missing (NaN) value
        - meaning that law failed to converge that season - is rendered as
        a plain dash and is never a candidate to be bolded.
        """
        finite = {law: v for law, v in values_by_law.items() if pd.notna(v)}
        best = max(finite.values()) if finite else None
        out = {}
        for law, v in values_by_law.items():
            if pd.isna(v):
                out[law] = '--'
            elif v == best:
                out[law] = f"\\textbf{{{v:.3f}}}"
            else:
                out[law] = f"{v:.3f}"
        return out

    r2_wide = all_laws_df.pivot(index='Year', columns='Model', values='R2')
    adj_r2_wide = all_laws_df.pivot(index='Year', columns='Model', values='AdjR2')
    detail_rows = []
    for year in sorted(r2_wide.index):
        r2_fmt = _format_row_bolding_max({law: r2_wide.loc[year, law] for law in ['EL', 'ZML', 'UL']})
        adj_fmt = _format_row_bolding_max({law: adj_r2_wide.loc[year, law] for law in ['EL', 'ZML', 'UL']})
        detail_rows.append({
            'Season': f"{year - 1}-{year}",
            '$R^2_{EL}$': r2_fmt['EL'], '$R^2_{ZML}$': r2_fmt['ZML'], '$R^2_{UL}$': r2_fmt['UL'],
            '$\\bar R^2_{EL}$': adj_fmt['EL'], '$\\bar R^2_{ZML}$': adj_fmt['ZML'], '$\\bar R^2_{UL}$': adj_fmt['UL'],
        })
    r2_detail_df = pd.DataFrame(detail_rows)

    latex_r2_detail = format_table_for_output(r2_detail_df).to_latex(
        index=False,
        longtable=True,
        caption='Raw and adjusted $R^2$ for the three rank-size laws (EL, ZML, UL) in every season, points-based ranking $P_m$. Within each row, the largest raw $R^2$ and, separately, the largest adjusted $R^2$ are shown in bold. A dash indicates the nonlinear fit did not converge under the fitting procedure used throughout this analysis.',
        label='tab:model_r2_all_seasons',
        # A double rule marks the boundary between the raw-$R^2$ columns and
        # the adjusted-$R^2$ columns, so the two groups of three are easy to
        # tell apart at a glance.
        column_format='l|c|c|c||c|c|c',
        # escape=False here (unlike the other tables): the column headers
        # are deliberately written as literal LaTeX math ($R^2_{EL}$, ...),
        # and the cell values are now pre-formatted LaTeX strings
        # (\textbf{...} or a plain number/dash), so nothing here should be
        # escaped.
        escape=False
    )
    latex_r2_detail = "{\\small\n" + latex_r2_detail + "}\n"
    save_table_files(latex_r2_detail, table_dir, 'model_r2_all_seasons', timestamp)

    # R^2 selection-criterion diagnostics (round-2 reviewer comments 1, 3, 6).
    # These are the specific numbers quoted in the rebuttal/manuscript about
    # how often the R^2-based model-selection rule actually behaves in a way
    # that would support the "favours more parameters" concern; they are
    # computed here, from the same fit_results already produced above, so
    # they stay reproducible from this one pipeline run rather than being
    # asserted separately.
    print("Creating additional diagnostics: R^2 selection-criterion checks...")

    # (1) How often does the 3-parameter ZML law match or exceed the
    # 5-parameter UL law's raw R^2 (points ranking), and by how much?
    zml_win_years = model_df.loc[model_df['Best_Model'] == 'ZML', 'Year'].tolist()
    n_zml_wins = len(zml_win_years)
    if n_zml_wins:
        zml_ul_gaps = [abs(r2_wide.loc[y, 'ZML'] - r2_wide.loc[y, 'UL']) for y in zml_win_years]
        max_zml_ul_gap = max(zml_ul_gaps)
    else:
        max_zml_ul_gap = float('nan')

    # (2) How often does the best-fitting law actually change once every law
    # is given a genuine chance to converge, compared with what the original
    # single-start procedure alone would have selected (using only the laws
    # it managed to fit that season)? Checked across all three ranking
    # variables and all 94 seasons.
    _rank_vars = ['points', 'goals_for', 'goals_against']
    n_combinations = 0
    n_selection_changes = 0
    selection_change_detail = []
    for result in all_results:
        for rv in _rank_vars:
            if rv not in result:
                continue
            fit_results_rv = result[rv]['fit_results']
            new_best = result[rv]['best_model']
            tier1_laws = {law: res['r2'] for law, res in fit_results_rv.items() if res.get('tier') == 1}
            n_combinations += 1
            if not tier1_laws:
                # Every law failed to converge under the original procedure
                # this season: it had no selection to compare against.
                continue
            old_best = max(tier1_laws, key=tier1_laws.get)
            if old_best != new_best:
                n_selection_changes += 1
                selection_change_detail.append((result['year'], rv, old_best, new_best))

    # (3) For the points ranking, how often does selecting the best law by
    # adjusted R^2 instead of raw R^2 change which law is selected?
    n_adj_selection_changes = 0
    adj_selection_change_detail = []
    for year in sorted(r2_wide.index):
        raw_best = r2_wide.loc[year].idxmax()
        adj_best = adj_r2_wide.loc[year].idxmax()
        if raw_best != adj_best:
            n_adj_selection_changes += 1
            adj_selection_change_detail.append((year, raw_best, adj_best))

    print(f"  ZML matches/exceeds UL's R^2 in {n_zml_wins} of {len(r2_wide)} seasons (points ranking)"
          + (f", max |R^2_ZML - R^2_UL| = {max_zml_ul_gap:.2e}" if n_zml_wins else ""))
    print(f"  Best-law selection changes in {n_selection_changes} of {n_combinations} season/ranking-variable "
          f"combinations vs. the original single-start procedure alone")
    print(f"  Best-law selection (points ranking) changes in {n_adj_selection_changes} of {len(r2_wide)} "
          f"seasons when using adjusted R^2 instead of raw R^2")

    diagnostics_text = (
        "R^2 selection-criterion diagnostics (reviewer comments 1, 3, 6)\n"
        "================================================================\n\n"
        f"ZML matches or exceeds UL's raw R^2 in {n_zml_wins} of {len(r2_wide)} seasons (points ranking).\n"
        + (f"Max |R^2_ZML - R^2_UL| in those seasons: {max_zml_ul_gap:.2e}\n" if n_zml_wins else "")
        + f"\nBest-fitting law selection changes in {n_selection_changes} of {n_combinations} "
        "season/ranking-variable\ncombinations when comparing the two-tier fallback procedure's "
        "selection against what the\noriginal single-start procedure alone would have selected "
        "(using only the laws it converged on\nthat season).\n"
        "Detail (year, ranking variable, old best law -> new best law):\n"
        + "".join(f"  {y} {rv}: {ob} -> {nb}\n" for y, rv, ob, nb in selection_change_detail)
        + f"\nFor the points ranking, selecting the best law by adjusted R^2 instead of raw R^2 changes "
        f"the\nselection in {n_adj_selection_changes} of {len(r2_wide)} seasons.\n"
        "Detail (year, raw-R^2 best law -> adjusted-R^2 best law):\n"
        + "".join(f"  {y}: {rb} -> {ab}\n" for y, rb, ab in adj_selection_change_detail)
    )
    with open(os.path.join(files_dir, f'r2_selection_diagnostics_{timestamp}.txt'), 'w', encoding='utf-8') as f:
        f.write(diagnostics_text)
    with open(os.path.join(files_dir, 'r2_selection_diagnostics.txt'), 'w', encoding='utf-8') as f:
        f.write(diagnostics_text)

    # Table 2c-bis: fitting-tier provenance table (round-2 reviewer comment
    # 1). For every law and every ranking variable, how many of the 94
    # seasons were resolved at each stage of the two-tier fallback
    # procedure: Tier 1 (the original, unchanged single-start fit), or Tier 2
    # (the broad search's own answer, only used where Tier 1 fails). This is
    # exactly the per-estimate provenance the rebuttal text says is reported
    # "transparently".
    print("Creating additional table: fitting-tier provenance summary...")
    # Plain-text labels (no embedded LaTeX math): this table's other columns
    # are ordinary text with escape=True, which would otherwise mangle a
    # literal '$...$' math label in this column (both the automatic
    # underscore-to-space conversion and the LaTeX escaping step treat it as
    # plain text, not math, since it does not start AND end with '$').
    _rank_var_labels = {
        'points': 'Points',
        'goals_for': 'Goals For',
        'goals_against': 'Goals Against',
    }
    tier_rows = []
    for rv, rv_label in _rank_var_labels.items():
        for law in ['EL', 'ZML', 'UL']:
            tier_counts = {1: 0, 2: 0}
            n_seasons_rv = 0
            for result in all_results:
                if rv not in result:
                    continue
                fr = result[rv]['fit_results'].get(law)
                if fr is None:
                    continue
                n_seasons_rv += 1
                t = fr.get('tier')
                if t in tier_counts:
                    tier_counts[t] += 1
            tier_rows.append({
                'Ranking': rv_label,
                'Model': law,
                'Tier 1': tier_counts[1],
                'Tier 2': tier_counts[2],
                'Total': n_seasons_rv,
            })
    tier_df = pd.DataFrame(tier_rows)

    # Short column headers keep the table narrow; the tier definitions are
    # spelled out in the caption instead.
    latex_tier = format_table_for_output(tier_df).to_latex(
        index=False,
        caption='Provenance of every fitted estimate: number of seasons (out of 94) resolved at each stage of the two-tier fitting procedure, for every rank-size law and every ranking variable. Tier 1 is the original, entirely unchanged single-start procedure. Tier 2 (reached only if Tier 1 fails) is the broad search itself.',
        label='tab:fitting_tier_provenance',
        column_format='l|c|c|c|c',
        escape=True
    )
    latex_tier = escape_latex_underscores(latex_tier)
    save_table_files(latex_tier, table_dir, 'fitting_tier_provenance', timestamp)

    # Table 2c: Calciopoli penalty transparency table (round-2 reviewer
    # comments 4 and 9). For every club sanctioned in 2005-06 or 2006-07
    # (identified by a nonzero Pt_adj, computed during preprocessing), report
    # the on-field points earned before any sanction (Pt_No_Pen), the point
    # adjustment applied, the resulting official points used as $P_m$, and
    # the official final rank.
    print("Creating additional table: on-field vs official points for Calciopoli-sanctioned clubs...")
    sanctioned = df[df['Data'].isin(['2005-2006', '2006-2007']) & (df['Pt_adj'] != 0)].copy()
    sanctioned = sanctioned.sort_values(['Data', 'Rank'])
    sanctioned_display = sanctioned.rename(columns={
        'Data': 'Season', 'Team': 'Team', 'Pt_No_Pen': 'On_field_Pt',
        'Pt_adj': 'Adjustment', 'Pt': 'Official_Pt', 'Rank': 'Official_Rank',
    })[['Season', 'Team', 'On_field_Pt', 'Adjustment', 'Official_Pt', 'Official_Rank']]

    latex_penalty = format_table_for_output(sanctioned_display).to_latex(
        index=False,
        caption="Sanctioned clubs in the 2005--06 and 2006--07 Serie A seasons (Calciopoli): on-field points earned before any sanction, the point adjustment applied, the resulting official points used in $P_m$, and the official final rank. Fiorentina, Lazio, and Milan were sanctioned through a direct point deduction; Juventus was sanctioned through positional relegation to the last rank, so its official points are set to 0 to remain internally consistent with that rank while its on-field points are preserved as a historical statistic.",
        label='tab:penalty_comparison',
        float_format='%.0f',
        column_format='l|l|c|c|c|c',
        escape=True
    )
    latex_penalty = escape_latex_underscores(latex_penalty)
    save_table_files(latex_penalty, table_dir, 'penalty_comparison', timestamp)

    # Table 3: correlation analysis.
    print("Creating Table 3: Correlation Analysis...")
    
    corr_stats = {
        'Mean_{$\\tau$}': model_df['$\\tau$'].mean(),
        'Std_{$\\tau$}': model_df['$\\tau$'].std(),
        'Min_{$\\tau$}': model_df['$\\tau$'].min(),
        'Max_{$\\tau$}': model_df['$\\tau$'].max(),
        '# Significant_Correlations': (model_df['P_Value'] < 0.05).sum(),
        'Total_Seasons': len(model_df)
    }
    
    corr_df = pd.DataFrame([corr_stats])
    
    latex_corr = format_table_for_output(corr_df).to_latex(
        index=False,
        caption='Ranking Correlation Analysis Summary',
        label='tab:correlation_analysis',
        float_format='%.3f',
        column_format='c|c|c|c|c|c',
        escape=True
    )
    
    # Escape non-math underscores introduced by display column names.
    latex_corr = escape_latex_underscores(latex_corr)
    
    # Save dated and stable versions.
    save_table_files(latex_corr, table_dir, 'correlation_analysis', timestamp)
    
    # Table 4: theta-core comparison across points, GF, and GA.
    print("Creating Table 4: θ-Core Comparison (GF vs GA vs Points)...")
    
    theta_data = []
    for result in all_results:
        if all(var in result for var in ['points', 'goals_for', 'goals_against']):
            row = {'Year': result['year'], 'N_Teams': result['n_teams']}
            
            # For θ = 0.5 (main analysis)
            for var_name, var_key in [('Pt', 'points'), ('GF', 'goals_for'), ('GA', 'goals_against')]:
                if 'cores' in result[var_key] and 'theta_0.5' in result[var_key]['cores']:
                    core_data = result[var_key]['cores']['theta_0.5']
                    # Use one combined subscript for compact table headings.
                    row[f'$H_{{\\theta,\\mathrm{{{var_name}}}}}$']        = core_data['H_theta']
                    row[f'$\\varepsilon_{{\\theta,\\mathrm{{{var_name}}}}}$'] = core_data['epsilon_theta']
                    row[f'Model_{var_name}']                         = result[var_key]['best_model']
            if len(row) > 2:  # Add only seasons with available theta-core values.
                theta_data.append(row)
    
    if theta_data:
        theta_df = pd.DataFrame(theta_data)
        h_cols = [
            col for col in theta_df.columns
            if isinstance(col, str) and (col.startswith('$H_') or col.startswith('H_'))
        ]
        h_integer_cols = []
        for col in h_cols:
            numeric_values = pd.to_numeric(theta_df[col], errors='coerce')
            non_missing = numeric_values.dropna()
            if not non_missing.empty and np.allclose(non_missing, np.round(non_missing)):
                theta_df[col] = numeric_values.round().astype('Int64')
                h_integer_cols.append(col)
        h_integer_formatters = {
            col: (lambda value: "" if pd.isna(value) else f"{int(value)}")
            for col in h_integer_cols
        }
        
        latex_theta = (
            "\\begin{table}\n"
            "\\caption{$\\theta$-Core Comparison: Points vs Goals For vs Goals Against ($\\theta$=0.5)}\n"
            "\\label{tab:theta_comparison}\n"
            "\\resizebox{\\textwidth}{!}{%\n"
            + format_table_for_output(theta_df).to_latex(
                index=False,
                formatters=h_integer_formatters,
                float_format="%.3f",
                escape=False,
                caption=None,  # The surrounding table block supplies the caption.
                label=None     # The surrounding table block supplies the label.
            )
            + "}\n"
            "\\end{table}\n"
        )
        
        latex_theta = (
            "\\begin{landscape}\n" +
            format_table_for_output(theta_df).to_latex(
                index=False,
                longtable=True,
                formatters=h_integer_formatters,
                float_format="%.3f",
                escape=False,
                caption=r"$\theta$-Core Comparison: Points vs Goals For vs Goals Against ($\theta$=0.5)",
                label="tab:theta_comparison",
                column_format='@{}rrrrp{1.8cm}rrp{1.8cm}rrp{1.8cm}@{}'
            ) +
            "\\end{landscape}\n"
        )
        # Escape non-math underscores introduced by display column names.
        latex_theta = escape_latex_underscores(latex_theta)
        
        # Save dated and stable versions.
        save_table_files(latex_theta, table_dir, 'theta_comparison', timestamp)
        
        # Export detailed theta results for the supplementary CSV files.
        detailed_theta_data = []
        for result in all_results:
            if all(var in result for var in ['points', 'goals_for', 'goals_against']):
                for theta in [0.3, 0.5, 0.7]:
                    row = {'Year': result['year'], 'Theta': theta}
                    theta_key = f'theta_{theta}'
                    
                    for var_name, var_key in [('Points', 'points'), ('GF', 'goals_for'), ('GA', 'goals_against')]:
                        if 'cores' in result[var_key] and theta_key in result[var_key]['cores']:
                            core_data = result[var_key]['cores'][theta_key]
                            row[f'H_theta_{var_name}'] = core_data['H_theta']
                            row[f'Epsilon_theta_{var_name}'] = core_data['epsilon_theta']
                    
                    if len(row) > 2:
                        detailed_theta_data.append(row)
        
        if detailed_theta_data:
            detailed_theta_df = pd.DataFrame(detailed_theta_data)
            save_display_csv(detailed_theta_df, os.path.join(files_dir, f'detailed_theta_analysis_{timestamp}.csv'), index=False)
    
    # Table 5: comprehensive correlation analysis.
    print("Creating Table 5: Comprehensive Correlation Analysis...")
    
    correlation_data = []
    for result in all_results:
        if 'correlations' in result:
            corrs = result['correlations']
            correlation_data.append({
                'Year': result['year'],
                'Tau_Pt_GF': corrs['points_vs_goals_for']['tau'],
                'P_Pt_GF': corrs['points_vs_goals_for']['p_value'],
                'Tau_Pt_GA': corrs['points_vs_goals_against']['tau'],
                'P_Pt_GA': corrs['points_vs_goals_against']['p_value'],
                'Tau_Pt_Goal': corrs['points_vs_goal_based']['tau'],
                'P_Pt_Goal': corrs['points_vs_goal_based']['p_value'],
                'Tau_GF_GA': corrs['goals_for_vs_goals_against']['tau'],
                'P_GF_GA': corrs['goals_for_vs_goals_against']['p_value']
            })
    
    if correlation_data:
        corr_detailed_df = pd.DataFrame(correlation_data)
        
        # Summarize correlations across all seasons.
        corr_summary = {
            'Correlation_Type': ['Points vs GF', 'Points vs GA', 'Points vs Goal-Based', 'GF vs GA'],
            'Mean_$\\tau$': [
                corr_detailed_df['Tau_Pt_GF'].mean(),
                corr_detailed_df['Tau_Pt_GA'].mean(),
                corr_detailed_df['Tau_Pt_Goal'].mean(),
                corr_detailed_df['Tau_GF_GA'].mean()
            ],
            'Std_$\\tau$': [
                corr_detailed_df['Tau_Pt_GF'].std(),
                corr_detailed_df['Tau_Pt_GA'].std(),
                corr_detailed_df['Tau_Pt_Goal'].std(),
                corr_detailed_df['Tau_GF_GA'].std()
            ],
            'Min_$\\tau$': [
                corr_detailed_df['Tau_Pt_GF'].min(),
                corr_detailed_df['Tau_Pt_GA'].min(),
                corr_detailed_df['Tau_Pt_Goal'].min(),
                corr_detailed_df['Tau_GF_GA'].min()
            ],
            'Max_$\\tau$': [
                corr_detailed_df['Tau_Pt_GF'].max(),
                corr_detailed_df['Tau_Pt_GA'].max(),
                corr_detailed_df['Tau_Pt_Goal'].max(),
                corr_detailed_df['Tau_GF_GA'].max()
            ]
        }
        
        corr_summary_df = pd.DataFrame(corr_summary)
        
        latex_corr_summary = format_table_for_output(corr_summary_df).to_latex(
            index=False,
            caption='Ranking Correlation Analysis Summary',
            label='tab:comprehensive_correlations',
            float_format='%.3f',
            column_format='l|c|c|c|c',
            escape=False
        )
        
        # Escape non-math underscores introduced by display column names.
        latex_corr_summary = escape_latex_underscores(latex_corr_summary)
        
        # Save dated and stable versions.
        save_table_files(latex_corr_summary, table_dir, 'comprehensive_correlations', timestamp)
        
        # Generate period-separated correlation analysis around the rule change.
        pre_1995_corr = corr_detailed_df[corr_detailed_df['Year'] < 1995]
        post_1995_corr = corr_detailed_df[corr_detailed_df['Year'] >= 1995]
        
        # Pre-1995 correlation summary.
        if not pre_1995_corr.empty:
            pre_1995_summary = {
                'Ranking_Pair': ['Points vs Goals_For', 'Points vs Goals_Against', 'Points vs Goal_Based', 'Goals_For vs Goals_Against'],
                'Mean_$\\tau$': [
                    pre_1995_corr['Tau_Pt_GF'].mean(),
                    pre_1995_corr['Tau_Pt_GA'].mean(), 
                    pre_1995_corr['Tau_Pt_Goal'].mean(),
                    pre_1995_corr['Tau_GF_GA'].mean()
                ],
                'Std_$\\tau$': [
                    pre_1995_corr['Tau_Pt_GF'].std(),
                    pre_1995_corr['Tau_Pt_GA'].std(),
                    pre_1995_corr['Tau_Pt_Goal'].std(),
                    pre_1995_corr['Tau_GF_GA'].std()
                ]
            }
            
            pre_1995_summary_df = pd.DataFrame(pre_1995_summary)
            
            latex_pre_1995 = format_table_for_output(pre_1995_summary_df).to_latex(
                index=False,
                caption='Ranking Correlation Analysis Summary: Pre-1995 (2-Points System)',
                label='tab:correlations_pre1995',
                float_format='%.3f',
                column_format='l|c|c',
                escape=False
            )
            
            # Escape non-math underscores introduced by display column names.
            latex_pre_1995 = escape_latex_underscores(latex_pre_1995)
            
            # Save dated and stable versions.
            save_table_files(latex_pre_1995, table_dir, 'correlations_pre1995', timestamp)
        
        # Post-1995 correlation summary.
        if not post_1995_corr.empty:
            post_1995_summary = {
                'Ranking_Pair': ['Points vs Goals_For', 'Points vs Goals_Against', 'Points vs Goal_Based', 'Goals_For vs Goals_Against'],
                'Mean_$\\tau$': [
                    post_1995_corr['Tau_Pt_GF'].mean(),
                    post_1995_corr['Tau_Pt_GA'].mean(),
                    post_1995_corr['Tau_Pt_Goal'].mean(),
                    post_1995_corr['Tau_GF_GA'].mean()
                ],
                'Std_$\\tau$': [
                    post_1995_corr['Tau_Pt_GF'].std(),
                    post_1995_corr['Tau_Pt_GA'].std(),
                    post_1995_corr['Tau_Pt_Goal'].std(),
                    post_1995_corr['Tau_GF_GA'].std()
                ]
            }
            
            post_1995_summary_df = pd.DataFrame(post_1995_summary)
            
            latex_post_1995 = format_table_for_output(post_1995_summary_df).to_latex(
                index=False,
                caption='Ranking Correlation Analysis Summary: Post-1995 (3-Points System)',
                label='tab:correlations_post1995',
                float_format='%.3f',
                column_format='l|c|c',
                escape=False
            )
            
            # Escape non-math underscores introduced by display column names.
            latex_post_1995 = escape_latex_underscores(latex_post_1995)
            
            # Save dated and stable versions.
            save_table_files(latex_post_1995, table_dir, 'correlations_post1995', timestamp)
        
        # Save the season-level correlation data for supplementary analysis.
        save_display_csv(corr_detailed_df, os.path.join(files_dir, f'detailed_correlations_{timestamp}.csv'), index=False)
    
    # Table 6: team statistics after harmonization.
    print("Creating Table 5: Team Statistics...")
    
    # Per-match averages (round-2 reviewer comment on Table A.1): the number
    # of matches played per season varies across the sample, so a plain
    # per-season average is misleading. We divide each team's career totals
    # by the total number of matches actually played, using the 'Played'
    # column already present in the source data.
    team_stats = df.groupby('Team').agg(
        First_Year=('Year', 'min'),
        Last_Year=('Year', 'max'),
        Seasons=('Year', 'nunique'),
        Matches=('Played', 'sum'),
        Sum_Pt=('Pt', 'sum'),
        Sum_GF=('GF', 'sum'),
        Sum_GA=('GA', 'sum'),
    )
    team_stats['Avg_Pt'] = (team_stats['Sum_Pt'] / team_stats['Matches']).round(2)
    team_stats['Avg_GF'] = (team_stats['Sum_GF'] / team_stats['Matches']).round(2)
    team_stats['Avg_GA'] = (team_stats['Sum_GA'] / team_stats['Matches']).round(2)
    # Combine the two year columns into one ("1930-2025") to keep the table
    # within the page width now that it has an extra "Matches" column.
    team_stats['Years'] = team_stats['First_Year'].astype(str) + '-' + team_stats['Last_Year'].astype(str)
    team_stats = team_stats.drop(columns=['Sum_Pt', 'Sum_GF', 'Sum_GA', 'First_Year', 'Last_Year'])
    team_stats = team_stats[['Years', 'Seasons', 'Matches', 'Avg_Pt', 'Avg_GF', 'Avg_GA']]
    team_stats = team_stats.reset_index().sort_values('Seasons', ascending=False)

    latex_teams = format_table_for_output(team_stats).to_latex(
        index=False,
        longtable = True,
        caption='Summary of Teams KPI by Seasons Played, expressed as per-match averages (total points, goals for, and goals against divided by matches actually played)',
        label='tab:team_statistics',
        float_format='%.2f',
        column_format='l|c|c|c|c|c|c',
        escape=True
    )
    
    # Escape non-math underscores introduced by display column names.
    latex_teams = escape_latex_underscores(latex_teams)

    # The extra "Matches" column makes this table slightly wider than the
    # page; \footnotesize keeps it within margins without dropping a column.
    latex_teams = "{\\footnotesize\n" + latex_teams + "}\n"

    # Save dated and stable versions.
    save_table_files(latex_teams, table_dir, 'team_statistics', timestamp)
    
    # Save display-formatted CSV versions of the table data.
    save_display_csv(model_df, os.path.join(files_dir, f'model_performance_{timestamp}.csv'), index=False)
    save_display_csv(freq_df, os.path.join(files_dir, f'model_frequency_{timestamp}.csv'), index=False)
    if theta_data:
        save_display_csv(theta_df, os.path.join(files_dir, f'theta_comparison_{timestamp}.csv'), index=False)
    if correlation_data:
        save_display_csv(corr_summary_df, os.path.join(files_dir, f'correlation_summary_{timestamp}.csv'), index=False)
    save_display_csv(team_stats, os.path.join(files_dir, f'team_statistics_{timestamp}.csv'), index=False)
    
    print(f"All tables saved to Table/ and Files/ folders with timestamp {timestamp}")
    print(f"Generated tables:")
    print(f"  1. Model Performance Summary")
    print(f"  2. Model Selection Frequency") 
    print(f"  3. θ-Core Comparison (Points vs GF vs GA)")
    print(f"  4. Comprehensive Correlation Analysis")
    print(f"  5. Team Statistics After Harmonization")

def generate_r2_rmse_agreement_plot(all_results, cwd, timestamp):
    """
    Generate a diagnostic scatterplot comparing R2 and RMSE for fitted laws.

    The paper selects fitted laws by maximum R2. This plot checks whether that
    choice agrees with the lower-is-better RMSE criterion across seasons.
    """
    print("Creating diagnostic plot: R2-RMSE agreement...")

    plots_dir = os.path.join(cwd, 'Plots')
    files_dir = os.path.join(cwd, 'Files')
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(files_dir, exist_ok=True)

    records = []
    for result in all_results:
        official = result.get('official')
        if not official:
            continue

        selected_model = official.get('best_model')
        for model_name, fit in official.get('fit_results', {}).items():
            try:
                r2 = float(fit.get('r2', np.nan))
                rmse = float(fit.get('rmse', np.nan))
            except (TypeError, ValueError):
                continue

            if np.isfinite(r2) and np.isfinite(rmse):
                records.append({
                    'Year': result.get('year'),
                    'Model': model_name,
                    'R2': r2,
                    'RMSE': rmse,
                    'Selected_by_Max_R2': model_name == selected_model
                })

    if not records:
        print("No finite R2/RMSE values available for the diagnostic plot.")
        return

    diagnostic_df = pd.DataFrame(records)
    save_display_csv(diagnostic_df, os.path.join(files_dir, f'r2_rmse_agreement_{timestamp}.csv'), index=False)
    save_display_csv(diagnostic_df, os.path.join(files_dir, 'r2_rmse_agreement.csv'), index=False)

    agreement_count = 0
    season_count = 0
    for _, season_df in diagnostic_df.groupby('Year'):
        if season_df.empty:
            continue
        season_count += 1
        max_r2_model = season_df.loc[season_df['R2'].idxmax(), 'Model']
        min_rmse_model = season_df.loc[season_df['RMSE'].idxmin(), 'Model']
        agreement_count += int(max_r2_model == min_rmse_model)

    tau, p_value = kendalltau(diagnostic_df['R2'], -diagnostic_df['RMSE'])
    agreement_rate = agreement_count / season_count if season_count else np.nan

    fig, ax = plt.subplots(figsize=(10, 7))
    model_colors = {'EL': 'blue', 'ZML': 'green', 'UL': 'red'}

    for model_name in sorted(diagnostic_df['Model'].unique()):
        model_df = diagnostic_df[diagnostic_df['Model'] == model_name]
        ax.scatter(
            model_df['R2'],
            model_df['RMSE'],
            s=42,
            alpha=0.60,
            color=model_colors.get(model_name, 'gray'),
            label=model_name
        )

    selected_df = diagnostic_df[diagnostic_df['Selected_by_Max_R2']]
    ax.scatter(
        selected_df['R2'],
        selected_df['RMSE'],
        s=110,
        facecolors='none',
        edgecolors='black',
        linewidths=1.2,
        label='Selected by max $R^2$'
    )

    annotation = (
        f"Kendall $\\tau(R^2, -RMSE)$ = {tau:.3f} (p={p_value:.3g})\n"
        f"same selected law: {agreement_count}/{season_count} seasons "
        f"({agreement_rate:.1%})"
    )
    ax.text(
        0.03,
        0.97,
        annotation,
        transform=ax.transAxes,
        va='top',
        ha='left',
        fontsize=11,
        bbox=dict(boxstyle='round,pad=0.35', facecolor='white', alpha=0.85)
    )

    ax.set_xlabel('$R^2$ (higher is better)', fontsize=12)
    ax.set_ylabel('RMSE (lower is better)', fontsize=12)
    ax.set_title('$R^2$-RMSE Agreement for Official-Points Rank-Size Fits', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    plt.tight_layout()

    save_plot_files(fig, 'r2_rmse_agreement', timestamp, plots_dir)
    plt.close(fig)

def generate_academic_figures(df, all_results):
    """
    Generate the manuscript figures from the season-level analysis results.

    Figures are saved with stable names for LaTeX and dated names for run
    tracking, following the same convention used for tables.
    """
    
    print("\n4. GENERATING ACADEMIC FIGURES")
    print("-" * 50)
    
    # Use the project Plots folder relative to the configured working directory.
    import os
    cwd = os.getcwd()
    plots_dir = os.path.join(cwd, 'Plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    timestamp = pd.Timestamp.now().strftime("%Y%m%d")
    
    # Figure 1: illustrative rank-size plot(s) for the manuscript example
    # seasons (round-2 reviewer comment 10: two panels, not one - see the
    # comment above EXAMPLE_RANK_SIZE_YEARS).
    print(f"Creating Figure 1: Example Rank-Size Plot for seasons {EXAMPLE_RANK_SIZE_YEARS}...")

    panel_labels = {1937: '(a) 1936-37 -- typical season', 2006: '(b) 2005-06 -- Calciopoli, sanctioned season'}
    fig, axes = plt.subplots(1, len(EXAMPLE_RANK_SIZE_YEARS), figsize=(12 * len(EXAMPLE_RANK_SIZE_YEARS), 8))
    if len(EXAMPLE_RANK_SIZE_YEARS) == 1:
        axes = [axes]

    for ax, example_year in zip(axes, EXAMPLE_RANK_SIZE_YEARS):
        matching_results = [
            result for result in all_results
            if result.get('year') == example_year and 'official' in result
        ]
        if not matching_results:
            raise ValueError(f"No official rank-size result found for season {example_year}")
        example_result = matching_results[0]

        df_season = df[df['Year'] == example_year].sort_values('Pt', ascending=False).reset_index(drop=True)

        official_analysis = example_result['official']
        best_model = official_analysis['best_model']
        fitted_values = official_analysis['fit_results'][best_model]['fitted']
        r2 = official_analysis['fit_results'][best_model]['r2']

        ranks = list(range(1, len(df_season) + 1))
        points = df_season['Pt'].values

        # Plot actual points and the selected fitted curve.
        ax.scatter(ranks, points, color='black', s=60, alpha=0.7, label='Actual Points', zorder=3)
        ax.plot(ranks, fitted_values, '--', color='red', linewidth=2, label=f'Fitted {best_model}', zorder=2)

        # Highlight top and bottom groups to make the rank-size pattern easier to read.
        if len(fitted_values) >= 8:
            ax.fill_between(range(1, 5), fitted_values[:4], alpha=0.3, color='blue',
                             label='Top 4 teams', zorder=1)
            ax.fill_between(range(len(fitted_values) - 3, len(fitted_values) + 1),
                             fitted_values[-4:], alpha=0.3, color='orange',
                             label='Bottom 4 teams', zorder=1)

        # Annotate only the tails to avoid cluttering the plot.
        for rank, team, pts in zip(ranks, df_season['Team'], points):
            if rank <= 4 or rank >= len(ranks) - 3:
                ax.annotate(team, (rank, pts), xytext=(5, 5),
                            textcoords='offset points', fontsize=9, alpha=0.8)

        # Show the zero-points baseline in the illustrative example.
        ax.axhline(y=0, color='black', linewidth=1.2, zorder=1.5)
        _, ymax = ax.get_ylim()
        ax.set_ylim(0, max(ymax, 0))
        set_rank_axis_start(ax, max_rank=len(ranks))

        ax.set_xlabel('Rank', fontsize=14)
        ax.set_ylabel('Points', fontsize=14)
        panel_label = panel_labels.get(example_year, f'Season {example_year}')
        ax.set_title(f'{panel_label}\nBest Model: {best_model}, R² = {r2:.3f}', fontsize=15)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()

    # Save dated and stable versions.
    save_plot_files(fig, 'rank_size_example', timestamp, plots_dir)
    plt.close(fig)

    # Figure 1b: two-panel theta-core area illustration for the same two
    # illustrative seasons (round-2 reviewer comment 10), reusing the
    # already-fitted curves in all_results and the same single-season
    # plotting logic in calculate_theta_core_index() via its external_ax
    # option, so this is not a second, separately-maintained implementation
    # of the area plot.
    print(f"Creating Figure 1b: two-panel theta-core area illustration for seasons {EXAMPLE_RANK_SIZE_YEARS}...")
    fig_area, axes_area = plt.subplots(1, len(EXAMPLE_RANK_SIZE_YEARS), figsize=(7 * len(EXAMPLE_RANK_SIZE_YEARS), 4.5))
    if len(EXAMPLE_RANK_SIZE_YEARS) == 1:
        axes_area = [axes_area]

    for ax_area, example_year in zip(axes_area, EXAMPLE_RANK_SIZE_YEARS):
        matching_results = [r for r in all_results if r.get('year') == example_year and 'official' in r]
        example_result = matching_results[0]
        official_analysis = example_result['official']
        best_model = official_analysis['best_model']
        fitted_values = official_analysis['fit_results'][best_model]['fitted']
        ranks_for_area = official_analysis['ranks']

        calculate_theta_core_index(
            fitted_values, ranks_for_area, example_year, theta=0.5,
            plot=True, show=False, external_ax=ax_area,
        )
        panel_label = panel_labels.get(example_year, f'Season {example_year}')
        ax_area.set_title(f'{panel_label}\n' + ax_area.get_title(), fontsize=12)

    fig_area.tight_layout()
    save_plot_files(fig_area, 'Pt_Area_H_example', timestamp, plots_dir)
    plt.close(fig_area)

    # Figure 2: fit quality over time.
    print("Creating Figure 2: Fit Quality Over Time...")
    
    official_results = [r for r in all_results if 'official' in r]
    years = [r['year'] for r in official_results]
    r2_values = [r['official']['fit_results'][r['official']['best_model']]['r2'] 
                for r in official_results]
    RMSE = [r['official']['fit_results'][r['official']['best_model']]['rmse'] 
                for r in official_results]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    
    # R2 evolution.
    ax1.plot(years, r2_values, 'o-', color='purple', linewidth=2, markersize=4)
    ax1.set_ylabel('R² Value', fontsize=12)
    ax1.set_title('Model Fit Quality Over Time', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # Mark the 1994-1995 rule change.
    ax1.axvline(x=1995, color='red', linestyle='--', alpha=0.7, linewidth=2)
    
    # RMSE evolution.
    ax2.plot(years, RMSE, 'o-', color='darkorange', linewidth=2, markersize=4)
    # Mark the 1994-1995 rule change.
    ax2.axvline(x=1995, color='red', linestyle='--', alpha=0.7, linewidth=2)
    ax2.set_xlabel('Year', fontsize=12)
    ax2.set_ylabel('RMSE Value', fontsize=12)
    ax2.set_title('Model Fit Error Over Time', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    # Use one tick per season to keep the temporal sequence explicit.
    for ax in (ax1, ax2):
        ax.set_xticks(years)                  # one tick per year
        ax.set_xticklabels(years, rotation=90, ha="center", fontsize=8)
    
    plt.tight_layout()
    
    # Save dated and stable versions.
    save_plot_files(plt.gcf(), 'model_selection_timeline', timestamp, plots_dir)
    plt.close()

    # Diagnostic plot comparing the selection metric against RMSE.
    generate_r2_rmse_agreement_plot(all_results, cwd, timestamp)
    
    # Figure 3: correlation evolution.
    print("Creating Figure 3: Correlation Evolution...")
    
    tau_values = [r['ranking_comparison']['kendall_tau'] for r in all_results if 'ranking_comparison' in r]
    
    plt.figure(figsize=(12, 6))
    plt.plot(years, tau_values, 'o-', color='darkgreen', linewidth=2, markersize=6)
    plt.axhline(y=np.mean(tau_values), color='red', linestyle='--', 
                label=f'Mean $\\tau$ = {np.mean(tau_values):.3f}')
    
    # Mark the introduction of the 3-point system.
    plt.axvline(x=1995, color='blue', linestyle='--', alpha=0.7, linewidth=2,
                label='1994-95: 3-point system introduced')
    
    plt.xticks(years, rotation=90, ha="center", fontsize=8)
    plt.xticks(years, rotation=90, ha="center", fontsize=8)
    import matplotlib.ticker as mticker
    ax = plt.gca()
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.ticklabel_format(style='plain', axis='x', useOffset=False)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel("Kendall's $\\tau$", fontsize=12)
    plt.title('Evolution of Ranking Correlation (Official vs Goal-based)', fontsize=14)
    # Legend moved to bottom right (round-2 reviewer minor remark, Figure 8):
    # the top area of this plot is busy with high-tau points, while the
    # bottom right is comparatively empty.
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_plot_files(plt.gcf(), 'correlation_evolution', timestamp, plots_dir)
    plt.close()
    
    # Figure 3.1: correlation comparison by ranking pair.
    print("Creating Figure 3.1: Correlation Comparison...")
    
    corr_keys   = ['points_vs_goals_for', 'points_vs_goals_against',
                   'points_vs_goal_based','goals_for_vs_goals_against']
    corr_labels = [
        r"$P_m$ vs GF",
        r"$P_m$ vs GA",
        r"$P_m$ vs Goal-based",
        "GF vs GA"
    ]
    key_to_x = {k:i for i,k in enumerate(corr_keys)}
    
    X, Y, P, Years = [], [], [], []
    for r in all_results:
        cdict = r.get('correlations', {})
        for k in corr_keys:
            c = cdict.get(k)
            if c is None:
                continue
            Y.append(c.get('tau'))
            P.append(c.get('p_value', 1.0))
            X.append(key_to_x[k])
            Years.append(r.get('year', np.nan))
    
    X = np.array(X, dtype=float)
    Y = np.array(Y, dtype=float)
    P = np.array(P, dtype=float)
    Years = np.array(Years, dtype=float)
    
    # Jitter points so overlapping seasons remain visible.
    rng = np.random.default_rng(42)
    Xj = X + 0.12 * rng.standard_normal(len(X))
    
    plt.figure(figsize=(10, 6))
    
    # Track legend categories so each appears only once.
    labels_used = {}
    
    # Encode statistical significance by color and period by marker shape.
    for x, y, pval, yr in zip(Xj, Y, P, Years):
        signif = (pval <= 0.05)
        marker = 'o' if yr < 1995 else 's'
    
        if signif:
            facecolor = (0.0, 0.6, 0.0, 0.3)   # green fill, alpha=0.3
            edgecolor = (0.0, 0.6, 0.0, 1.0)   # solid green border
        else:
            facecolor = (0.5, 0.5, 0.5, 0.1)   # grey fill, faint
            edgecolor = (0.5, 0.5, 0.5, 0.3)   # faint grey border
    
        # Build a unique key for each legend category.
        label_key = ("before" if yr < 1995 else "after",
                     "sig" if signif else "nsig")
    
        # Assign each legend label only once.
        if label_key not in labels_used:
            if yr < 1995 and signif:
                label = r"Before 1995, $p \leq 0.05$"
            elif yr < 1995 and not signif:
                label = r"Before 1995, $p > 0.05$"
            elif yr >= 1995 and signif:
                label = r"1995+, $p \leq 0.05$"
            else:
                label = r"1995+, $p > 0.05$"
            labels_used[label_key] = True
        else:
            label = None
    
        plt.scatter(x, y,
                    facecolors=[facecolor],
                    edgecolors=[edgecolor],
                    linewidth=1,
                    s=50, marker=marker, label=label)
    
    plt.axhline(y=0, color='dimgray', linestyle=':', linewidth=1.2, zorder=0)

    # Build the legend from the labels attached to the scatter points.
    plt.legend(fontsize=11, title="Period × Significance")

    # Use ranking-pair labels as categorical x-axis ticks.
    plt.xticks(
        ticks=range(len(corr_keys)),
        labels=corr_labels,
        rotation=45,
        ha="right",
        fontsize=10
    )

    save_plot_files(plt.gcf(), 'correlation_scatterplots', timestamp, plots_dir)
    plt.close()
    
    # Figure 4: theta-core distribution.
    print("Creating Figure 4: $\\theta$-Core Distribution...")
    
    # Extract theta=0.5 values for all available official rankings.
    theta_05_values = []
    for result in all_results:
        if 'official' in result and 'cores' in result['official']:
            cores = result['official']['cores']
            if 'theta_0.5' in cores:
                theta_05_values.append(cores['theta_0.5']['epsilon_theta'])
    
    if theta_05_values:
        plt.figure(figsize=(10, 6))
        plt.hist(theta_05_values, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.axvline(x=np.mean(theta_05_values), color='red', linestyle='--', 
                   label=f'Mean = {np.mean(theta_05_values):.3f}')
        plt.xlabel('$\\theta$-Core Ratio (ε₀.₅)', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.title('Distribution of $\\theta$-Core Ratios ($\\theta$ = 0.5)', fontsize=14)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_plot_files(plt.gcf(), 'theta_core_distribution', timestamp, plots_dir)
        plt.close()
    
    # Figure 5: summary statistics.
    print("Creating Figure 5: Summary Statistics...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # R2 distribution.
    ax1.hist(r2_values, bins=15, alpha=0.7, color='lightcoral', edgecolor='black')
    ax1.set_xlabel('R² Value', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Distribution of R² Values', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # Kendall tau distribution.
    ax2.hist(tau_values, bins=15, alpha=0.7, color='lightgreen', edgecolor='black')
    ax2.set_xlabel("Kendall's τ", fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Distribution of Ranking Correlations', fontsize=14)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_plot_files(plt.gcf(), 'summary_statistics', timestamp, plots_dir)
    plt.close()
    
    # Figure 6: theta-core boxplots using LaTeX column labels.
    print("Creating Figure 6: θ-Core Boxplots...")

    theta_data = []
    for result in all_results:
        if all(var in result for var in ['points', 'goals_for', 'goals_against']):
            row = {'Year': result['year']}
            for var_name, var_key in [('Pt', 'points'), ('GF', 'goals_for'), ('GA', 'goals_against')]:
                if 'cores' in result[var_key] and 'theta_0.5' in result[var_key]['cores']:
                    core_data = result[var_key]['cores']['theta_0.5']
                    row[f'$H_{{\\theta,\\mathrm{{{var_name}}}}}$']        = core_data['H_theta']
                    row[f'$\\varepsilon_{{\\theta,\\mathrm{{{var_name}}}}}$'] = core_data['epsilon_theta']
            if len(row) > 1:
                theta_data.append(row)

    if theta_data:
        theta_df = pd.DataFrame(theta_data)

        # Place H_theta and epsilon_theta boxplots side by side.
        h_cols = [c for c in theta_df.columns if c.startswith('$H_')]
        eps_cols = [c for c in theta_df.columns if c.startswith(r'$\varepsilon')]

        h_data = theta_df.melt(id_vars=['Year'], value_vars=h_cols,
                               var_name='Metric', value_name='H_theta')
        eps_data = theta_df.melt(id_vars=['Year'], value_vars=eps_cols,
                                 var_name='Metric', value_name='Epsilon_theta')

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=False)

        sns.boxplot(data=h_data, x='Metric', y='H_theta', palette='Set2', ax=ax1)
        ax1.set_title(r'$\theta$-Core $H_\theta$ distribution (Points vs GF vs GA)')
        ax1.set_ylabel(r'$H_\theta$')
        ax1.set_xlabel('')

        # Add a small margin around the observed H_theta range.
        ymin, ymax = h_data['H_theta'].min(), h_data['H_theta'].max()
        ax1.set_ylim(ymin - 0.05 * abs(ymax - ymin), ymax + 0.05 * abs(ymax - ymin))

        sns.boxplot(data=eps_data, x='Metric', y='Epsilon_theta', palette='Set3', ax=ax2)
        ax2.set_title(r'$\theta$-Core $\varepsilon_\theta$ distribution (Points vs GF vs GA)')
        ax2.set_ylabel(r'$\varepsilon_\theta$')
        ax2.set_xlabel('')
        for ax in (ax1, ax2):
            ax.minorticks_on()
            ax.grid(which='major', linestyle=':', linewidth=0.5, alpha=0.5)
            ax.grid(which='minor', linestyle=':', linewidth=0.5, alpha=0.3)

        plt.tight_layout()
        save_plot_files(fig, 'theta_core_boxplots', timestamp, plots_dir)
        plt.close(fig)

    
    print(f"All figures saved to Plots/ folder with timestamp {timestamp}")
#%%

def generate_theta_evolution_plots(all_results):
    """
    Generate plots showing how theta varies over time for fixed H_theta values.

    These figures use the full theta series saved during season analysis to
    compare how stable core positions behave across ranking variables.
    """
    
    print("\n5. GENERATING THETA EVOLUTION PLOTS")
    print("-" * 50)
    
    # Use the project Plots folder relative to the configured working directory.
    import os
    cwd = os.getcwd()
    plots_dir = os.path.join(cwd, 'Plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    timestamp = pd.Timestamp.now().strftime("%Y%m%d")
    
    # Collect theta series by rank position for each ranking variable.
    years = []
    theta_data_pt = {}  # Maps H_theta to theta values over seasons.
    theta_data_gf = {}
    theta_data_ga = {}
    
    for result in all_results:
        if all(key in result for key in ['points', 'goals_for', 'goals_against']):
            year = result['year']
            years.append(year)
            
            # Points theta series.
            if 'theta_series' in result['points'] and result['points']['theta_series']:
                for h_theta, theta_val in result['points']['theta_series'].items():
                    if h_theta not in theta_data_pt:
                        theta_data_pt[h_theta] = []
                    theta_data_pt[h_theta].append(theta_val)
            
            # Goals-for theta series.
            if 'theta_series' in result['goals_for'] and result['goals_for']['theta_series']:
                for h_theta, theta_val in result['goals_for']['theta_series'].items():
                    if h_theta not in theta_data_gf:
                        theta_data_gf[h_theta] = []
                    theta_data_gf[h_theta].append(theta_val)
            
            # Goals-against theta series.
            if 'theta_series' in result['goals_against'] and result['goals_against']['theta_series']:
                for h_theta, theta_val in result['goals_against']['theta_series'].items():
                    if h_theta not in theta_data_ga:
                        theta_data_ga[h_theta] = []
                    theta_data_ga[h_theta].append(theta_val)
    
    if not years or not any([theta_data_pt, theta_data_gf, theta_data_ga]):
        print("No theta series data available for plotting")
        return
    
    # Plot 1: theta evolution for selected H_theta values in the points ranking.
    if theta_data_pt:
        plt.figure(figsize=(14, 8))
        
        # Select representative core positions that exist in every season.
        h_theta_values = sorted(theta_data_pt.keys())
        selected_h = [h for h in h_theta_values if h in [2, 4, 6, 8, 10] and len(theta_data_pt[h]) == len(years)]
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        for i, h_theta in enumerate(selected_h[:5]):
            theta_vals = theta_data_pt[h_theta]
            plt.plot(years, theta_vals, 'o-', color=colors[i], linewidth=2, 
                    label=f'$H_\\theta$ = {h_theta}', markersize=4)
        
        plt.xlabel('Year', fontsize=12)
        plt.ylabel('$\\theta$ Value', fontsize=12)
        plt.title('Evolution of $\\theta$ Values for Fixed $H_\\theta$ Positions (Points Ranking)', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        # Mark the introduction of the 3-point system.
        plt.axvline(x=1995, color='red', linestyle='--', alpha=0.7, linewidth=2,
                    label='1994-95: 3-point system')
        
        plt.xticks(years, [str(y) for y in years], rotation=90, ha="center", fontsize=8)
        plt.tight_layout()
        
        save_plot_files(plt.gcf(), 'theta_evolution_points', timestamp, plots_dir)
        plt.close()
        
        print(f"Created theta evolution plot for Points ranking")
    
    # Plot 2: compare theta evolution across all ranking methods.
    if theta_data_pt and theta_data_gf and theta_data_ga:
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12))
        
        # Select a common H_theta value present in all datasets.
        common_h = None
        for h in [4, 5, 6, 3, 7, 2]:  # Prefer middle-ranked core positions.
            if (h in theta_data_pt and h in theta_data_gf and h in theta_data_ga and 
                len(theta_data_pt[h]) == len(years) and 
                len(theta_data_gf[h]) == len(years) and 
                len(theta_data_ga[h]) == len(years)):
                common_h = h
                break
        
        if common_h:
            # Points ranking.
            ax1.plot(years, theta_data_pt[common_h], 'o-', color='blue', linewidth=2, 
                    label=f'Points ($H_\\theta$ = {common_h})', markersize=4)
            ax1.set_ylabel('$\\theta$ Value', fontsize=12)
            ax1.set_title(f'$\\theta$ Evolution for $H_\\theta$ = {common_h}: Points Ranking', fontsize=12)
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            ax1.axvline(x=1995, color='red', linestyle='--', alpha=0.7, linewidth=2)
            
            # Goals-for ranking.
            ax2.plot(years, theta_data_gf[common_h], 'o-', color='green', linewidth=2, 
                    label=f'Goals For ($H_\\theta$ = {common_h})', markersize=4)
            ax2.set_ylabel('$\\theta$ Value', fontsize=12)
            ax2.set_title(f'$\\theta$ Evolution for $H_\\theta$ = {common_h}: Goals For Ranking', fontsize=12)
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            ax2.axvline(x=1995, color='red', linestyle='--', alpha=0.7, linewidth=2)
            
            # Goals-against ranking.
            ax3.plot(years, theta_data_ga[common_h], 'o-', color='red', linewidth=2, 
                    label=f'Goals Against ($H_\\theta$ = {common_h})', markersize=4)
            ax3.set_xlabel('Year', fontsize=12)
            ax3.set_ylabel('$\\theta$ Value', fontsize=12)
            ax3.set_title(f'$\\theta$ Evolution for $H_\\theta$ = {common_h}: Goals Against Ranking', fontsize=12)
            ax3.grid(True, alpha=0.3)
            ax3.legend()
            ax3.axvline(x=1995, color='red', linestyle='--', alpha=0.7, linewidth=2)
            
            # Use one tick per season on each panel.
            for ax in (ax1, ax2, ax3):
                ax.set_xticks(years)                  # one tick per year
                ax.set_xticklabels(years, rotation=90, ha="center", fontsize=8)
            
            plt.tight_layout()
            
            save_plot_files(plt.gcf(), 'theta_evolution_comparison', timestamp, plots_dir)
            plt.close()
            
            print(f"Created theta evolution comparison plot for H_θ = {common_h}")
    
    # Plot 3: heatmap of theta values over time and H_theta positions.
    if theta_data_pt:
        # Create a heatmap for the points ranking when enough data are available.
        h_values = sorted([h for h in theta_data_pt.keys() if len(theta_data_pt[h]) == len(years)])
        if len(h_values) > 5 and len(years) > 10:  # Require enough rows and seasons.
            # Matrix rows are H_theta positions and columns are seasons.
            theta_matrix = np.zeros((len(h_values), len(years)))
            for i, h in enumerate(h_values):
                theta_matrix[i, :] = theta_data_pt[h]
            
            plt.figure(figsize=(16, 10))
            im = plt.imshow(theta_matrix, cmap='viridis', aspect='auto', interpolation='nearest')
            
            plt.colorbar(im, label='$\\theta$ Value')
            plt.xlabel('Year', fontsize=12)
            plt.ylabel('$H_\\theta$ Position', fontsize=12)
            plt.title('$\\theta$ Values Heatmap: Points Ranking Over Time and Positions', fontsize=14)
            
            # Use dense season ticks and lighter H_theta ticks for readability.
            year_step = max(1, len(years) // 10)
            plt.xticks(range(len(years)), years, rotation=90, ha="center", fontsize=8)

            h_step = max(1, len(h_values) // 10)
            plt.yticks(range(0, len(h_values), h_step), 
                      [h_values[i] for i in range(0, len(h_values), h_step)])
            plt.tight_layout()
            save_plot_files(plt.gcf(), 'theta_heatmap_points', timestamp, plots_dir)
            plt.close()
            
            print(f"Created theta heatmap for Points ranking")
    
    print(f"Theta evolution plots saved to Plots/ folder with timestamp {timestamp}")
#%%
def analyze_season_level_theta_cores(all_results, alpha_H=0.5, alpha_eps=0.5,theta_values=[0.3, 0.5, 0.7]):
    """
    Aggregate theta-core measures to compare entire seasons.
    
    The aggregation follows the manuscript equations:
    H_theta(G_m) = alpha_H * H_theta(GF_m) - (1 - alpha_H) * H_theta(GA_m)
    epsilon_theta(G_m) = alpha_eps * epsilon_theta(GF_m)
                         + (1 - alpha_eps) * [1 - epsilon_theta(GA_m)].

    The resulting season rankings are correlated with the official
    point-based season rankings.
    """
    season_analysis = {}
    
    for theta in theta_values:
        theta_key = f'theta_{theta}'
        season_data = []
        
        for season_result in all_results:
            year = season_result['year']
            
            # Require all three ranking variables for the same theta threshold.
            if (theta_key in season_result['points']['cores'] and 
                theta_key in season_result['goals_for']['cores'] and
                theta_key in season_result['goals_against']['cores']):
                
                # Individual H_theta values.
                H_theta_P = season_result['points']['cores'][theta_key]['H_theta']
                H_theta_GF = season_result['goals_for']['cores'][theta_key]['H_theta']
                H_theta_GA = season_result['goals_against']['cores'][theta_key]['H_theta']
                
                # Individual epsilon_theta values.
                eps_theta_P = season_result['points']['cores'][theta_key]['epsilon_theta']
                eps_theta_GF = season_result['goals_for']['cores'][theta_key]['epsilon_theta']
                eps_theta_GA = season_result['goals_against']['cores'][theta_key]['epsilon_theta']
                
                # Aggregated H_theta from goals for and goals against.
                H_theta_G = alpha_H * H_theta_GF - (1 - alpha_H) * H_theta_GA
                
                # Aggregated epsilon_theta, with goals against inverted.
                eps_theta_G = alpha_eps * eps_theta_GF + (1 - alpha_eps) * (1 - eps_theta_GA)
                
                season_data.append({
                    'year': year,
                    'H_theta_P': H_theta_P,
                    'H_theta_GF': H_theta_GF,
                    'H_theta_GA': H_theta_GA,
                    'H_theta_G': H_theta_G,
                    'eps_theta_P': eps_theta_P,
                    'eps_theta_GF': eps_theta_GF,
                    'eps_theta_GA': eps_theta_GA,
                    'eps_theta_G': eps_theta_G,
                    'n_teams': season_result['n_teams']
                })
        
        # Use a DataFrame for ranking, correlation, and summary statistics.
        df_seasons = pd.DataFrame(season_data)
        
        if not df_seasons.empty:
            # Rank seasons by decreasing theta-core values.
            df_seasons['H_theta_G_rank'] = df_seasons['H_theta_G'].rank(method='dense', ascending=False)
            df_seasons['H_theta_P_rank'] = df_seasons['H_theta_P'].rank(method='dense', ascending=False)
            df_seasons['eps_theta_G_rank'] = df_seasons['eps_theta_G'].rank(method='dense', ascending=False)
            df_seasons['eps_theta_P_rank'] = df_seasons['eps_theta_P'].rank(method='dense', ascending=False)
            
            # Compare goal-based season rankings with point-based season rankings.
            tau_H, p_H = kendalltau(df_seasons['H_theta_G_rank'], df_seasons['H_theta_P_rank'])
            tau_eps, p_eps = kendalltau(df_seasons['eps_theta_G_rank'], df_seasons['eps_theta_P_rank'])
            
            # Store sorted views for CSV exports and top-season tables.
            df_seasons_H_sorted = df_seasons.sort_values('H_theta_G', ascending=False)
            df_seasons_eps_sorted = df_seasons.sort_values('eps_theta_G', ascending=False)
            df_seasons_P_H_sorted = df_seasons.sort_values('H_theta_P', ascending=False)
            df_seasons_P_eps_sorted = df_seasons.sort_values('eps_theta_P', ascending=False)
            
            season_analysis[theta] = {
                'data': df_seasons,
                'sorted_by_H_G': df_seasons_H_sorted,
                'sorted_by_eps_G': df_seasons_eps_sorted,
                'sorted_by_H_P': df_seasons_P_H_sorted,
                'sorted_by_eps_P': df_seasons_P_eps_sorted,
                'correlations': {
                    'H_theta_correlation': {'tau': tau_H, 'p_value': p_H},
                    'eps_theta_correlation': {'tau': tau_eps, 'p_value': p_eps}
                },
                'statistics': {
                    'mean_H_theta_G': df_seasons['H_theta_G'].mean(),
                    'std_H_theta_G': df_seasons['H_theta_G'].std(),
                    'mean_eps_theta_G': df_seasons['eps_theta_G'].mean(),
                    'std_eps_theta_G': df_seasons['eps_theta_G'].std(),
                    'mean_H_theta_P': df_seasons['H_theta_P'].mean(),
                    'std_H_theta_P': df_seasons['H_theta_P'].std(),
                    'mean_eps_theta_P': df_seasons['eps_theta_P'].mean(),
                    'std_eps_theta_P': df_seasons['eps_theta_P'].std()
                }
            }
    
    return season_analysis
#%%
def generate_season_theta_analysis_plots(season_analysis, cwd, timestamp):
    """
    Generate plots for the season-level theta-core aggregation analysis.

    The panels compare point-based season rankings with aggregated goal-based
    season rankings across H_theta and epsilon_theta measures.
    """
    print("Generating season-level θ-core analysis plots...")
    
    # Keep season-level aggregation plots in their own folder.
    plots_dir = os.path.join(cwd, 'Plots', 'Season_Theta_Analysis')
    os.makedirs(plots_dir, exist_ok=True)
    
    # Plot 1: season ranking comparison for theta=0.5.
    theta = 0.5
    if theta in season_analysis:
        df = season_analysis[theta]['data']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Panel 1: H_theta values over time.
        axes[0,0].plot(df['year'], df['H_theta_P'], 'o-', label='$H_{\\theta}(P)$', alpha=0.7, markersize=4)
        axes[0,0].plot(df['year'], df['H_theta_G'], 's-', label='$H_{\\theta}(G)$', alpha=0.7, markersize=4)
        axes[0,0].axvline(x=1995, color='red', linestyle='--', alpha=1, label='Rule change')
        axes[0,0].set_xlabel('Year')
        axes[0,0].set_ylabel('$H_\\theta$ values')
        axes[0,0].set_title(
            r"Evolution of $H_{\theta}$ Values ($\theta=$" + f"{theta})"
        )
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # Panel 2: epsilon_theta values over time.
        axes[0,1].plot(df['year'], df['eps_theta_P'], 'o-', label='$\\varepsilon_{\\theta}(P)$', alpha=0.7, markersize=4)
        axes[0,1].plot(df['year'], df['eps_theta_G'], 's-', label='$\\varepsilon_{\\theta}(G)$', alpha=0.7, markersize=4)
        axes[0,1].axvline(x=1995, color='red', linestyle='--', alpha=1, label='Rule change')
        axes[0,1].set_xlabel('Year')
        axes[0,1].set_ylabel('$\\varepsilon_{\\theta}$ values')
        axes[0,1].set_title(
            r"Evolution of $\varepsilon_{\theta}$ Values ($\theta=$" + f"{theta})"
        )
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # Panel 3: season ranking correlation based on H_theta.
        axes[1,0].scatter(df['H_theta_P_rank'], df['H_theta_G_rank'], alpha=0.4, s = 16)
        
        x_min, x_max = df['H_theta_P_rank'].min(), df['H_theta_P_rank'].max()
        y_min, y_max = df['H_theta_G_rank'].min(), df['H_theta_G_rank'].max()
        
        # Draw the perfect-correlation reference line over the observed range.
        low  = min(x_min, y_min)
        high = max(x_max, y_max)
        axes[1,0].plot([low, high], [low, high], 'r--', alpha=1, label='Perfect correlation')
        tau_H = season_analysis[theta]['correlations']['H_theta_correlation']['tau']
        tau_H_p_value = season_analysis[theta]['correlations']['H_theta_correlation']['p_value']
        axes[1,0].set_xlabel('$H_\\theta(P)$ Rank')
        axes[1,0].set_ylabel('$H_\\theta(G)$ Rank')
        axes[1,0].set_title(f'Season Rankings: $H_\\theta(P)$ vs $H_\\theta(G)$\n $\\tau$ = {tau_H:.3f}, p_value = {tau_H_p_value:.3f}')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # Panel 4: season ranking correlation based on epsilon_theta.
        axes[1,1].scatter(df['eps_theta_P_rank'], df['eps_theta_G_rank'], alpha=0.4, s = 16)

        x_min, x_max = df['eps_theta_P_rank'].min(), df['eps_theta_P_rank'].max()
        y_min, y_max = df['eps_theta_G_rank'].min(), df['eps_theta_G_rank'].max()
        
        # Draw the perfect-correlation reference line over the observed range.
        low  = min(x_min, y_min)
        high = max(x_max, y_max)
        axes[1,1].plot([low, high], [low, high], 'r--', alpha=1, label='Perfect correlation')

        tau_eps = season_analysis[theta]['correlations']['eps_theta_correlation']['tau']
        tau_eps_p_value = season_analysis[theta]['correlations']['eps_theta_correlation']['p_value']

        axes[1,1].set_xlabel('$\\varepsilon_\\theta(P)$ Rank')
        axes[1,1].set_ylabel('$\\varepsilon_\\theta(G)$ Rank')
        axes[1,1].set_title(f'Season Rankings: $\\varepsilon_\\theta(P)$ vs $\\varepsilon_\\theta(G)$ \n $\\tau$ = {tau_eps:.3f}, p_value = {tau_eps_p_value:.3f}')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        # Use one tick per season on the time-series panels.
        years = df['year'].tolist()
        for ax in (axes[0,0], axes[0,1]):
            ax.set_xticks(years)
            ax.set_xticklabels(years, rotation=90, ha="center", fontsize=8)
        
        plt.tight_layout()
        save_plot_files(plt.gcf(), 'season_theta_analysis', timestamp, plots_dir)
        plt.close()
    
    # Plot 2: compare aggregation results across theta thresholds.
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    theta_values = [0.3, 0.5, 0.7]
    for i, theta in enumerate(theta_values):
        if theta in season_analysis:
            df = season_analysis[theta]['data']
            
            # H_theta correlations.
            axes[0,i].scatter(df['H_theta_P'], df['H_theta_G'], alpha=0.6)
            axes[0,i].set_xlabel(r'$H_{\theta}(P)$')
            axes[0,i].set_ylabel(r'$H_{\theta}(G)$')
            tau_H = season_analysis[theta]['correlations']['H_theta_correlation']['tau']
            p_H   = season_analysis[theta]['correlations']['H_theta_correlation']['p_value']
            axes[0,i].set_title(
                fr'$\theta={theta}$: $H_{{\theta}}$ Correlation' '\n'
                fr'$\tau={tau_H:.3f}$, $p={p_H:.3g}$'
            )
            axes[0,i].grid(True, alpha=0.3)
            
            # Epsilon_theta correlations.
            axes[1,i].scatter(df['eps_theta_P'], df['eps_theta_G'], alpha=0.6)
            axes[1,i].set_xlabel(r'$\varepsilon_{\theta}(P)$')
            axes[1,i].set_ylabel(r'$\varepsilon_{\theta}(G)$')
            tau_eps = season_analysis[theta]['correlations']['eps_theta_correlation']['tau']
            p_eps   = season_analysis[theta]['correlations']['eps_theta_correlation']['p_value']
            axes[1,i].set_title(
                fr'$\theta={theta}$: $\varepsilon_{{\theta}}$ Correlation' '\n'
                fr'$\tau={tau_eps:.3f}$, $p={p_eps:.3g}$'
            )
            axes[1,i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_plot_files(plt.gcf(), 'multi_theta_season_analysis', timestamp, plots_dir)
    plt.close()
    
    print("Season θ-core analysis plots generated.")
#%%
def generate_season_theta_tables(season_analysis, cwd, timestamp):
    """
    Generate LaTeX tables for the season-level theta-core analysis.

    These tables summarize rank correlations and list the seasons with the
    highest aggregated goal-based theta-core values.
    """
    print("Generating season-level θ-core analysis tables...")
    
    # Use the project Table folder for manuscript-ready TeX files.
    table_dir = os.path.join(cwd, 'Table')
    os.makedirs(table_dir, exist_ok=True)

    def save_latex_table_files(latex_content, base_filename):
        """
        Save season-level LaTeX tables under dated and stable filenames.

        Negative-number formatting is centralized here for consistency with the
        other table exports.
        """
        latex_content = format_negative_numbers_for_latex(latex_content)
        with open(os.path.join(table_dir, f'{base_filename}_{timestamp}.tex'), 'w', encoding='utf-8') as f:
            f.write(latex_content)
        with open(os.path.join(table_dir, f'{base_filename}.tex'), 'w', encoding='utf-8') as f:
            f.write(latex_content)
    
    # Table 1: season correlation summary.
    latex_content = """\\begin{table}[H]
\\centering
\\caption{Season-Level $\\theta$-Core Ranking Correlations between official point-based season rankings and aggregated goal-based season rankings across different $\\theta$ values}
\\label{tab:season_theta_correlations}
\\begin{tabular}{lcccc}
\\toprule
$\\theta$ & $H_\\theta$ Correlation ($\\tau$) & p-value & $\\varepsilon_\\theta$ Correlation ($\\tau$) & p-value \\\\
\\midrule
"""
    
    for theta in [0.3, 0.5, 0.7]:
        if theta in season_analysis:
            corr_data = season_analysis[theta]['correlations']
            tau_H = corr_data['H_theta_correlation']['tau']
            p_H = corr_data['H_theta_correlation']['p_value']
            tau_eps = corr_data['eps_theta_correlation']['tau']
            p_eps = corr_data['eps_theta_correlation']['p_value']
            
            latex_content += f"{theta:.1f} & {tau_H:.3f} & {p_H:.3f} & {tau_eps:.3f} & {p_eps:.3f} \\\\\n"
    
    latex_content += """\\bottomrule
\\end{tabular}
\\end{table}
"""
    
    # Save dated and stable versions.
    save_latex_table_files(latex_content, 'season_theta_correlations')
    
    # Table 2: top seasons by aggregated H_theta and epsilon_theta.
    theta = 0.5
    if theta in season_analysis:
        df = season_analysis[theta]['data']
        
        # Top 10 seasons by H_theta(G).
        top_H = df.nlargest(10, 'H_theta_G')[['year', 'H_theta_G', 'H_theta_P', 'H_theta_G_rank', 'H_theta_P_rank']]
        h_theta_integer_cols = {}
        for col in ['H_theta_G', 'H_theta_P']:
            numeric_values = pd.to_numeric(top_H[col], errors='coerce').dropna()
            h_theta_integer_cols[col] = (
                not numeric_values.empty
                and np.allclose(numeric_values, np.round(numeric_values))
            )

        def format_h_theta_table_value(value, col):
            """Format H_theta values as integers when the column is integer-valued."""
            if pd.isna(value):
                return ""
            if h_theta_integer_cols[col]:
                return f"{int(round(float(value)))}"
            return f"{float(value):.2f}"
        
        latex_content = """\\begin{table}[H]
\\centering
\\caption{Top 10 Seasons by Aggregated $H_\\theta(G)$ Values ($\\theta$=0.5)}
\\label{tab:top_seasons_H_theta}
\\begin{tabular}{lccccc}
\\toprule
Season & $H_\\theta(G)$ & $H_\\theta(P)$ & $H_\\theta(G)$ Rank & $H_\\theta(P)$ Rank \\\\
\\midrule
"""
        
        for _, row in top_H.iterrows():
            latex_content += (
                f"{int(row['year'])} & "
                f"{format_h_theta_table_value(row['H_theta_G'], 'H_theta_G')} & "
                f"{format_h_theta_table_value(row['H_theta_P'], 'H_theta_P')} & "
            )
            latex_content += f"{int(row['H_theta_G_rank'])} & {int(row['H_theta_P_rank'])} \\\\\n"
        
        latex_content += """\\bottomrule
\\end{tabular}
\\end{table}
"""
        
        # Save dated and stable versions.
        save_latex_table_files(latex_content, 'top_seasons_H_theta')
        
        # Top 10 seasons by epsilon_theta(G).
        top_eps = df.nlargest(10, 'eps_theta_G')[['year', 'eps_theta_G', 'eps_theta_P', 'eps_theta_G_rank', 'eps_theta_P_rank']]
        
        latex_content = """\\begin{table}[H]
\\centering
\\caption{Top 10 Seasons by Aggregated $\\varepsilon_\\theta(G)$ Values ($\\theta$=0.5)}
\\label{tab:top_seasons_eps_theta}
\\begin{tabular}{lccccc}
\\toprule
Season & $\\varepsilon_\\theta(G)$ & $\\varepsilon_\\theta(P)$ & $\\varepsilon_\\theta(G)$ Rank & $\\varepsilon_\\theta(P)$ Rank \\\\
\\midrule
"""
        
        for _, row in top_eps.iterrows():
            latex_content += f"{int(row['year'])} & {row['eps_theta_G']:.3f} & {row['eps_theta_P']:.3f} & "
            latex_content += f"{int(row['eps_theta_G_rank'])} & {int(row['eps_theta_P_rank'])} \\\\\n"
        
        latex_content += """\\bottomrule
\\end{tabular}
\\end{table}
"""
        
        # Save dated and stable versions.
        save_latex_table_files(latex_content, 'top_seasons_eps_theta')
    
    print("Season θ-core analysis tables generated.")

def save_season_theta_data(season_analysis, cwd, timestamp):
    """
    Save the season-level theta-core analysis data to CSV files.

    The exports include the combined dataset, correlation summaries, and sorted
    season rankings used to inspect the aggregated goal-based measures.
    """
    print("Saving season-level θ-core analysis data...")
    
    # Use the project Files folder for supplementary data.
    files_dir = os.path.join(cwd, 'Files')
    os.makedirs(files_dir, exist_ok=True)
    
    # Combine all theta thresholds into one supplementary dataset.
    all_data = []
    for theta, data in season_analysis.items():
        df = data['data'].copy()
        df['theta'] = theta
        all_data.append(df)
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        save_display_csv(combined_df, os.path.join(files_dir, f'season_theta_analysis_{timestamp}.csv'), index=False)
    
    # Save one row per theta threshold with correlations and summary statistics.
    corr_summary = []
    for theta, data in season_analysis.items():
        corr_data = data['correlations']
        stats_data = data['statistics']
        corr_summary.append({
            'theta': theta,
            'H_theta_tau': corr_data['H_theta_correlation']['tau'],
            'H_theta_p_value': corr_data['H_theta_correlation']['p_value'],
            'eps_theta_tau': corr_data['eps_theta_correlation']['tau'],
            'eps_theta_p_value': corr_data['eps_theta_correlation']['p_value'],
            'mean_H_theta_G': stats_data['mean_H_theta_G'],
            'std_H_theta_G': stats_data['std_H_theta_G'],
            'mean_eps_theta_G': stats_data['mean_eps_theta_G'],
            'std_eps_theta_G': stats_data['std_eps_theta_G'],
            'mean_H_theta_P': stats_data['mean_H_theta_P'],
            'std_H_theta_P': stats_data['std_H_theta_P'],
            'mean_eps_theta_P': stats_data['mean_eps_theta_P'],
            'std_eps_theta_P': stats_data['std_eps_theta_P']
        })
    
    df_corr_summary = pd.DataFrame(corr_summary)
    save_display_csv(df_corr_summary, os.path.join(files_dir, f'season_theta_correlations_{timestamp}.csv'), index=False)
    
    # Save sorted season rankings for each theta threshold.
    for theta, data in season_analysis.items():
        # Save seasons sorted by H_theta(G).
        save_display_csv(
            data['sorted_by_H_G'],
            os.path.join(files_dir, f'seasons_ranked_by_H_theta_G_{theta}_{timestamp}.csv'), 
            index=False
        )
        
        # Save seasons sorted by epsilon_theta(G).
        save_display_csv(
            data['sorted_by_eps_G'],
            os.path.join(files_dir, f'seasons_ranked_by_eps_theta_G_{theta}_{timestamp}.csv'), 
            index=False
        )
    
    print("Season θ-core analysis data saved.")


def save_theta_series_data(all_results):
    """
    Save full theta series data for each season and ranking variable.

    These files support additional checks on how theta changes across H_theta
    positions beyond the fixed thresholds reported in the manuscript tables.
    """
    
    print("\n6. SAVING THETA SERIES DATA")
    print("-" * 50)
    
    # Use the project Files folder for supplementary data.
    import os
    cwd = os.getcwd()
    files_dir = os.path.join(cwd, 'Files')
    os.makedirs(files_dir, exist_ok=True)
    
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    
    # Collect one wide row per season.
    theta_series_data = []
    
    for result in all_results:
        if all(key in result for key in ['points', 'goals_for', 'goals_against']):
            year = result['year']
            n_teams = result['n_teams']
            
            # Start each row with season identifiers.
            base_row = {'Year': year, 'N_Teams': n_teams}
            
            # Use the maximum available H_theta to create consistent columns.
            max_h = max([
                max(result['points'].get('theta_series', {}).keys(), default=0),
                max(result['goals_for'].get('theta_series', {}).keys(), default=0),
                max(result['goals_against'].get('theta_series', {}).keys(), default=0)
            ])
            
            if max_h > 0:
                row = base_row.copy()
                
                # Add theta series values for all three ranking variables.
                for h in range(1, max_h + 1):
                    pt_theta = result['points'].get('theta_series', {}).get(h, np.nan)
                    gf_theta = result['goals_for'].get('theta_series', {}).get(h, np.nan)
                    ga_theta = result['goals_against'].get('theta_series', {}).get(h, np.nan)
                    
                    row[f'Theta_Points_H{h}'] = pt_theta
                    row[f'Theta_GF_H{h}'] = gf_theta
                    row[f'Theta_GA_H{h}'] = ga_theta
                
                theta_series_data.append(row)
    
    if theta_series_data:
        theta_df = pd.DataFrame(theta_series_data)
        
        # Save the complete theta series matrix.
        save_display_csv(theta_df, os.path.join(files_dir, f'theta_series_complete_{timestamp}.csv'), index=False)
        print(f"Complete theta series data saved: theta_series_complete_{timestamp}.csv")
        
        # Save descriptive statistics for theta-series columns.
        numeric_cols = [col for col in theta_df.columns if col.startswith('Theta_')]
        if numeric_cols:
            summary_stats = theta_df[numeric_cols].describe()
            save_display_csv(summary_stats, os.path.join(files_dir, f'theta_series_summary_{timestamp}.csv'))
            print(f"Theta series summary statistics saved: theta_series_summary_{timestamp}.csv")
        
        # Save within-method correlations across H_theta positions.
        for method in ['Points', 'GF', 'GA']:
            method_cols = [col for col in theta_df.columns if f'Theta_{method}_H' in col]
            if len(method_cols) > 1:
                corr_matrix = theta_df[method_cols].corr()
                save_display_csv(corr_matrix, os.path.join(files_dir, f'theta_correlation_{method}_{timestamp}.csv'))
                print(f"Theta correlation matrix for {method} saved: theta_correlation_{method}_{timestamp}.csv")
    
    print("Theta series data export completed")

# =============================================================================
# Main Execution
# =============================================================================

def main():
    """
    Execute the full research pipeline from data loading to exported outputs.

    The function is intentionally linear so console logs follow the same order
    as the manuscript workflow: analysis, tables, figures, and supplementary
    season-level exports.
    """
    
    print("Starting complete football analysis pipeline...")
    print(f"Timestamp: {pd.Timestamp.now()}")
    
    try:
        # Run data preparation and season-level analysis.
        df, all_results = run_complete_analysis()
        
        # Generate manuscript tables and figures.
        generate_academic_tables(df, all_results)
        generate_academic_figures(df, all_results)
        generate_theta_evolution_plots(all_results)
        
        # Run season-level theta-core aggregation analysis.
        print("\n" + "="*60)
        print("SEASON-LEVEL θ-CORE AGGREGATION ANALYSIS")
        print("="*60)
        season_theta_analysis = analyze_season_level_theta_cores(all_results)

        # Save season-level theta-core outputs.
        cwd = os.getcwd()
        ts  = pd.Timestamp.now().strftime("%Y%m%d")

        generate_season_theta_analysis_plots(season_theta_analysis, cwd, ts)
        generate_season_theta_tables(season_theta_analysis, cwd, ts)
        save_season_theta_data(season_theta_analysis, cwd, ts)
        
        save_theta_series_data(all_results)
        
        # Console summary for the completed run.
        print("\n" + "="*80)
        print("COMPLETE ANALYSIS FINISHED!")
        print("="*80)
        print(f"Analyzed {len(all_results)} seasons")
        print("Generated 5 academic tables (LaTeX + CSV)")
        print("Generated academic figures, including the R2-RMSE diagnostic plot")
        print("Generated theta evolution plots for temporal analysis")
        print("Exported complete theta series data for all H_θ positions")
        print("Results saved to Table/, Files/, and Plots/ folders")
        print("\nImplemented COMPLETE paper methodology:")
        print("  • H̄_θ(P_m) - θ-core analysis for Points ranking")
        print("  • H̄_θ(GF_m) - θ-core analysis for Goals For ranking") 
        print("  • H̄_θ(GA_m) - θ-core analysis for Goals Against ranking")
        print("  • ε_θ ratios for all three ranking methods")
        print("  • Comprehensive correlation analysis between all rankings")
        print("  • θ evolution plots for fixed H_θ positions over time")
        print("\nFiles are ready for academic paper presentation!")
        
        # Quick statistics for all ranking methods.
        model_counts_pt = pd.Series([r['points']['best_model'] for r in all_results if 'points' in r]).value_counts()
        model_counts_gf = pd.Series([r['goals_for']['best_model'] for r in all_results if 'goals_for' in r]).value_counts()
        model_counts_ga = pd.Series([r['goals_against']['best_model'] for r in all_results if 'goals_against' in r]).value_counts()
        
        mean_r2_pt = np.mean([r['points']['fit_results'][r['points']['best_model']]['r2'] 
                             for r in all_results if 'points' in r])
        mean_r2_gf = np.mean([r['goals_for']['fit_results'][r['goals_for']['best_model']]['r2'] 
                             for r in all_results if 'goals_for' in r])
        mean_r2_ga = np.mean([r['goals_against']['fit_results'][r['goals_against']['best_model']]['r2'] 
                             for r in all_results if 'goals_against' in r])
        
        mean_tau_pt_gf = np.mean([r['correlations']['points_vs_goals_for']['tau'] for r in all_results if 'correlations' in r])
        mean_tau_pt_ga = np.mean([r['correlations']['points_vs_goals_against']['tau'] for r in all_results if 'correlations' in r])
        mean_tau_pt_goal = np.mean([r['correlations']['points_vs_goal_based']['tau'] for r in all_results if 'correlations' in r])
        
        print(f"\nKey Results Summary:")
        print(f"Points Ranking - Best models: {dict(model_counts_pt)} (Mean R²: {mean_r2_pt:.3f})")
        print(f"GF Ranking - Best models: {dict(model_counts_gf)} (Mean R²: {mean_r2_gf:.3f})")
        print(f"GA Ranking - Best models: {dict(model_counts_ga)} (Mean R²: {mean_r2_ga:.3f})")
        print(f"Mean Correlations:")
        print(f"  - Points vs Goals For: τ = {mean_tau_pt_gf:.3f}")
        print(f"  - Points vs Goals Against: τ = {mean_tau_pt_ga:.3f}")
        print(f"  - Points vs Goal-Based: τ = {mean_tau_pt_goal:.3f}")
        
    except Exception as e:
        print(f"Error in analysis pipeline: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
