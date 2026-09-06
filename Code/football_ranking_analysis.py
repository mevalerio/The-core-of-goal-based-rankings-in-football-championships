# -*- coding: utf-8 -*-
"""
The core of goals-based rankings in football championships
Implementation of the methodology described in the research paper

Authors: Roy Cerqueti, Marcel Ausloos, Valerio Ficcadenti, Raffaele Mattera
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import curve_fit
from scipy import integrate
from sklearn.metrics import r2_score
import math
import re
import unicodedata
from scipy.stats import kendalltau
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# RANK-SIZE LAW FUNCTIONS (Paper Equations 6, 7, 8)
# =============================================================================

def exponential_law(r, A, alpha):
    """Exponential Law (EL) - Equation (6)"""
    return A * np.exp(-alpha * np.array(r))

def zipf_mandelbrot_law(r, B, beta, gamma):
    """Zipf-Mandelbrot Law (ZML) - Equation (7)"""
    return B / ((np.array(r) + beta) ** gamma)

def universal_law(r, C, psi, zeta, phi, xi, R):
    """Universal Law (UL) - Equation (8)"""
    r = np.array(r)
    numerator = C * (R + 1 - r + psi) ** zeta
    denominator = (R * (r + phi)) ** xi
    return numerator / denominator

# =============================================================================
# THETA-CORE RANK FUNCTIONS (Paper Definition 1)
# =============================================================================

def calculate_theta_core_index(f_values, ranks, theta=0.5):
    """
    Calculate θ-core-rank index H̄_θ based on Definition 1, Equation (5)
    
    Parameters:
    - f_values: fitted curve values
    - ranks: rank positions
    - theta: threshold parameter (0 ≤ θ ≤ 1)
    
    Returns:
    - H_theta: θ-core-rank index
    """
    R = max(ranks)
    total_area = np.trapz(f_values, ranks) - (R-1) * f_values[-1] / 2
    
    # Find H_theta such that the area from 1 to H_theta equals theta * total_area
    target_area = theta * total_area
    
    for i, rank in enumerate(ranks[:-1]):
        partial_area = np.trapz(f_values[:i+2], ranks[:i+2]) - (rank) * f_values[i+1] / 2
        if partial_area >= target_area:
            return rank + 1
    
    return R

def calculate_theta_core_ratio(H_theta, R):
    """Calculate θ-core-rank ratio ε_θ - Equation (6)"""
    return (H_theta - 1) / (R - 1)

# =============================================================================
# DATA PREPROCESSING FUNCTIONS
# =============================================================================

def clean_team_names(df):
    """
    Comprehensive team name cleaning for 'Squadra' variable
    """
    print("Starting team name cleaning...")
    
    # Create a copy to work with
    df = df.copy()
    
    # Step 1: Unicode normalization
    df['Team'] = df['Team'].apply(lambda x: unicodedata.normalize("NFKD", str(x)) if pd.notna(x) else x)
    
    # Step 2: Remove square brackets and content
    df['Team'] = df['Team'].apply(lambda x: re.sub(r"[\[].*?[\]]", "", str(x)) if pd.notna(x) else x)
    
    # Step 3: Strip whitespace
    df['Team'] = df['Team'].apply(lambda x: str(x).strip() if pd.notna(x) else x)
    
    # Step 4: Handle duplicate words in team names (e.g., "Juventus Juventus" -> "Juventus")
    def fix_duplicate_words(team_name):
        if pd.isna(team_name):
            return team_name
        
        words = str(team_name).split()
        if len(words) > 1 and len(set(words)) != len(words):
            # Check if first word is repeated
            if words.count(words[0]) > 1:
                return ' '.join(words[:len(words)//2])
        return team_name
    
    df['Team'] = df['Team'].apply(fix_duplicate_words)
    
    # Step 5: Standardize common name variations
    name_standardization = {
        'AC Milan': 'Milan',
        'A.C. Milan': 'Milan',
        'AC Bologna': 'Bologna',
        'A.C. Bologna': 'Bologna',
        'FC Inter': 'Inter',
        'F.C. Inter': 'Inter',
        'Internazionale': 'Inter',
        'FC Juventus': 'Juventus',
        'F.C. Juventus': 'Juventus',
        'AS Roma': 'Roma',
        'A.S. Roma': 'Roma',
        'SS Lazio': 'Lazio',
        'S.S. Lazio': 'Lazio',
        'AC Fiorentina': 'Fiorentina',
        'A.C. Fiorentina': 'Fiorentina',
        'SSC Napoli': 'Napoli',
        'S.S.C. Napoli': 'Napoli'
    }
    
    df['Team'] = df['Team'].replace(name_standardization)
    
    # Step 6: Remove extra spaces
    df['Team'] = df['Team'].apply(lambda x: re.sub(r'\s+', ' ', str(x)).strip() if pd.notna(x) else x)
    
    print(f"Team name cleaning completed. Unique teams: {df['Team'].nunique()}")
    print(f"Sample cleaned names: {df['Team'].unique()[:10]}")
    
    return df

def load_and_preprocess_data(file_path):
    """
    Load and preprocess the football data
    """
    print("Loading data...")
    df = pd.read_excel(file_path)
    
    print(f"Original data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Clean team names
    df = clean_team_names(df)
    
    # Extract year from Data column
    df['Year'] = df['Data'].apply(lambda x: int(str(x).split('-')[1]) if '-' in str(x) else int(x))
    
    # Handle negative points (penalties)
    penalty_mask = df['Pt'] < 0
    df['Pt_adj'] = df['Pt_adj'].fillna(0)
    df.loc[penalty_mask, 'Pt_adj'] = df.loc[penalty_mask, 'Pt']
    df.loc[penalty_mask, 'Pt'] = 0
    
    # Create alternative point systems
    df['Pt_No_Pen'] = df['Pt'] - df['Pt_adj']  # Points without penalties
    df['Pt_2'] = (df['Win'] * 2) + df['Tie']   # 2-point system
    df['Pt_3'] = (df['Win'] * 3) + df['Tie']   # 3-point system
    
    # Create goal-based indicators (Paper Equation 10)
    df['GD'] = df['GF'] - df['GA']  # Goal difference
    df['GT'] = df['GF'] + df['GA']  # Total goals
    
    print(f"Processed data shape: {df.shape}")
    print(f"Years covered: {df['Year'].min()} - {df['Year'].max()}")
    print(f"Number of seasons: {df['Year'].nunique()}")
    
    return df

# =============================================================================
# RANKING FUNCTIONS
# =============================================================================

def create_goal_based_ranking(df_season, alpha=0.5):
    """
    Create goal-based ranking using Paper Equation (10):
    G_m(k) = α * GF_m(k) - (1-α) * GA_m(k)
    """
    df_temp = df_season.copy()
    df_temp['Goal_Score'] = alpha * df_temp['GF'] - (1 - alpha) * df_temp['GA']
    df_temp = df_temp.sort_values('Goal_Score', ascending=False).reset_index(drop=True)
    df_temp['Goal_Rank'] = range(1, len(df_temp) + 1)
    return df_temp

def fit_rank_size_laws(values, ranks):
    """
    Fit all three rank-size laws and select the best one
    """
    results = {}
    
    # Exponential Law
    try:
        popt_el, _ = curve_fit(exponential_law, ranks, values, 
                               p0=[max(values), 0.1], 
                               bounds=(0, np.inf), maxfev=5000)
        y_pred_el = exponential_law(ranks, *popt_el)
        r2_el = r2_score(values, y_pred_el)
        rmse_el = np.sqrt(np.mean((values - y_pred_el)**2))
        results['EL'] = {'params': popt_el, 'r2': r2_el, 'rmse': rmse_el, 'fitted': y_pred_el}
    except:
        results['EL'] = {'params': None, 'r2': -np.inf, 'rmse': np.inf, 'fitted': None}
    
    # Zipf-Mandelbrot Law
    try:
        popt_zml, _ = curve_fit(zipf_mandelbrot_law, ranks, values,
                                p0=[max(values), 0.5, 1.0],
                                bounds=(0, np.inf), maxfev=5000)
        y_pred_zml = zipf_mandelbrot_law(ranks, *popt_zml)
        r2_zml = r2_score(values, y_pred_zml)
        rmse_zml = np.sqrt(np.mean((values - y_pred_zml)**2))
        results['ZML'] = {'params': popt_zml, 'r2': r2_zml, 'rmse': rmse_zml, 'fitted': y_pred_zml}
    except:
        results['ZML'] = {'params': None, 'r2': -np.inf, 'rmse': np.inf, 'fitted': None}
    
    # Universal Law
    try:
        R = max(ranks)
        popt_ul, _ = curve_fit(lambda r, C, psi, zeta, phi, xi: universal_law(r, C, psi, zeta, phi, xi, R),
                               ranks, values,
                               p0=[max(values), 1.0, 1.0, 1.0, 1.0],
                               bounds=(0, np.inf), maxfev=5000)
        y_pred_ul = universal_law(ranks, *popt_ul, R)
        r2_ul = r2_score(values, y_pred_ul)
        rmse_ul = np.sqrt(np.mean((values - y_pred_ul)**2))
        results['UL'] = {'params': list(popt_ul) + [R], 'r2': r2_ul, 'rmse': rmse_ul, 'fitted': y_pred_ul}
    except:
        results['UL'] = {'params': None, 'r2': -np.inf, 'rmse': np.inf, 'fitted': None}
    
    # Select best model based on R²
    best_model = max(results.keys(), key=lambda k: results[k]['r2'])
    
    return results, best_model

# =============================================================================
# CORE ANALYSIS FUNCTIONS
# =============================================================================

def analyze_season_cores(df_season, theta_values=[0.3, 0.5, 0.7]):
    """
    Analyze θ-cores for a single season across different variables
    """
    results = {}
    
    # Sort by different criteria
    rankings = {
        'Official': df_season.sort_values('Pt', ascending=False),
        'Goals_For': df_season.sort_values('GF', ascending=False), 
        'Goals_Against': df_season.sort_values('GA', ascending=True),  # Lower GA is better
        'Goal_Difference': df_season.sort_values('GD', ascending=False)
    }
    
    for ranking_name, df_ranked in rankings.items():
        df_ranked = df_ranked.reset_index(drop=True)
        ranks = list(range(1, len(df_ranked) + 1))
        
        # Get values based on ranking type
        if ranking_name == 'Official':
            values = df_ranked['Pt'].values
        elif ranking_name == 'Goals_For':
            values = df_ranked['GF'].values
        elif ranking_name == 'Goals_Against':
            values = df_ranked['GA'].values[::-1]  # Reverse for proper ranking
        else:  # Goal_Difference
            values = df_ranked['GD'].values
            
        # Fit rank-size laws
        fit_results, best_model = fit_rank_size_laws(values, ranks)
        
        # Calculate cores for different theta values
        cores = {}
        if fit_results[best_model]['fitted'] is not None:
            for theta in theta_values:
                H_theta = calculate_theta_core_index(fit_results[best_model]['fitted'], ranks, theta)
                epsilon_theta = calculate_theta_core_ratio(H_theta, len(ranks))
                cores[f'theta_{theta}'] = {'H_theta': H_theta, 'epsilon_theta': epsilon_theta}
        
        results[ranking_name] = {
            'fit_results': fit_results,
            'best_model': best_model,
            'cores': cores,
            'teams': df_ranked['Team'].tolist(),
            'values': values
        }
    
    return results

# =============================================================================
# COMPARISON FUNCTIONS
# =============================================================================

def compare_rankings(df_season, alpha=0.5):
    """
    Compare official ranking with goal-based ranking using Kendall's tau
    """
    # Create goal-based ranking
    df_goal = create_goal_based_ranking(df_season, alpha)
    
    # Get official ranking
    df_official = df_season.sort_values('Pt', ascending=False).reset_index(drop=True)
    df_official['Official_Rank'] = range(1, len(df_official) + 1)
    
    # Merge rankings
    merged = df_official[['Team', 'Official_Rank']].merge(
        df_goal[['Team', 'Goal_Rank']], on='Team'
    )
    
    # Calculate Kendall's tau
    tau, p_value = kendalltau(merged['Official_Rank'], merged['Goal_Rank'])
    
    return {
        'kendall_tau': tau,
        'p_value': p_value,
        'ranking_comparison': merged,
        'alpha': alpha
    }

def calculate_ranking_deviations(season_results, theta=0.5):
    """
    Calculate ranking deviations as per Paper Equation (13):
    ε^(α_ε)_θ(m) = ε_θ(G_m) - ε_θ(P_m)
    """
    deviations = {}
    
    if ('Goal_Difference' in season_results and 'Official' in season_results and
        f'theta_{theta}' in season_results['Goal_Difference']['cores'] and
        f'theta_{theta}' in season_results['Official']['cores']):
        
        epsilon_goal = season_results['Goal_Difference']['cores'][f'theta_{theta}']['epsilon_theta']
        epsilon_official = season_results['Official']['cores'][f'theta_{theta}']['epsilon_theta']
        
        deviations[f'theta_{theta}'] = epsilon_goal - epsilon_official
    
    return deviations

# =============================================================================
# MAIN ANALYSIS PIPELINE
# =============================================================================

def main_analysis():
    """
    Main analysis pipeline implementing the paper's methodology
    """
    # Load and preprocess data
    file_path = r"c:\Users\ficcadv2\OneDrive - London South Bank University\Research\Football_big_data\Data\Footballdata_24.xlsx"
    df = load_and_preprocess_data(file_path)
    
    # Initialize results storage
    all_results = {}
    ranking_comparisons = {}
    
    # Analyze each season
    seasons = sorted(df['Year'].unique())
    print(f"\nAnalyzing {len(seasons)} seasons...")
    
    for year in seasons:
        print(f"Processing season {year}...")
        df_season = df[df['Year'] == year].copy()
        
        if len(df_season) < 4:  # Skip seasons with too few teams
            continue
            
        # Core analysis
        season_cores = analyze_season_cores(df_season)
        
        # Ranking comparison
        ranking_comp = compare_rankings(df_season, alpha=0.5)
        
        # Calculate deviations
        deviations = calculate_ranking_deviations(season_cores)
        
        all_results[year] = {
            'cores': season_cores,
            'deviations': deviations,
            'n_teams': len(df_season)
        }
        
        ranking_comparisons[year] = ranking_comp
    
    print(f"Analysis completed for {len(all_results)} seasons.")
    
    return df, all_results, ranking_comparisons

# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def plot_example_season(df, all_results, year=None):
    """
    Create example plot similar to Figure from the paper
    """
    if year is None:
        # Find season with best fit
        best_year = None
        best_r2 = -1
        for y, results in all_results.items():
            if 'Official' in results['cores']:
                official_results = results['cores']['Official']['fit_results']
                best_model = results['cores']['Official']['best_model']
                if official_results[best_model]['r2'] > best_r2:
                    best_r2 = official_results[best_model]['r2']
                    best_year = y
        year = best_year
    
    if year not in all_results:
        print(f"No results for year {year}")
        return
    
    df_season = df[df['Year'] == year].sort_values('Pt', ascending=False).reset_index(drop=True)
    
    # Get analysis results
    official_analysis = all_results[year]['cores']['Official']
    best_model = official_analysis['best_model']
    fitted_values = official_analysis['fit_results'][best_model]['fitted']
    
    # Create plot
    plt.figure(figsize=(12, 8))
    
    ranks = list(range(1, len(df_season) + 1))
    points = df_season['Pt'].values
    
    # Scatter plot of actual data
    plt.plot(ranks, points, 'o', color='black', markersize=8, alpha=0.7, label='Actual Points')
    
    # Fitted curve
    plt.plot(ranks, fitted_values, '--', color='black', linewidth=2, label=f'Fitted {best_model}')
    
    # Core areas (similar to paper's figure)
    if fitted_values is not None and len(fitted_values) >= 4:
        # Low ranks area (top teams)
        plt.fill_between(range(1, 5), fitted_values[:4], alpha=0.3, color='blue', 
                        label=r'$\Gamma_L$ (Top 4 teams)')
        
        # High ranks area (bottom teams)
        if len(fitted_values) >= 4:
            plt.fill_between(range(len(fitted_values)-3, len(fitted_values)+1), 
                           fitted_values[-4:], alpha=0.3, color='red',
                           label=r'$\Gamma_H$ (Bottom 4 teams)')
        
        # Total area
        plt.fill_between(ranks, fitted_values, alpha=0.1, color='green',
                        label='Total Area under curve')
    
    # Annotations
    for i, (rank, team, pts) in enumerate(zip(ranks, df_season['Team'], points)):
        if rank <= 3 or rank >= len(ranks) - 2:  # Annotate top 3 and bottom 3
            plt.annotate(team, (rank, pts), xytext=(5, 5), 
                        textcoords='offset points', fontsize=8)
    
    plt.xlabel('Rank', fontsize=12)
    plt.ylabel(f'Points (Season {year})', fontsize=12)
    plt.title(f'Rank-Size Analysis for Season {year}\nBest Model: {best_model}, R² = {official_analysis["fit_results"][best_model]["r2"]:.3f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'rank_size_example_{year}.png', dpi=300, bbox_inches='tight')
    plt.show()

def summarize_results(all_results, ranking_comparisons):
    """
    Create summary statistics and tables
    """
    print("\n" + "="*60)
    print("SUMMARY OF RESULTS")
    print("="*60)
    
    # Model performance summary
    model_performance = {'EL': [], 'ZML': [], 'UL': []}
    kendall_taus = []
    
    for year, results in all_results.items():
        if 'Official' in results['cores']:
            official = results['cores']['Official']
            best_model = official['best_model']
            r2 = official['fit_results'][best_model]['r2']
            model_performance[best_model].append(r2)
        
        if year in ranking_comparisons:
            kendall_taus.append(ranking_comparisons[year]['kendall_tau'])
    
    print(f"\nMODEL SELECTION FREQUENCY:")
    for model, r2_values in model_performance.items():
        if r2_values:
            print(f"{model}: {len(r2_values)} seasons, mean R² = {np.mean(r2_values):.3f}")
    
    print(f"\nRANKING CORRELATION:")
    print(f"Mean Kendall's τ between official and goal-based rankings: {np.mean(kendall_taus):.3f}")
    print(f"Standard deviation: {np.std(kendall_taus):.3f}")
    
    # Core analysis summary
    print(f"\nCORE ANALYSIS:")
    theta_deviations = []
    for year, results in all_results.items():
        if 'theta_0.5' in results['deviations']:
            theta_deviations.append(results['deviations']['theta_0.5'])
    
    if theta_deviations:
        print(f"Mean θ-core deviation (θ=0.5): {np.mean(theta_deviations):.3f}")
        print(f"Standard deviation: {np.std(theta_deviations):.3f}")

if __name__ == "__main__":
    # Run the complete analysis
    df, all_results, ranking_comparisons = main_analysis()
    
    # Create example visualization
    plot_example_season(df, all_results)
    
    # Summarize results
    summarize_results(all_results, ranking_comparisons)
    
    print("\nAnalysis completed! Check the generated plots and summary statistics.")
