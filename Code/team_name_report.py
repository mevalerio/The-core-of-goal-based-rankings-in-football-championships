# -*- coding: utf-8 -*-
"""
Team Name Analysis and Squadra Report Generator
Show current team names and harmonization status
"""

import pandas as pd
import numpy as np
import os
from collections import Counter

def analyze_current_team_names():
    """
    Analyze current team names and show harmonization status
    """
    print("="*80)
    print("TEAM NAME ANALYSIS REPORT")
    print("="*80)
    
    # Load data
    print("Loading data...")
    file_path = r"c:\Users\ficcadv2\OneDrive - London South Bank University\Research\Football_big_data\Data\Footballdata_24.xlsx"
    df = pd.read_excel(file_path)
    
    print(f"Loaded {len(df)} records")
    print(f"Columns: {df.columns.tolist()}")
    
    # Extract year
    df['Year'] = df['Data'].apply(lambda x: int(str(x).split('-')[1]) if '-' in str(x) else int(x))
    
    # Basic team name cleaning
    df['Team'] = df['Team'].astype(str).str.strip()
    
    print(f"\nOriginal unique teams: {df['Team'].nunique()}")
    print(f"Years covered: {df['Year'].min()} - {df['Year'].max()}")
    
    # Get team statistics
    team_stats = df.groupby('Team').agg({
        'Year': ['min', 'max', 'nunique', 'count'],
        'Pt': 'mean',
        'GF': 'mean', 
        'GA': 'mean'
    }).round(2)
    
    # Flatten column names
    team_stats.columns = ['First_Year', 'Last_Year', 'Seasons_Played', 'Total_Records', 'Avg_Points', 'Avg_GF', 'Avg_GA']
    team_stats = team_stats.reset_index()
    team_stats = team_stats.sort_values('Seasons_Played', ascending=False)
    
    print(f"\nTOP 20 TEAMS BY SEASONS PLAYED:")
    print("=" * 80)
    for i, row in team_stats.head(20).iterrows():
        print(f"{row['Team']:<25} | {row['Seasons_Played']:>3} seasons | {row['First_Year']}-{row['Last_Year']} | {row['Total_Records']:>3} records")
    
    # Identify potential Italian team variations
    print(f"\nITALIAN TEAM NAME VARIATIONS DETECTED:")
    print("=" * 80)
    
    italian_keywords = ['Milan', 'Inter', 'Juventus', 'Roma', 'Lazio', 'Napoli', 'Fiorentina', 
                       'Bologna', 'Genoa', 'Torino', 'Atalanta', 'Sampdoria', 'Cagliari',
                       'Palermo', 'Catania', 'Bari', 'Lecce', 'Verona', 'Chievo', 'Udinese',
                       'Brescia', 'Parma', 'Empoli', 'Spezia', 'Sassuolo', 'Venezia']
    
    italian_teams = []
    for keyword in italian_keywords:
        matches = team_stats[team_stats['Team'].str.contains(keyword, case=False, na=False)]
        if len(matches) > 0:
            print(f"\n{keyword.upper()} variations:")
            for _, match in matches.iterrows():
                italian_teams.append(match['Team'])
                print(f"  • {match['Team']:<30} ({match['Seasons_Played']} seasons, {match['First_Year']}-{match['Last_Year']})")
    
    # Check for prefix/suffix variations
    print(f"\nTEAMS WITH COMMON PREFIXES/SUFFIXES:")
    print("=" * 80)
    
    prefixes = ['AC ', 'A.C. ', 'AS ', 'A.S. ', 'US ', 'U.S. ', 'FC ', 'F.C. ', 'SS ', 'S.S. ', 'SSC ', 'S.S.C.']
    suffixes = [' Calcio', ' FC', ' F.C.', ' Football Club']
    
    prefix_teams = {}
    for prefix in prefixes:
        matches = team_stats[team_stats['Team'].str.startswith(prefix, na=False)]
        if len(matches) > 0:
            prefix_teams[prefix] = matches['Team'].tolist()
    
    for prefix, teams in prefix_teams.items():
        if teams:
            print(f"\n{prefix.strip()} prefix:")
            for team in teams:
                print(f"  • {team}")
    
    suffix_teams = {}
    for suffix in suffixes:
        matches = team_stats[team_stats['Team'].str.endswith(suffix, na=False)]
        if len(matches) > 0:
            suffix_teams[suffix] = matches['Team'].tolist()
    
    for suffix, teams in suffix_teams.items():
        if teams:
            print(f"\n'{suffix}' suffix:")
            for team in teams:
                print(f"  • {team}")
    
    # Teams that appear in few seasons (potential name changes)
    print(f"\nTEAMS WITH FEW SEASONS (POTENTIAL NAME CHANGES):")
    print("=" * 80)
    few_seasons = team_stats[team_stats['Seasons_Played'] <= 3].sort_values('Seasons_Played')
    
    for _, row in few_seasons.iterrows():
        print(f"{row['Team']:<30} | {row['Seasons_Played']} season(s) | {row['First_Year']}-{row['Last_Year']}")
    
    # Save detailed report
    output_dir = r'c:\Users\ficcadv2\OneDrive - London South Bank University\Research\Football_big_data\Files'
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    
    # Save team statistics
    team_stats.to_csv(f'{output_dir}\\team_name_analysis_{timestamp}.csv', index=False)
    
    # Create harmonization suggestions
    suggestions = []
    
    # Major teams harmonization suggestions
    major_teams_mapping = {
        'AC Milan': ['Milan', 'A.C. Milan', 'AC Milano', 'Milano'],
        'FC Internazionale': ['Inter', 'FC Inter', 'F.C. Inter', 'Internazionale', 'Inter Milano'],
        'Juventus FC': ['Juventus', 'FC Juventus', 'F.C. Juventus'],
        'AS Roma': ['Roma', 'A.S. Roma'],
        'SS Lazio': ['Lazio', 'S.S. Lazio'],
        'SSC Napoli': ['Napoli', 'S.S.C. Napoli', 'AC Napoli', 'US Napoli'],
        'ACF Fiorentina': ['Fiorentina', 'AC Fiorentina', 'A.C. Fiorentina']
    }
    
    print(f"\nHARMONIZATION SUGGESTIONS:")
    print("=" * 80)
    
    for canonical, variants in major_teams_mapping.items():
        found_variants = []
        for variant in variants:
            if variant in team_stats['Team'].values:
                found_variants.append(variant)
        
        if found_variants:
            print(f"\n{canonical}:")
            for variant in found_variants:
                team_info = team_stats[team_stats['Team'] == variant].iloc[0]
                print(f"  • {variant:<25} → {canonical} ({team_info['Seasons_Played']} seasons)")
                suggestions.append({
                    'Original_Name': variant,
                    'Suggested_Canonical': canonical,
                    'Seasons_Played': team_info['Seasons_Played'],
                    'Years_Range': f"{team_info['First_Year']}-{team_info['Last_Year']}"
                })
    
    # Save suggestions
    if suggestions:
        suggestions_df = pd.DataFrame(suggestions)
        suggestions_df.to_csv(f'{output_dir}\\harmonization_suggestions_{timestamp}.csv', index=False)
        print(f"\nHarmonization suggestions saved: Files/harmonization_suggestions_{timestamp}.csv")
    
    print(f"\nFull team analysis saved: Files/team_name_analysis_{timestamp}.csv")
    
    # Summary statistics
    print(f"\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"Total unique team names: {len(team_stats)}")
    print(f"Teams with 10+ seasons: {len(team_stats[team_stats['Seasons_Played'] >= 10])}")
    print(f"Teams with 5-9 seasons: {len(team_stats[(team_stats['Seasons_Played'] >= 5) & (team_stats['Seasons_Played'] < 10)])}")
    print(f"Teams with 1-4 seasons: {len(team_stats[team_stats['Seasons_Played'] < 5])}")
    print(f"Potential Italian teams identified: {len(set(italian_teams))}")
    print(f"Teams with prefixes: {sum(len(teams) for teams in prefix_teams.values())}")
    print(f"Teams with suffixes: {sum(len(teams) for teams in suffix_teams.values())}")
    
    return team_stats, suggestions

def show_alphabetical_team_list():
    """
    Show all teams in alphabetical order for easy review
    """
    print("\n" + "="*80)
    print("COMPLETE ALPHABETICAL TEAM LIST")
    print("="*80)
    
    # Load data
    file_path = r"c:\Users\ficcadv2\OneDrive - London South Bank University\Research\Football_big_data\Data\Footballdata_24.xlsx"
    df = pd.read_excel(file_path)
    
    # Clean and sort teams
    df['Team'] = df['Team'].astype(str).str.strip()
    unique_teams = sorted(df['Team'].unique())
    
    print(f"Total unique teams: {len(unique_teams)}")
    print("\nComplete list:")
    print("-" * 50)
    
    for i, team in enumerate(unique_teams, 1):
        print(f"{i:3d}. {team}")
    
    return unique_teams

if __name__ == "__main__":
    # Run analysis
    team_stats, suggestions = analyze_current_team_names()
    
    # Show complete alphabetical list
    all_teams = show_alphabetical_team_list()
    
    print(f"\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print("Check the Files/ folder for detailed CSV reports:")
    print("- team_name_analysis_[timestamp].csv: Complete team statistics")
    print("- harmonization_suggestions_[timestamp].csv: Suggested name harmonizations")
