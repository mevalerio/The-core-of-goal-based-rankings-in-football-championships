# -*- coding: utf-8 -*-
"""
Complete Team Name Cleaning and Harmonization Report
Shows all current issues and provides harmonization rules
"""

import pandas as pd
import re
from collections import defaultdict

def analyze_and_clean_team_names():
    """
    Comprehensive analysis and cleaning of team names
    """
    print("="*80)
    print("COMPLETE TEAM NAME CLEANING AND HARMONIZATION ANALYSIS")
    print("="*80)
    
    # Load data
    file_path = r"c:\Users\ficcadv2\OneDrive - London South Bank University\Research\Football_big_data\Data\Footballdata_24.xlsx"
    df = pd.read_excel(file_path)
    df['Year'] = df['Data'].apply(lambda x: int(str(x).split('-')[1]) if '-' in str(x) else int(x))
    
    print(f"Original data: {len(df)} records, {df['Team'].nunique()} unique teams")
    
    # Get all unique teams with their statistics
    team_stats = df.groupby('Team').agg({
        'Year': ['min', 'max', 'count'],
        'Pt': 'mean'
    }).round(2)
    team_stats.columns = ['First_Year', 'Last_Year', 'Records', 'Avg_Points']
    team_stats = team_stats.reset_index().sort_values('Records', ascending=False)
    
    print("\n1. CURRENT TEAM NAMES WITH ISSUES:")
    print("="*50)
    
    issues_found = []
    for i, row in team_stats.iterrows():
        team = row['Team']
        issues = []
        
        # Check for duplicated words
        if '\xa0' in team:
            issues.append('non-breaking_space')
        
        # Check for trailing spaces
        if team != team.strip():
            issues.append('trailing_space')
        
        # Check for reference markers
        if '[' in team and ']' in team:
            issues.append('wiki_reference')
        
        # Check for duplicated words (after cleaning spaces)
        clean_temp = re.sub(r'\xa0', ' ', team).strip()
        words = clean_temp.split()
        if len(words) > 1 and words[0] == words[1]:
            issues.append('duplicated_word')
        
        if issues:
            issues_found.append({
                'Team': team,
                'Issues': issues,
                'Records': row['Records'],
                'Years': f"{row['First_Year']}-{row['Last_Year']}"
            })
            print(f"{team:<35} | Issues: {', '.join(issues)} | {row['Records']} records | {row['First_Year']}-{row['Last_Year']}")
    
    print(f"\nFound {len(issues_found)} teams with issues out of {len(team_stats)} total teams")
    
    # Create comprehensive cleaning rules
    print("\n2. COMPREHENSIVE CLEANING RULES:")
    print("="*50)
    
    cleaning_rules = {}
    
    for row in team_stats.itertuples():
        original_name = row.Team
        cleaned_name = original_name
        
        # Step 1: Remove non-breaking spaces
        cleaned_name = re.sub(r'\xa0', ' ', cleaned_name)
        
        # Step 2: Remove reference markers
        cleaned_name = re.sub(r'\[.*?\]', '', cleaned_name)
        
        # Step 3: Remove extra spaces
        cleaned_name = re.sub(r'\s+', ' ', cleaned_name).strip()
        
        # Step 4: Handle duplicated words
        words = cleaned_name.split()
        if len(words) >= 2 and words[0] == words[1]:
            cleaned_name = words[0]
        elif len(words) >= 3 and words[0] == words[1] == words[2]:
            cleaned_name = words[0]
        
        # If changes were made, add to cleaning rules
        if original_name != cleaned_name:
            cleaning_rules[original_name] = cleaned_name
            print(f"'{original_name}' → '{cleaned_name}'")
    
    print(f"\nCreated {len(cleaning_rules)} cleaning rules")
    
    # Apply cleaning rules
    df_cleaned = df.copy()
    for original, cleaned in cleaning_rules.items():
        df_cleaned.loc[df_cleaned['Team'] == original, 'Team'] = cleaned
    
    print(f"\nAfter cleaning: {df_cleaned['Team'].nunique()} unique teams (reduction: {df['Team'].nunique() - df_cleaned['Team'].nunique()})")
    
    # Now create Italian Squadra harmonization rules
    print("\n3. ITALIAN SQUADRA HARMONIZATION RULES:")
    print("="*50)
    
    # Get unique cleaned teams
    cleaned_teams = sorted(df_cleaned['Team'].unique())
    
    # Comprehensive Italian team harmonization using proper Squadra names
    italian_harmonization = {
        # Milan teams
        'Milan': 'AC Milan',
        'Inter': 'FC Internazionale', 
        'Inter Milan': 'FC Internazionale',
        
        # Major teams using proper Italian names
        'Juventus': 'Juventus FC',
        'Roma': 'AS Roma',
        'Lazio': 'SS Lazio',
        'Napoli': 'SSC Napoli',
        'Fiorentina': 'ACF Fiorentina',
        'Atalanta': 'Atalanta BC',
        'Bologna': 'Bologna FC',
        'Torino': 'Torino FC',
        'Genoa': 'Genoa CFC',
        'Sampdoria': 'UC Sampdoria',
        'Cagliari': 'Cagliari Calcio',
        'Udinese': 'Udinese Calcio',
        
        # Historical teams
        'Palermo': 'US Palermo',
        'Catania': 'US Catania',
        'Bari': 'AS Bari',
        'Lecce': 'US Lecce',
        'Parma': 'Parma Calcio',
        'Brescia': 'Brescia Calcio',
        'Empoli': 'Empoli FC',
        'Chievo': 'AC Chievo Verona',
        'Verona': 'Hellas Verona FC',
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
        
        # Historical teams with duplicated names (now cleaned)
        'Alessandria': 'US Alessandria',
        'Ambrosiana': 'Ambrosiana-Inter',  # Historical name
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
        'Milano': 'AC Milan',  # Alternative name for Milan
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
        'Sampierdarenese': 'UC Sampierdarenese',  # Historical Genoa team
        'Genova': 'Genoa CFC'  # Alternative name
    }
    
    # Apply harmonization
    final_harmonization = {**cleaning_rules, **italian_harmonization}
    
    # Show harmonization rules
    squadra_changes = 0
    for original, canonical in italian_harmonization.items():
        if original in cleaned_teams:
            print(f"'{original}' → '{canonical}' (Italian Squadra name)")
            squadra_changes += 1
    
    print(f"\nCreated {squadra_changes} Italian Squadra harmonization rules")
    
    # Apply final harmonization
    df_final = df_cleaned.copy()
    for original, canonical in italian_harmonization.items():
        df_final.loc[df_final['Team'] == original, 'Team'] = canonical
    
    print(f"\nFinal result: {df_final['Team'].nunique()} unique teams")
    print(f"Total reduction: {df['Team'].nunique()} → {df_final['Team'].nunique()} ({df['Team'].nunique() - df_final['Team'].nunique()} teams harmonized)")
    
    # Show final team list
    print("\n4. FINAL HARMONIZED TEAM LIST:")
    print("="*50)
    
    final_stats = df_final.groupby('Team').agg({
        'Year': ['min', 'max', 'count']
    })
    final_stats.columns = ['First_Year', 'Last_Year', 'Records']
    final_stats = final_stats.reset_index().sort_values('Records', ascending=False)
    
    print("Top teams by number of records:")
    for i, row in final_stats.head(30).iterrows():
        print(f"{row['Team']:<30} | {row['Records']:>3} records | {row['First_Year']}-{row['Last_Year']}")
    
    # Save results
    output_dir = r'c:\Users\ficcadv2\OneDrive - London South Bank University\Research\Football_big_data\Files'
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    
    # Save harmonization rules
    rules_df = pd.DataFrame([
        {'Original_Name': k, 'Canonical_Name': v, 'Type': 'Cleaning' if k in cleaning_rules else 'Squadra'} 
        for k, v in final_harmonization.items()
    ])
    rules_df.to_csv(f'{output_dir}\\complete_harmonization_rules_{timestamp}.csv', index=False)
    
    # Save final dataset
    df_final.to_csv(f'{output_dir}\\final_harmonized_dataset_{timestamp}.csv', index=False)
    
    # Save team statistics
    final_stats.to_csv(f'{output_dir}\\final_team_statistics_{timestamp}.csv', index=False)
    
    print(f"\n5. FILES SAVED:")
    print("="*50)
    print(f"- complete_harmonization_rules_{timestamp}.csv: All harmonization rules")
    print(f"- final_harmonized_dataset_{timestamp}.csv: Complete harmonized dataset")
    print(f"- final_team_statistics_{timestamp}.csv: Team statistics after harmonization")
    
    return df_final, final_harmonization, final_stats

if __name__ == "__main__":
    df_final, rules, stats = analyze_and_clean_team_names()
    
    print(f"\n" + "="*80)
    print("HARMONIZATION COMPLETE!")
    print("="*80)
    print("The dataset is now ready for analysis with properly harmonized Italian Squadra names.")
    print("Check the Files/ folder for detailed reports and the cleaned dataset.")
