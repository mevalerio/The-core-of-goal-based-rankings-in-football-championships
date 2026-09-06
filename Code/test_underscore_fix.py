#!/usr/bin/env python3
"""
Test script to verify that our underscore escaping function works correctly
"""

import re

def escape_latex_underscores(latex_string):
    """Helper function to escape underscores in LaTeX table output"""
    # This will replace underscores in column headers with escaped versions
    # Match underscores in table headers (between & symbols and before \\)
    latex_string = re.sub(r'([^\\])_', r'\1\\_', latex_string)
    return latex_string

# Test with sample LaTeX table content like what pandas generates
test_latex = """\\begin{table}
\\caption{Model Performance Summary (First 20 Seasons)}
\\label{tab:model_performance}
\\begin{tabular}{c|c|c|c|c|c|c}
\\toprule
Year & N_Teams & Best_Model & R2 & RMSE & Kendall_Tau & P_Value \\\\
\\midrule
1930 & 18 & UL & 0.949 & 1.802 & 0.752 & 0.000 \\\\
1931 & 18 & UL & 0.976 & 1.618 & 0.922 & 0.000 \\\\
\\bottomrule
\\end{tabular}
\\end{table}"""

print("ORIGINAL:")
print(test_latex)
print("\nAFTER ESCAPING:")
fixed_latex = escape_latex_underscores(test_latex)
print(fixed_latex)
