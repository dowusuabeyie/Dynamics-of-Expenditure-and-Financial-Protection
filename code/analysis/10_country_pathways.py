"""Recreate the observed pathway-transition table in Section 5.

Run from the project root:
    python code/analysis/10_country_pathways.py

All values are read from the matched 94-country observed transition data.
No imputation or simulated observations enter the table.
"""
from pathlib import Path
import pandas as pd

root = (Path(__file__).resolve().parents[2] / 'output' / 'analysis')
source = root / 'data' / 'icp_findex_matched_pathways.csv'
assert source.exists(), source
raw = pd.read_csv(source)
assert raw['country_code'].nunique() == 94
labels = ['A Diversification and saving', 'B Diversification without saving',
          'C Saving without diversification', 'D Neither threshold crossed']
a = pd.Categorical(raw['2011-2017'], categories=labels)
b = pd.Categorical(raw['2017-2021'], categories=labels)
tab = pd.crosstab(a,b,dropna=False)
assert int(tab.values.sum()) == 94
lines = []
for key, row in tab.iterrows():
    lines.append(key[0] + ' & ' + ' & '.join(str(int(v)) for v in row.values)
                 + ' & ' + str(int(row.sum())) + r' \\')
coltot = [int(tab[c].sum()) for c in tab.columns]
tex = r'''\begin{table}[t]
\centering
\caption{Country transitions across the expenditure--saving pathways}
\label{tab:disc-transition}
\small
\begin{tabular}{lrrrrr}
\toprule
& \multicolumn{4}{c}{2017--2021 pathway} & \\
\cmidrule(lr){2-5}
2011--2017 pathway & A & B & C & D & Total \\
\midrule
''' + '\n'.join(lines) + '\n\\midrule\nTotal & ' + ' & '.join(map(str,coltot)) + ' & 94 ' + r'''\\
\bottomrule
\end{tabular}
\vspace{3pt}
\begin{minipage}{.95\linewidth}
\footnotesize\emph{Notes:} A = diversification with formal saving; B = diversification without a comparable increase in saving; C = formal-saving expansion without substantial diversification; D = neither change exceeding its reference threshold. Entries are observed country counts among the same 94 economies. The annualized thresholds are a $0.0025$ increase in Shannon diversity and a $0.75$-percentage-point increase in saving at a financial institution. Country classifications and alternative-threshold results are in the numerical appendix. Source: ICP and Global Findex, authors' calculations.
\end{minipage}
\end{table}
'''
(root / 'results' / 'table_discussion_transition.tex').write_text(tex)
tab.to_csv(root / 'results' / 'observed_pathway_transition_matrix.csv')
print('Observed country transitions:',len(raw))
print(tab)
