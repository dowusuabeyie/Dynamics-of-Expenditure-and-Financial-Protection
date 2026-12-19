"""Compare replication estimates with reference tables."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
reference = ROOT / 'output/tables'
results = ROOT / 'output/analysis/results'
output = ROOT / 'output/checks'
output.mkdir(parents=True,exist_ok=True)
rows = []
for f in sorted(reference.glob('*.csv')):
    a = pd.read_csv(f)
    if not (results/f.name).exists():
        rows.append((f.name,'not reproduced',len(a),np.nan)); continue
    b = pd.read_csv(results/f.name)
    status, maximum = 'matched', 0.
    if list(a.columns)!=list(b.columns) or len(a)!=len(b):
        status, maximum = 'shape/columns differ', np.nan
    else:
        for c in a:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                x,y=a[c].to_numpy(float),b[c].to_numpy(float)
                finite=np.isfinite(x)&np.isfinite(y)
                if finite.any(): maximum=max(maximum,float(np.abs(x[finite]-y[finite]).max()))
                if not np.allclose(x,y,atol=1e-7,rtol=1e-7,equal_nan=True): status='values/order differ'
            elif not a[c].fillna('').astype(str).equals(b[c].fillna('').astype(str)):
                status='values/order differ'
    rows.append((f.name,status,len(a),maximum))
report=pd.DataFrame(rows,columns=['file','status','rows','max_abs_numeric_difference'])
report.to_csv(output/'reference_table_comparison.csv',index=False)
print(report.status.value_counts().to_string())
