from pathlib import Path
import pandas as pd,numpy as np,json
ROOT=Path(__file__).resolve().parent
x=pd.read_csv(ROOT/'results/grid_comparison.csv');out={}
for k,z in x.groupby('grid'):
 sels=[]
 for f,g in z.groupby('file'):
  if len(g)!=4:continue
  best=g.exact.max();pick=g.loc[g.pr.idxmax(),'exact'];sels.append(best-pick)
 out[str(k)]={'n':len(z),'mae':float(abs(z.error).mean()),'max_error':float(abs(z.error).max()),'winner_changes':int((np.array(sels)>1e-10).sum()),'max_regret':float(max(sels)),'mean_bound':float(z.error_bound.mean()),'max_bound_violation':float((abs(z.error)-z.error_bound).max())}
(ROOT/'results/grid_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
