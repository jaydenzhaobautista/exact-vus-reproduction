from pathlib import Path
import numpy as np,pandas as pd,json
from exact_vus import sparse_vus
from exact_vus.thresholds import geometric_counts
ROOT=Path(__file__).resolve().parent
out=ROOT/'results/grid_comparison.csv'
rows=pd.read_csv(out).to_dict('records') if out.exists() else []
done={(r['file'],r['model']) for r in rows}
for p in sorted((ROOT/'results/cohort').glob('*/*.json')):
 a=json.loads(p.read_text())
 if a['status']!='ok' or (a['file'],a['model']) in done:continue
 y=pd.read_csv(ROOT/'data/TSB-AD-U'/a['file']).dropna().Label.to_numpy(int)
 score=np.load(ROOT/'scores'/a['model']/(Path(a['file']).stem+'.npy'))
 n=len(y);r=sparse_vus(y,score,a['buffer'],sample_counts=[250,1000,4000],rank_schedules={'geometric250':geometric_counts(n, 250)})
 np.testing.assert_allclose(r['vus_pr'],a['exact_pr'],atol=3e-10,rtol=0)
 for method,z in r['sampled'].items():
  error=z['vus_pr']-r['vus_pr'];bound=z['pr_error_bound']
  if abs(error)>bound+1e-10:raise AssertionError((p,method,error,bound))
  rows.append(dict(file=a['file'],model=a['model'],grid=method,pr=z['vus_pr'],exact=r['vus_pr'],error=error,error_bound=bound))
 if len(rows)%200==0:print('model-series',len(rows)//4,flush=True)
pd.DataFrame(rows).to_csv(ROOT/'results/grid_comparison.csv',index=False);print('DONE',len(rows)//4,flush=True)
