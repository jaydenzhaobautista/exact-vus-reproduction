from pathlib import Path
import json
import numpy as np
from exact_vus import rank_vus
from sparse_vus import sparse_vus
rng=np.random.default_rng(987123);rows=[]
for n in [10,19,101,1000]:
 for rate in [.01,.2,.8]:
  for tied in [False,True]:
   for w in [0,1,2,13,50]:
    y=(rng.random(n)<rate).astype(int);y[:2]=[0,1];s=rng.normal(size=n)
    if tied:s=np.round(s)
    a=rank_vus(y,s,w,sample_counts=[17,250]);b=sparse_vus(y,s,w,sample_counts=[17,250])
    for key in ['vus_pr','vus_roc']:
     np.testing.assert_allclose(a[key],b[key],atol=3e-12,rtol=0)
     for k in [17,250]:np.testing.assert_allclose(a['sampled'][k][key],b['sampled'][k][key],atol=3e-12,rtol=0)
    rows.append(dict(n=n,rate=rate,tied=tied,buffer=w,passed=True))
(Path(__file__).resolve().parent/'results/sparse_verification.json').write_text(json.dumps(rows,indent=2));print('Passed',len(rows),flush=True)
