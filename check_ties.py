from pathlib import Path
import json,importlib.util
import numpy as np
from sparse_vus import sparse_vus
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('upstream',ROOT/'vendor/tsbad_basic_metrics.py');up=importlib.util.module_from_spec(spec);spec.loader.exec_module(up);m=up.basic_metricor()
n=100000;y=np.zeros(n,dtype=int);y[200:220]=1;base=np.linspace(-1,-.1,n)
rows=[]
for kind in ['perfect_distinct','perfect_tied','inferior_tied']:
 s=base.copy();s[200:220]=np.linspace(1,2,20) if kind=='perfect_distinct' else 2
 if kind=='inferior_tied':s[50000]=2
 r=sparse_vus(y,s,50,sample_counts=[250]);u=m.RangeAUC_volume_opt(y,s,50,250)[-1]
 np.testing.assert_allclose(u,r['sampled'][250]['vus_pr'],atol=3e-12)
 rows.append(dict(kind=kind,exact=r['vus_pr'],sampled=u))
(ROOT/'results/tie_control.json').write_text(json.dumps(rows,indent=2));print(rows,flush=True)
