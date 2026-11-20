"""Report PR and ROC errors separately, with explicit independent oracles."""
from pathlib import Path
import json,importlib.util,itertools
import numpy as np,pandas as pd
from sparse_vus import sparse_vus
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('upstream',ROOT/'vendor/tsbad_basic_metrics.py');up=importlib.util.module_from_spec(spec);spec.loader.exec_module(up);m=up.basic_metricor()
rng=np.random.default_rng(414199);fixtures=[]
for n in range(2,7):
 for bits in itertools.product([0,1],repeat=n):
  y=np.array(bits)
  if y.min()==y.max():continue
  for kind in ['ascending','descending','constant','tied','random']:
   s={'ascending':np.arange(n,dtype=float),'descending':-np.arange(n,dtype=float),'constant':np.zeros(n),'tied':np.arange(n)%2,'random':rng.normal(size=n)}[kind]
   for B in [0,3,5*n]:
    a=m.RangeAUC_volume_opt(y,s,B,n);b=sparse_vus(y,s,B)
    fixtures.append(dict(n=n,labels=''.join(map(str,bits)),scores=kind,buffer=B,pr_error=abs(b['vus_pr']-a[-1]),roc_error=abs(b['vus_roc']-a[-2])))
real=[]
for i,p in enumerate(sorted((ROOT/'results/cohort').glob('*/*.json'))):
 a=json.loads(p.read_text());y=pd.read_csv(ROOT/'data/TSB-AD-U'/a['file']).dropna().Label.to_numpy(int);s=np.load(ROOT/'scores'/a['model']/(Path(a['file']).stem+'.npy'))
 b=sparse_vus(y,s,a['buffer']);real.append(dict(file=a['file'],model=a['model'],pr_error=abs(b['vus_pr']-a['exact_pr']),roc_error=abs(b['vus_roc']-a['exact_roc'])))
 if i%200==0:print('real',i,flush=True)
summary={}
for name,rows in [('unchanged_reference_all_ranks_fixtures',fixtures),('cached_independent_full_sweep_real',real)]:
 summary[name]=dict(checks=len(rows),max_pr_error=max(x['pr_error'] for x in rows),max_roc_error=max(x['roc_error'] for x in rows))
 assert summary[name]['max_pr_error']<3e-12 and summary[name]['max_roc_error']<3e-12
(ROOT/'results/separate_correctness.json').write_text(json.dumps(dict(summary=summary,fixtures=fixtures,real=real),indent=2));print(summary,flush=True)
