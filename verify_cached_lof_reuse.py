import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(next((ROOT/'vendor').glob('TSB-AD-*'))))
from TSB_AD.model_wrapper import run_LOF
from duplicate_query_lof import enable
from threadpoolctl import threadpool_limits
threadpool_limits(1);enable();rows=[];skipped=0
for p in sorted((ROOT/'results/cohort/LOF').glob('*.json')):
 a=json.loads(p.read_text())
 if a['status']!='ok':continue
 d=pd.read_csv(ROOT/'data/TSB-AD-U'/a['file']).dropna();x=d.iloc[:,:-1].to_numpy(float)
 if len(np.unique(x,axis=0))>len(x)//2:skipped+=1;continue
 s=run_LOF(x,n_neighbors=50,n_jobs=1);old=np.load(ROOT/'scores/LOF'/(Path(a['file']).stem+'.npy'))
 np.testing.assert_allclose(s,old,atol=1e-12,rtol=1e-12)
 rows.append(dict(file=a['file'],n=len(x),bitwise_equal=bool(np.array_equal(s,old)),max_absolute_error=float(abs(s-old).max())))
 print('checked',len(rows),a['file'],flush=True)
(ROOT/'results/lof_reuse_cached_verification.json').write_text(json.dumps(dict(checked=rows,skipped_identity_path=skipped),indent=2));print('DONE',len(rows),'skipped identity',skipped,flush=True)
