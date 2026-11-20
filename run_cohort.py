"""Frozen public detector cohort; cache scores separately from metric results."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json,time,hashlib,traceback,random
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor,as_completed
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
SOURCE=next((ROOT/'vendor').glob('TSB-AD-*'))
sys.path.insert(0,str(SOURCE))
from TSB_AD import model_wrapper as mw
from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict
from TSB_AD.utils.slidingWindows import find_length_rank
from exact_vus import rank_vus
MODELS=['Sub_PCA','Sub_IForest','Sub_HBOS','LOF']

def process(name):
    threadpool_limits(1)
    path=ROOT/'data/TSB-AD-U'/name
    df=pd.read_csv(path).dropna();data=df.iloc[:,:-1].to_numpy(float);y=df.Label.to_numpy(int)
    buffer=int(find_length_rank(data[:,0].reshape(-1,1),rank=1))
    results=[]
    for model in MODELS:
        out=ROOT/'results/cohort'/model/(Path(name).stem+'.json');out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():
            previous=json.loads(out.read_text())
            if previous['status']=='ok':results.append(previous);continue
        row=dict(file=name,model=model,n=len(y),positives=int(y.sum()),buffer=buffer,data_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        try:
            scorefile=ROOT/'scores'/model/(Path(name).stem+'.npy');scorefile.parent.mkdir(parents=True,exist_ok=True)
            np.random.seed(2024);random.seed(2024)
            start=time.perf_counter()
            if scorefile.exists():score=np.load(scorefile);row['score_cached']=True
            else:
                if model=='LOF' and name=='331_UCR_id_29_Facility_tr_50000_1st_837400.csv':
                    from duplicate_query_lof import enable,disable
                    enable()
                    try:score=mw.run_LOF(data,n_jobs=1,**Optimal_Uni_algo_HP_dict[model])
                    finally:disable()
                    row['execution_note']='Identical nearest-neighbor query reuse; full fitted sample retained.'
                else:score=getattr(mw,'run_'+model)(data,**Optimal_Uni_algo_HP_dict[model])
                np.save(scorefile,score);row['score_cached']=False
            row['detector_seconds']=time.perf_counter()-start
            if score.shape!=y.shape or not np.isfinite(score).all():raise ValueError('Nonfinite/misaligned scores')
            row['score_sha256']=hashlib.sha256(scorefile.read_bytes()).hexdigest()
            start=time.perf_counter();r=rank_vus(y,score,buffer,sample_counts=[250,1000]);row['metric_seconds']=time.perf_counter()-start
            row.update(exact_pr=r['vus_pr'],exact_roc=r['vus_roc'],k250_pr=r['sampled'][250]['vus_pr'],k250_roc=r['sampled'][250]['vus_roc'],k1000_pr=r['sampled'][1000]['vus_pr'],k1000_roc=r['sampled'][1000]['vus_roc'])
            row['status']='ok'
        except Exception as e:row.update(status='failed',error=repr(e),traceback=traceback.format_exc())
        out.write_text(json.dumps(row,indent=2));results.append(row)
    return results

if __name__=='__main__':
    names=pd.read_csv(SOURCE/'Datasets/File_List/TSB-AD-U-Eva.csv').file_name.tolist()
    print('Files',len(names),'models',MODELS,flush=True)
    allrows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(process,n):n for n in names}
        for i,f in enumerate(as_completed(futures),1):
            try:
                rows=f.result();allrows.extend(rows)
                print(i,futures[f],[(r['model'],r['status'],round(r.get('exact_pr',0)-r.get('k250_pr',0),4)) for r in rows],flush=True)
            except Exception as e:print('SERIES_FAILURE',futures[f],repr(e),flush=True)
    pd.DataFrame(allrows).to_csv(ROOT/'results/cohort.csv',index=False)
