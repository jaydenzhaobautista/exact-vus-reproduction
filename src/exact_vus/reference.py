"""Rank sweep for the public VUS definitions, retaining every score threshold.

Exploratory research implementation. The score order is sorted once. For each
buffer size, cumulative core/buffer mass and first-hit segment ranks give the
entire curve. Ties are evaluated only after the complete tied block enters.
An optional threshold count reproduces the upstream rank-sampling schedule.
"""
import numpy as np


from .events import BufferWeights, expanded_segments, segments
from .thresholds import ScoreRanks, uniform_counts


def rank_vus(y,score,max_buffer=0,threshold_count=None,return_curves=False,sample_counts=()):
    y=np.asarray(y);score=np.asarray(score,dtype=np.float64)
    if y.ndim!=1 or y.shape!=score.shape or not np.isfinite(score).all():raise ValueError('Finite equal-length vectors required')
    if not np.isin(y,[0,1]).all() or y.sum()==0 or y.sum()==len(y):raise ValueError('Both binary classes required')
    if not isinstance(max_buffer,(int,np.integer)) or max_buffer<0:raise ValueError('Nonnegative integer buffer required')
    y=y.astype(np.int8)
    n=len(y);P=float(y.sum());seq=segments(y)
    ranks = ScoreRanks(score)
    order = ranks.order
    if threshold_count is None:
        count = ranks.block_ends
    else:
        count = ranks.include_ties(uniform_counts(n, threshold_count))
    sample_counts = tuple(sample_counts)
    if sample_counts and threshold_count is not None:
        raise ValueError("sample_counts requires exact primary sweep")
    sample_idx = {
        k: np.searchsorted(count, ranks.include_ties(uniform_counts(n, k)))
        for k in sample_counts
    }
    sampled={k:dict(pr=[],roc=[]) for k in sample_counts}
    take = count - 1
    core=np.cumsum(y[order],dtype=float)[take]
    position = np.arange(n)
    rank = ranks.positions
    weights = BufferWeights(seq, position, y)
    pr=[];roc=[];curves=[]
    for w in range(max_buffer+1):
        soft = weights.at_width(w)
        extra=np.cumsum((soft-y)[order])[take]
        tp=core+extra;den=P+extra/2
        seg=expanded_segments(seq,n,w//2)
        # Segments do not overlap. Their total scan length is at most n.
        first=np.array([rank[a:b+1].min() for a,b in seg])
        existence=np.cumsum(np.bincount(first,minlength=n))[take]/len(first)
        tpr=np.minimum(tp/den,1)*existence
        fpr=(count-tp)/(n-den)
        precision=tp/count
        t=np.r_[0,tpr,1];f=np.r_[0,fpr,1]
        roc.append(float(np.sum(np.diff(f)*(t[1:]+t[:-1])/2)))
        pr.append(float(np.sum(np.diff(np.r_[0,tpr])*precision)))
        for k,ii in sample_idx.items():
            st=np.r_[0,tpr[ii],1];sf=np.r_[0,fpr[ii],1]
            sampled[k]['pr'].append(float(np.sum(np.diff(st[:-1])*precision[ii])))
            sampled[k]['roc'].append(float(np.sum(np.diff(sf)*(st[1:]+st[:-1])/2)))
        if return_curves:curves.append((t,f,np.r_[1,precision]))
    result=dict(vus_pr=float(np.mean(pr)),vus_roc=float(np.mean(roc)),per_buffer_pr=np.array(pr),per_buffer_roc=np.array(roc))
    result['sampled']={k:dict(vus_pr=float(np.mean(v['pr'])),vus_roc=float(np.mean(v['roc']))) for k,v in sampled.items()}
    if return_curves:result['curves']=curves
    return result
