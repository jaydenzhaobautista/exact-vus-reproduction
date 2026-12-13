"""Exact VUS via score levels carrying positive mass.

Normal-only score levels have constant recall and contribute zero PR area.
Their ROC area is integrated as a rectangle, retaining the predecessor of each
positive-mass score level for the same trapezoidal rule as the reference.
"""
import numpy as np
from .reference import segments, expanded_segments

def sparse_vus(y,score,max_buffer=0,sample_counts=(),rank_schedules=None):
    """Integrate at recall-changing levels and optionally evaluate sampled ranks."""
    return _sweep(y, score, max_buffer, sample_counts, rank_schedules, per_width=False)


def buffer_areas(y, score, max_buffer, sample_counts=()):
    """Return PR areas at each width for the fixed-buffer sensitivity study."""
    return _sweep(y, score, max_buffer, sample_counts, None, per_width=True)


def _sweep(y, score, max_buffer, sample_counts, rank_schedules, *, per_width):
    y=np.asarray(y);score=np.asarray(score,dtype=float)
    if y.ndim!=1 or y.shape!=score.shape or not np.isfinite(score).all() or not np.isin(y,[0,1]).all():raise ValueError('Finite aligned scores and binary labels required')
    n=len(y);P=float(y.sum())
    if not 0<P<n or not isinstance(max_buffer,(int,np.integer)) or max_buffer<0:raise ValueError('Both classes and nonnegative integer buffer required')
    for k in sample_counts:
        if not isinstance(k,(int,np.integer)) or k<1:raise ValueError('Positive integer threshold count required')
    seq=segments(y);order=np.argsort(-score,kind='stable');ss=score[order]
    rank=np.empty(n,dtype=int);rank[order]=np.arange(n)
    ge=np.r_[np.flatnonzero(np.diff(ss)!=0),n-1]
    gs=np.r_[0,ge[:-1]+1]
    groups=np.repeat(np.arange(len(ge)),ge-gs+1)
    support=expanded_segments(seq,n,max_buffer//2)
    mask=np.zeros(n,dtype=bool)
    for a,b in support:mask[a:b+1]=True
    pos=order[mask[order]];iscore=y[pos].astype(float)
    support_rank=np.full(n,-1,dtype=int);support_rank[pos]=np.arange(len(pos))
    ends_cum=np.r_[0,np.cumsum(np.bincount(seq[:,1],minlength=n))]
    starts_cum=np.r_[0,np.cumsum(np.bincount(seq[:,0],minlength=n))]
    # Nearest original event endpoints; only evaluated outside the core labels.
    il=np.searchsorted(seq[:,1],pos,side='left')-1
    ir=np.searchsorted(seq[:,0],pos,side='right')
    dl=np.where(il>=0,pos-seq[np.maximum(il,0),1],np.inf)
    dr=np.where(ir<len(seq),seq[np.minimum(ir,len(seq)-1),0]-pos,np.inf)
    gpos=groups[rank[pos]]
    samples={k:np.searchsorted(-ss,-ss[np.linspace(0,n-1,k).astype(int)],side='right') for k in sample_counts}
    for key,counts in (rank_schedules or {}).items():
        c=np.asarray(counts)
        if c.ndim!=1 or not len(c) or not np.isfinite(c).all() or np.any(c!=np.floor(c)) or np.any(c<1) or np.any(c>n) or np.any(np.diff(c)<0) or c[-1]!=n:raise ValueError('Schedules require sorted 1-based counts ending at n')
        samples[key]=np.searchsorted(-ss,-ss[c.astype(int)-1],side='right')
    out={k:dict(pr=[],roc=[],bound=[]) for k in samples};prs=[];rocs=[]
    for w in range(max_buffer+1):
        r=w//2
        if r==0:soft=iscore.copy()
        else:
            cnt=(ends_cum[pos]-ends_cum[np.maximum(pos-r,0)]+starts_cum[np.minimum(pos+r+1,n)]-starts_cum[pos+1])
            soft=np.sqrt(np.maximum(0,1-np.minimum(dl,dr)/w))*(np.minimum(dl,dr)<=r)
            soft[(cnt>=2)|(iscore==1)]=1
        active=soft>0;ap=pos[active];ag=gpos[active];aw=soft[active];ac=iscore[active]
        last=np.r_[np.flatnonzero(np.diff(ag)!=0),len(ag)-1]
        gid=ag[last];count=ge[gid]+1;before=gs[gid]
        tp=np.cumsum(aw)[last];extra=np.cumsum(aw-ac)[last];den=P+extra/2
        seg=expanded_segments(seq,n,r)
        first=np.array([support_rank[a:b+1].min() for a,b in seg])
        exist=np.cumsum(np.bincount(first,minlength=len(pos)))[np.flatnonzero(active)[last]]/len(first)
        tpr=np.minimum(tp/den,1)*exist;fpr=(count-tp)/(n-den);prec=tp/count
        prs.append(float(np.sum(np.diff(np.r_[0,tpr])*prec)))
        prev_t=np.r_[0,tpr[:-1]];prev_f=np.r_[0,fpr[:-1]]
        prev_tp=np.r_[0,tp[:-1]];prev_den=np.r_[P,den[:-1]]
        before_f=(before-prev_tp)/(n-prev_den)
        area=np.sum(prev_t*(before_f-prev_f)+(prev_t+tpr)/2*(fpr-before_f))
        rocs.append(float(area+1-fpr[-1]))
        for k,sc in samples.items():
            ix=np.searchsorted(count,sc,side='right')
            st=np.r_[0,tpr][ix];sp=np.r_[0,tp][ix]/sc;sd=np.r_[P,den][ix]
            sf=(sc-np.r_[0,tp][ix])/(n-sd)
            delta=np.diff(np.r_[0,st])
            out[k]['pr'].append(float(np.sum(delta*sp)))
            out[k]['bound'].append(float(np.sum(delta*np.maximum(0,sc-np.r_[0,sc[:-1]]-1)/sc)+max(0,1-st[-1])))
            tt=np.r_[0,st,1];ff=np.r_[0,sf,1]
            out[k]['roc'].append(float(np.sum(np.diff(ff)*(tt[1:]+tt[:-1])/2)))
    if per_width:
        return {"per_buffer_pr": prs, "per_buffer_sampled": {k: v["pr"] for k, v in out.items()}}
    return dict(vus_pr=float(np.mean(prs)),vus_roc=float(np.mean(rocs)),sampled={k:dict(vus_pr=float(np.mean(v['pr'])),vus_roc=float(np.mean(v['roc'])),pr_error_bound=float(np.mean(v['bound']))) for k,v in out.items()},support_points=int(mask.sum()))
