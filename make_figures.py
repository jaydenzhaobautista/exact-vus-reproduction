from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parent;E=ROOT;D=ROOT/'output/figures'
D.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.labelsize':10,'legend.fontsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
f,a=plt.subplots(figsize=(3.35,2.15),layout='constrained');n=np.array([1000,10000,100000]);v=[.9928571428571429,.5134146341463415,.0972636815920398]
a.plot(n,[1,1,1],'-o',color='#236480',label='Every distinct score');a.plot(n,v,'--s',color='#ba4b2c',label='Uniform 250 ranks');a.set_xscale('log');a.set_xticks(n,['1,000','10,000','100,000']);a.set_ylim(0,1.08);a.set_xlabel('Series length after appending normals');a.set_ylabel('VUS-PR');a.legend(loc='lower left',frameon=False);a.grid(axis='y',alpha=.2);f.savefig(D/'failure.pdf');f.savefig(D/'failure.png',dpi=180);plt.close(f)
d=pd.read_csv(E/'results/cohort_completed.csv');f,a=plt.subplots(figsize=(3.35,2.7),layout='constrained');a.plot([0,1],[0,1],color='#777777',lw=.8);a.scatter(d.exact_pr,d.k250_pr,s=9,alpha=.32,color='#236480',edgecolors='none',rasterized=False);case=d[(d.file.str.startswith('260_'))&(d.model=='Sub_PCA')].iloc[0];a.scatter([case.exact_pr],[case.k250_pr],s=30,color='#ba4b2c',zorder=4);a.annotate('IOPS / Sub-PCA',(case.exact_pr,case.k250_pr),xytext=(.34,.13),arrowprops={'arrowstyle':'-','color':'#ba4b2c'},fontsize=9);a.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel='Exact VUS-PR',ylabel='Uniform-250 VUS-PR');a.set_aspect('equal');f.savefig(D/'errors.pdf');f.savefig(D/'errors.png',dpi=180);plt.close(f)
