"""Small NumPy-only demonstration; no model download or training."""
import numpy as np
from sparse_vus import sparse_vus
n=100000;y=np.zeros(n,dtype=int);y[200:220]=1
for name,mixed in [('perfect distinct scores',False),('inferior mixed tie',True)]:
 s=np.linspace(-1,-.1,n)
 if mixed:s[200:220]=2;s[50000]=2
 else:s[200:220]=np.linspace(1,2,20)
 r=sparse_vus(y,s,50,sample_counts=[250,1000])
 print(name)
 print('  default250:',r['sampled'][250]['vus_pr'])
 print('  exact:     ',r['vus_pr'])
