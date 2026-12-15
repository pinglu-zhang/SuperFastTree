"""Describe gap boundary reliability on the development alignments only."""
import numpy as np
from run import cases, small, large, here
with (here/'columns.tsv').open('w') as f:
    print('case','msa','sites','coverage','internal_boundaries_per_seq','p10','median','p90','p99','weighted_mean','singleton_share','adjacent_share',sep='\t',file=f)
    for i,name in enumerate(cases[:6]):
        for kind,fn in [('T','true_msa_f90.afa'),('S','sm_none0_gap90.afa')]:
            path=(small if i<2 else large)/name/fn
            rows=[b''.join(r.splitlines()[1:]) for r in path.read_bytes().split(b'>')[1:]]
            n=len(rows)
            allsites=np.frombuffer(b''.join(rows),dtype='S1').reshape(n,-1)
            covered=allsites!=b'-'
            valid=np.maximum.accumulate(covered,axis=1)[:,:-1]&np.maximum.accumulate(covered[:,::-1],axis=1)[:,::-1][:,1:]
            border=(covered[:,1:]^covered[:,:-1])&valid
            match=covered[:,1:]&covered[:,:-1]
            B=border.sum(axis=0)
            M=match.sum(axis=0)
            ratio=B/np.maximum(1,B+M)
            vals=[covered.mean(),B.sum()/n,*np.percentile(ratio,[10,50,90,99]),np.average(ratio,weights=B),
                  (B==1).sum()/B.sum(),(border[:,1:]&border[:,:-1]).sum()*2/B.sum()]
            print(name,kind,covered.shape[1],*(round(float(x),5) for x in vals),sep='\t',file=f,flush=True)
