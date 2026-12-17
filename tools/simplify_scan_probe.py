import argparse,json,hashlib,random
from pathlib import Path
import numpy as np
from simplify_scan_candidate import patch
def scan(flags):
    return np.concatenate((np.zeros(1,np.int32),np.cumsum(flags,dtype=np.int32)))
def stock(v,f,vkeep,fkeep):
    vm=scan(vkeep);vo=v[vm[1:]==vm[:-1]+1]
    fm=scan(fkeep);fo=vm[f[fm[1:]==fm[:-1]+1]]
    return vo,fo
def candidate(v,f,vkeep,fkeep):
    vm,fm=scan(vkeep),scan(fkeep)
    counts=(vm[-1],fm[-1])
    vo=np.empty((counts[0],3),dtype=v.dtype);fo=np.empty((counts[1],3),dtype=f.dtype)
    keep_v=vm[1:]==vm[:-1]+1;keep_f=fm[1:]==fm[:-1]+1
    vo[vm[:-1][keep_v]]=v[keep_v]
    fo[fm[:-1][keep_f]]=vm[f[keep_f]]
    return vo,fo
def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);a=p.parse_args()
    source=(a.source/"src/simplify.cu").read_text();out=patch(source)
    assert out.count("p29_fill_one<<<")==2
    assert source.count("cudaStreamSynchronize(stream)")==out.count("cudaStreamSynchronize(stream)")+1
    assert source[source.index("static __global__ void collapse_edges_kernel"):source.index("static __global__ void compress_vertices_kernel")]==out[out.index("static __global__ void collapse_edges_kernel"):out.index("static __global__ void p29_fill_one")]
    rng=np.random.default_rng(42);cases=0
    for n in (1,17,1024,100000):
        for ratio in (.01,.25,.75,1.):
            for rep in range(4):
                v=rng.normal(size=(n,3)).astype(np.float32);keep=rng.random(n)<ratio;keep[0]=True
                valid=np.flatnonzero(keep);f=rng.choice(valid,size=(n*2,3)).astype(np.int32)
                fk=rng.random(len(f))<ratio
                a,b=stock(v,f,keep,fk);c,d=candidate(v,f,keep,fk)
                assert a.tobytes()==c.tobytes() and b.tobytes()==d.tobytes()
                cases+=1
    print("P29_COMPACTION "+json.dumps({"cases":cases,"exact":True,"source_sha256":hashlib.sha256(source.encode()).hexdigest(),"cuda_compiled":False,"explicit_count_barriers_removed":1,"host_fill_transfers_removed":2}),flush=True)
if __name__=="__main__":main()
