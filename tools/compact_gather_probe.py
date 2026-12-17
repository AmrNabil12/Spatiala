import os,sys,time,json,statistics,tempfile,shutil,torch
from pathlib import Path
from inference_cpu_candidates import subdivision_plan,subdivision_pair,_PAIR
from inference_runtime_probe import setup,fingerprint
from inference_runtime_patch import patch_spatial
from compact_gather_candidate import patch,gather
ROOT=Path(__file__).resolve().parents[1]
def main():
    torch.set_num_threads(4);torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"trellis2";shutil.copytree(ROOT/"trellis2",root)
        p=root/"modules/sparse/spatial/spatial2channel.py";p.write_text(patch(patch_spatial(p.read_text())))
        setup(root)
        from trellis2.modules.sparse.basic import SparseTensor
        from trellis2.modules.sparse.spatial.spatial2channel import SparseChannel2Spatial
        count=0
        with torch.no_grad():
            for n in (1,17,1024):
                for dtype in (torch.float32,torch.float16,torch.bfloat16):
                    for occupancy in (0.,.25,1.):
                        for cached in (False,True):
                            coords=torch.zeros(n,4,dtype=torch.int32);coords[:,1]=torch.arange(n)
                            mask=torch.rand(n,8)<occupancy
                            if not mask.any():mask[0,0]=True
                            x=SparseTensor(torch.randn(n,64,dtype=dtype),coords,torch.Size([1,64]))
                            y=SparseTensor(torch.randn(n,128,dtype=dtype),coords,torch.Size([1,128]))
                            sub=x.replace(mask)
                            if cached:
                                plan=subdivision_plan(coords,mask,2)
                                x.register_spatial_cache("channel2spatial_2",plan)
                                y.register_spatial_cache("channel2spatial_2",plan)
                            layer=SparseChannel2Spatial(2).eval()
                            os.environ.update(SPATIALA_C2S_INDEX_REUSE="1",SPATIALA_C2S_COMPACT_GATHER="0")
                            with subdivision_pair():a,b=layer(x,sub),layer(y,sub)
                            os.environ["SPATIALA_C2S_COMPACT_GATHER"]="1"
                            with subdivision_pair():
                                c,e=layer(x,sub),layer(y,sub)
                                entries=sum(k[0]=="p28_linear" for k in _PAIR.get() if isinstance(k,tuple))
                                assert entries==int(not cached),entries
                            for q,r in ((a,c),(b,e)):
                                assert fingerprint(q.feats)==fingerprint(r.feats)
                                assert fingerprint(q.coords)==fingerprint(r.coords)
                                assert q._scale==r._scale and q._shape==r._shape
                            count+=1
            print("P28_EXACT "+json.dumps({"cases":count,"exact":True}),flush=True)
            for n in (100000,500000):
                idx=torch.arange(n).repeat_interleave(4);subidx=torch.tensor([0,2,4,7]).repeat(n)
                a=torch.randn(n*8,8,dtype=torch.float16);b=torch.randn(n*8,16,dtype=torch.float16)
                def stock():return a[idx*8+subidx],b[idx*8+subidx]
                def cand():
                    with subdivision_pair():return gather(a,idx,subidx,8),gather(b,idx,subidx,8)
                ref=stock();out=cand();assert all(torch.equal(x,y) for x,y in zip(ref,out));del ref,out
                rows=[]
                for mode in ("stock","candidate","candidate","stock"):
                    fn=stock if mode=="stock" else cand;ts=[]
                    for i in range(4):
                        t=time.perf_counter();v=fn();ts.append(time.perf_counter()-t);del v
                    rows.append((mode,statistics.median(ts)))
                print("P28_GATHER "+json.dumps({"parents":n,"children":len(idx),"stock_s":statistics.median(v for k,v in rows if k=="stock"),"candidate_s":statistics.median(v for k,v in rows if k=="candidate"),"index_bytes":len(idx)*4}),flush=True)
if __name__=="__main__":main()
