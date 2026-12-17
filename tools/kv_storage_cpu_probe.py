import os,sys,time,json,types,torch
from pathlib import Path
from kv_storage_cpu_candidate import patch
ROOT=Path(__file__).resolve().parents[1]
def main():
    source=(ROOT/"tools/inference_cpu_candidates.py").read_text()
    m=types.ModuleType("tested_cache");exec(compile(patch(source),"inference_cpu_candidates.py","exec"),m.__dict__)
    torch.manual_seed(42);torch.set_num_threads(4)
    layers=[torch.nn.Linear(256,512).eval() for i in range(30)]
    cond=[torch.randn(1,257,256),torch.randn(1,257,256)]
    budget=8*1024**2
    with torch.no_grad():
        refs=[[layer(x) for x in cond] for layer in layers]
        rows=[]
        for mode in ("stock","unique","unique","stock"):
            os.environ["SPATIALA_KV_UNIQUE_STORAGE"]=str(int(mode=="unique"))
            t=time.perf_counter()
            with m.sampling_cache(budget) as stats:
                for step in range(12):
                    for i,layer in enumerate(layers):
                        for j,x in enumerate(cond):
                            y=m.projected_condition(layer,x)
                            assert torch.equal(y,refs[i][j])
                assert stats["bytes"]<=budget
                # Independently audit all retained storage bytes.
                storage={}
                for ins,res in stats["entries"].values():
                    for v in (res,)+tuple(ins):
                        if type(v) is torch.Tensor:
                            s=v.untyped_storage();storage[(str(v.device),s._cdata)]=s.nbytes()
                actual=sum(storage.values())
                assert actual<=budget and stats["bytes"]>=actual
                row={"mode":mode,"hits":stats["hits"],"misses":stats["misses"],"accounted":stats["bytes"],"actual":actual,"seconds":time.perf_counter()-t}
                if mode=="unique":assert actual==stats["bytes"]
                rows.append(row)
            assert not stats["entries"]
        assert rows[1]["hits"]>rows[0]["hits"]
        os.environ["SPATIALA_KV_UNIQUE_STORAGE"]="1"
        # Check views with much larger underlying storage and invalidation by version.
        with m.sampling_cache(1024) as stats:
            large=torch.zeros(4096)
            v=large[:4]
            a=m.memo(stats,("view",),(v,),lambda:torch.ones(1))
            assert not stats["entries"]
        with m.sampling_cache(budget) as stats:
            layer=layers[0];x=cond[0].clone()
            a=m.projected_condition(layer,x);x.add_(1)
            b=m.projected_condition(layer,x)
            assert torch.equal(b,layer(x)) and not torch.equal(a,b)
    print("P26_CACHE "+json.dumps(rows),flush=True)
if __name__=="__main__":main()
