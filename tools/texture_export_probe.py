import sys,time,json,statistics,torch,numpy as np
from pathlib import Path
from texture_export_candidate import composite,convert,patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runpod"))
from texture_padding import extend_uv_padding
def main():
    torch.set_num_threads(4);torch.manual_seed(42)
    patch((ROOT/"o-voxel/o_voxel/postprocess.py").read_text())
    layout={"base_color":slice(0,3),"metallic":slice(3,4),"roughness":slice(4,5),"alpha":slice(5,6)}
    with torch.no_grad():
        for size in (32,256,2048):
            x=torch.randn(1,size,size,4);y=torch.randn_like(x);mask=y[...,3:4]>0
            ref=torch.where(mask,y,x);dst=x.clone();out=composite(dst,mask,y)
            assert out is dst and torch.equal(ref,out)
            attrs=torch.randn(size,size,6)*2
            a=tuple(np.clip(attrs[...,layout[k]].cpu().numpy()*255,0,255).astype(np.uint8) for k in layout)
            b=convert(attrs,layout)
            assert all(x.tobytes()==y.tobytes() for x,y in zip(a,b))
            covered=mask[0,:,:,0].numpy()
            extend_uv_padding(covered,*a);extend_uv_padding(covered,*b)
            assert all(x.tobytes()==y.tobytes() for x,y in zip(a,b))
        rows=[]
        for mode in ("stock","reuse","reuse","stock"):
            ts=[]
            for i in range(5):
                dst=x.clone();t=time.perf_counter()
                for j in range(10):
                    dst=torch.where(mask,y,dst) if mode=="stock" else composite(dst,mask,y)
                ts.append(time.perf_counter()-t);del dst
            rows.append((mode,statistics.median(ts)))
    print("P30_TEXTURE "+json.dumps({"sizes":[32,256,2048],"exact":True,"padding_exact":True,"stock_s":statistics.median(v for k,v in rows if k=="stock"),"reuse_s":statistics.median(v for k,v in rows if k=="reuse"),"avoided_allocation_per_chunk":x.numel()*x.element_size(),"device_transfer_cpu_only":True}),flush=True)
if __name__=="__main__":main()
