"""P40 integrated CPU model regression; native CUDA kernels remain unqualified."""
import os,sys,json,shutil,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runpod"))
import inference_cpu_candidates as cache
from kv_storage_cpu_candidate import patch as cache_patch
exec(compile(cache_patch((ROOT/"tools/inference_cpu_candidates.py").read_text()),"cache","exec"),cache.__dict__)
from inference_runtime_probe import setup,fingerprint
from memory_only import patched_decoder,patched_performance_sampler
from inference_runtime_patch import apply
from terminal_coords_cpu_candidate import patch as terminal_patch
from residual_cpu_candidate import patch as residual_patch
from compact_gather_candidate import patch as gather_patch
from attention_storage_cpu_candidate import patch_attention as repack_patch,patch_metadata
from norm_storage_candidate import patch as rms_patch
from rope_private_candidate import patch as rope_patch
from decoder_activation_candidate import patch as silu_patch
from decoder_norm_chunk_candidate import patch as norm_patch
from normalized_kv_candidate import patch as kv_patch
from fused_pointwise_candidate import patch as pointwise_patch
import decoder_norm_chunk_candidate as chunk_module

BASE_FLAGS=("SPATIALA_C2S_INDEX_REUSE","SPATIALA_SPARSE_BATCH_BROADCAST","SPATIALA_CROSS_KV_CACHE",
 "SPATIALA_FINAL_EULER_ONLY","SPATIALA_TERMINAL_COORDS_ONLY","SPATIALA_REUSE_QKV_STORAGE",
 "SPATIALA_FLASH_METADATA_REUSE","SPATIALA_DEFER_RESIDUAL","SPATIALA_KV_UNIQUE_STORAGE")
NEW_FLAGS=("SPATIALA_RMS_PRIVATE_BUFFER","SPATIALA_C2S_COMPACT_GATHER","SPATIALA_ROPE_PRIVATE_BUFFER",
 "SPATIALA_DECODER_PRIVATE_SILU","SPATIALA_DECODER_CHUNKED_NORM","SPATIALA_NORMALIZED_KV_CACHE",
 "SPATIALA_FUSED_TRANSFORMER_POINTWISE")

def enable(v):
    os.environ.update({k:"1" for k in BASE_FLAGS})
    os.environ.update({k:str(v) for k in NEW_FLAGS})

def fp(x):
    if isinstance(x,(tuple,list)):return [fp(z) for z in x]
    if hasattr(x,"feats"):
        return {"features":fingerprint(x.feats),"coords":fingerprint(x.coords),"shape":list(x.shape),"scale":str(x._scale)}
    return fingerprint(x)

def main():
    torch.set_num_threads(4);torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)/"trellis2";shutil.copytree(ROOT/"trellis2",root)
        def edit(path,*fs):
            p=root/path;s=p.read_text()
            for f in fs:s=f(s)
            compile(s,str(p),"exec");p.write_text(s)
        edit("models/sc_vaes/sparse_unet_vae.py",patched_decoder)
        edit("pipelines/samplers/flow_euler.py",patched_performance_sampler)
        apply(root)
        edit("models/sc_vaes/sparse_unet_vae.py",terminal_patch,residual_patch,silu_patch,norm_patch)
        edit("modules/sparse/spatial/spatial2channel.py",gather_patch)
        edit("modules/sparse/attention/modules.py",repack_patch,rms_patch,kv_patch)
        edit("modules/sparse/attention/full_attn.py",patch_metadata)
        edit("modules/sparse/attention/rope.py",rope_patch)
        edit("modules/sparse/transformer/modulated.py",pointwise_patch)
        setup(root)
        from trellis2.modules.sparse.basic import SparseTensor
        from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
        from trellis2.models.structured_latent_flow import SLatFlowModel
        from trellis2.pipelines.samplers.flow_euler import FlowEulerGuidanceIntervalSampler
        # Exercise the row-chunk path in small complete models. Production
        # threshold remains 65,536 rows; this is a test-only override.
        old=chunk_module.chunked;chunk_calls=[0]
        def forced(norm,x):
            if x.shape[0]>16 and x.dtype in (torch.float16,torch.bfloat16):chunk_calls[0]+=1
            return old(norm,x,rows=16)
        chunk_module.chunked=forced
        os.environ["SPATIALA_CROSS_KV_CACHE_MIB"]="128"
        checks=0
        with torch.no_grad():
            def decoder(pred):
                m=SparseUnetVaeDecoder(out_channels=6,model_channels=[64,32,16],latent_channels=8,
                   num_blocks=[1,1,0],block_type=["SparseConvNeXtBlock3d"]*3,
                   up_block_type=["SparseResBlockC2S3d"]*2,block_args=[{}]*3,
                   pred_subdiv=pred,use_fp16=True).eval()
                for block in m.modules():
                    if type(block).__name__=="SparseConvNeXtBlock3d":block.mlp[2].weight.normal_(0,.01)
                    elif type(block).__name__=="SparseResBlockC2S3d":
                        block.conv2.weight.normal_(0,.01)
                        if pred:block.to_subdiv.bias.copy_(torch.tensor([3.,2.,-3.,-2.,-3.,-2.,-3.,-2.]))
                return m
            shape,tex=decoder(True),decoder(False)
            for batch in (1,2):
                for n in (7,31,67):
                    coords=torch.zeros(batch*n,4,dtype=torch.int32)
                    coords[:,0]=torch.arange(batch).repeat_interleave(n);coords[:,1]=torch.arange(n).repeat(batch)
                    f=torch.randn(batch*n,8);g=torch.randn_like(f)
                    def make(a):return SparseTensor(a.clone(),coords.clone(),torch.Size([batch,8]))
                    results=[]
                    for mode in (0,1):
                        enable(mode)
                        out,subs=shape(make(f),return_subs=True)
                        # Texture decoder uses shape subdivision guidance.
                        material=tex(make(g),guide_subs=subs)
                        u=shape.upsample(make(f),2)
                        results.append(fp((out,subs,material,u)))
                    assert results[0]==results[1],("decoder",batch,n)
                    checks+=1
            flowchecks=0
            for dtype in ("float32","bfloat16"):
                flow=SLatFlowModel(resolution=64,in_channels=8,model_channels=64,cond_channels=32,out_channels=8,
                    num_blocks=4,num_heads=4,mlp_ratio=2,pe_mode="rope",dtype=dtype,share_mod=True,
                    qk_rms_norm=True,qk_rms_norm_cross=True).eval()
                flow.out_layer.weight.normal_(0,.01)
                flow.adaLN_modulation[-1].weight.normal_(0,.01)
                for batch in (1,2):
                    n=11;coords=torch.zeros(batch*n,4,dtype=torch.int32)
                    coords[:,0]=torch.arange(batch).repeat_interleave(n);coords[:,1]=torch.arange(n).repeat(batch)
                    f=torch.randn(batch*n,8);cond=torch.randn(batch,9,32);neg=torch.zeros_like(cond)
                    def make():return SparseTensor(f.clone(),coords.clone(),torch.Size([batch,8]))
                    results=[]
                    for mode in (0,1):
                        enable(mode)
                        with cache.sampling_cache() as stats:
                            direct=[fp(flow(make(),torch.full((batch,),500.),cond)) for _ in range(3)]
                            assert stats["hits"]>0
                        sampler=FlowEulerGuidanceIntervalSampler(.001)
                        out=sampler.sample(flow,make(),cond,neg,steps=4,rescale_t=3.,verbose=False,
                            guidance_strength=3.,guidance_interval=(.6,1.),guidance_rescale=0.,
                            retain_history=False)
                        results.append((direct,fp(out.samples)))
                    assert results[0]==results[1],("flow",dtype,batch)
                    flowchecks+=1
            assert chunk_calls[0]>0
            print("P40_INTEGRATION "+json.dumps({"decoder_cases":checks,"flow_sampler_cases":flowchecks,
                 "forced_chunk_calls":chunk_calls[0],"all_exact":True,"native_gpu_executed":False,
                 "pointwise_cuda_path":"CPU fallback only"}),flush=True)
if __name__=="__main__":main()
