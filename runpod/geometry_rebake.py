"""One explicitly requested frozen-export rebake, no diffusion or queue completion."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch

if __package__:
    from .artifact_store import ArtifactStore,publish_json
    from .device_memory import DeviceMemory
    from .gpu_policy import validate_cuda
    from .geometry_audit import session,digest,host_guard
    from .server import GenerationParams
else:
    from artifact_store import ArtifactStore,publish_json
    from device_memory import DeviceMemory
    from gpu_policy import validate_cuda
    from geometry_audit import session,digest,host_guard
    from server import GenerationParams


def main():
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path,help="new candidate directory under /runpod-volume")
    p.add_argument("--no-remesh",action="store_true")
    p.add_argument("--band",type=float)
    p.add_argument("--project",type=float)
    a=p.parse_args()
    store=ArtifactStore(quota_bytes=int(os.environ["SPATIALA_VOLUME_QUOTA_BYTES"]))
    source=a.checkpoint.resolve()
    destination=a.output.resolve()
    if not source.is_relative_to(store.root) or not destination.is_relative_to(store.root):
        raise ValueError("Both paths must be on the mounted volume")
    meta=json.loads((source/"metadata.json").read_text())
    original=GenerationParams.model_validate(meta["params"])
    requested=original.model_dump()
    if a.no_remesh:requested["remesh"]=False
    if a.band is not None:requested["remesh_band"]=a.band
    if a.project is not None:requested["remesh_project"]=a.project
    params=GenerationParams.model_validate(requested)
    layout={k:slice(*v) for k,v in meta["layout"].items()}
    arrays={}
    for k in ("vertices","faces","coords","attrs"):
        arrays[k]=np.load(source/(k+".npy"),mmap_mode="r",allow_pickle=False)
        if digest(arrays[k])!=meta["hashes"][k]:
            raise ValueError("Frozen checkpoint checksum mismatch: "+k)
    host_guard(sum(v.nbytes for v in arrays.values())*2)
    store.headroom()
    destination.mkdir(parents=True,exist_ok=False)
    os.environ["SPATIALA_GEOMETRY_AUDIT"]="1"
    policy=validate_cuda(torch,params.pipeline_type)
    monitor=DeviceMemory(destination/"device-memory.json",torch.cuda,budget_bytes=policy["budget_bytes"])
    try:
        from o_voxel.postprocess import to_glb
        with monitor,torch.no_grad(),session(destination,{"source":str(source),
                "revision":os.getenv("SPATIALA_REVISION","unknown"),
                "params":params.model_dump(),"gpu":policy},store.headroom) as audit:
            monitor.mark("frozen_inputs")
            audit.capture("C_initial_simplify",arrays["vertices"],arrays["faces"])
            gpu={k:torch.from_numpy(np.array(v,copy=True)).cuda() for k,v in arrays.items()}
            monitor.mark("candidate_export")
            mesh=to_glb(vertices=gpu["vertices"],faces=gpu["faces"],attr_volume=gpu["attrs"],
                coords=gpu["coords"],attr_layout=layout,voxel_size=float(meta["voxel_size"]),
                aabb=[[-.5,-.5,-.5],[.5,.5,.5]],decimation_target=params.decimation_target,
                texture_size=params.texture_size,remesh=params.remesh,remesh_band=params.remesh_band,
                remesh_project=params.remesh_project,verbose=True,
                check_material_support=params.pipeline_type=="1536_cascade")
            mesh.export(str(destination/"review.glb"),extension_webp=params.extension_webp)
            del gpu,mesh
            torch.cuda.empty_cache()
            audit.glb(destination/"review.glb")
        audit.report.update(status="REVIEW_REQUIRED",quality_qualified=False,device_memory=monitor.report)
        audit.save()
    except Exception as error:
        publish_json(destination/"candidate-status.json",{"status":"FAILED","error":str(error)[:2000]})
        raise
    publish_json(destination/"candidate-status.json",{"status":"REVIEW_REQUIRED","quality_qualified":False})
    print("Candidate generated for review only; no completion manifest created.")


if __name__=="__main__":
    main()
