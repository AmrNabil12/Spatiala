"""P22 test the real hydration implementation and negative receipt cases."""
import hashlib,json,os,sys,tempfile,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"runpod"))
from verified_blob_receipt import *
def main():
    src=(ROOT/"runpod/global_weights.py").read_text()
    module=types.ModuleType("test_hydration")
    exec(compile(patch_hydration(src),"global_weights.py","exec"),module.__dict__)
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);remote=d/"remote";local=d/"local"
        data=b"verified content"*4096
        sha=hashlib.sha256(data).hexdigest()
        rel=Path("models--microsoft--test")/"blobs"/sha
        p=remote/rel;p.parent.mkdir(parents=True);p.write_bytes(data)
        (remote/"manifest.json").write_text(json.dumps({str(rel):{"bytes":len(data),"sha256":sha}}))
        os.environ["SPATIALA_GLOBAL_HYDRATE_WORKERS"]="2"
        assert module.GlobalWeights(local,remote).hydrate()
        dest=local/rel
        assert has_receipt(dest,len(data),sha)
        alias=d/"snapshot";alias.symlink_to(dest)
        assert has_receipt(alias,len(data),sha)
        assert not has_receipt(dest,len(data),"0"*64)
        assert not has_receipt(dest,len(data)+1,sha)
        assert not has_receipt(p,len(data),sha)
        dest.write_bytes(b"x"*len(data))
        assert not has_receipt(alias,len(data),sha)
        # Warm existing size-matched corruption may not acquire a receipt.
        assert module.GlobalWeights(local,remote).hydrate()
        assert not has_receipt(dest,len(data),sha)
        dest.unlink()
        assert module.GlobalWeights(local,remote).hydrate()
        assert has_receipt(alias,len(data),sha)
        replacement=d/"replacement";replacement.write_bytes(data)
        os.replace(replacement,dest)
        assert not has_receipt(alias,len(data),sha)
        dest.unlink();p.write_bytes(b"y"*len(data))
        try:module.GlobalWeights(local,remote).hydrate()
        except ValueError:pass
        else:raise AssertionError("bad blob accepted")
        assert not dest.exists()
    print("P22 receipt validation passed: fresh, symlink, wrong digest, wrong size, no receipt, modified, warm corrupt, replaced inode, failed hydration",flush=True)
if __name__=="__main__":main()
