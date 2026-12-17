"""P31 bounded subprocess copy watchdog; private attempt files and full SHA-256."""
import hashlib,json,os,selectors,subprocess,sys,tempfile,time
from pathlib import Path
import logging
LOG=logging.getLogger(__name__)
class TransferTimeout(TimeoutError):pass

def child(src,dst):
    h=hashlib.sha256();n=0;buf=bytearray(4*1024**2);view=memoryview(buf)
    with open(src,"rb") as inp,open(dst,"wb") as out:
        while True:
            k=inp.readinto(buf)
            if not k:break
            block=view[:k];out.write(block);h.update(block);n+=k
            print(json.dumps({"progress":n}),flush=True)
    print(json.dumps({"result":{"bytes":n,"sha256":h.hexdigest()}}),flush=True)

def attempt(cmd,expected,idle,deadline,min_rate=0,grace=15):
    # Binary pipe + os.read, not buffered readline: a partial line must never
    # block the watchdog. Bound total attempt time as well as no-progress time.
    proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    start=last=time.monotonic();last_bytes=0;buf=b"";result=None
    with selectors.DefaultSelector() as sel:
        sel.register(proc.stdout,selectors.EVENT_READ)
        try:
            while True:
                now=time.monotonic()
                if now-last>=idle or now-start>=deadline:
                    raise TransferTimeout("no transfer progress or attempt deadline")
                if min_rate and now-start>=grace and last_bytes<min_rate*(now-start):
                    raise TransferTimeout("transfer below minimum average rate")
                events=sel.select(min(.25,max(0,idle-(now-last)),max(0,deadline-(now-start))))
                if not events:continue
                part=os.read(proc.stdout.fileno(),65536)
                if not part:break
                buf+=part
                if len(buf)>1048576:raise ValueError("invalid transfer protocol")
                while b"\n" in buf:
                    line,buf=buf.split(b"\n",1)
                    m=json.loads(line)
                    if "progress" in m:
                        n=m["progress"]
                        if type(n) is not int or n<=last_bytes or n>expected["bytes"]:raise ValueError("invalid transfer count")
                        last_bytes=n;last=time.monotonic()
                    elif "result" in m and result is None:result=m["result"]
                    else:raise ValueError("invalid transfer message")
            if proc.wait(timeout=1)!=0 or buf or result!=expected or last_bytes!=expected["bytes"]:
                raise ValueError("copy failed or checksum mismatch")
        finally:
            if proc.poll() is None:
                proc.kill()
                try:proc.wait(timeout=2)
                except subprocess.TimeoutExpired:raise RuntimeError("blocked transfer process could not be reaped; abandon worker")
            proc.stdout.close()
    return result

def copy_bounded(src,dst,expected,*,idle=20,deadline=120,retries=1,min_rate=0,grace=15,command=None):
    src,dst=Path(src),Path(dst)
    if expected is None or expected["bytes"]<0 or retries not in (0,1,2) or min(idle,deadline)<=0:
        raise ValueError("invalid bounded transfer settings")
    for i in range(retries+1):
        fd,p=tempfile.mkstemp(prefix=".watchdog-",dir=dst.parent);os.close(fd);p=Path(p)
        try:
            cmd=[sys.executable,__file__,"--copy",str(src),str(p)] if command is None else command(src,p,i)
            info=attempt(cmd,expected,idle,deadline,min_rate,grace)
            if p.stat().st_size!=expected["bytes"]:raise ValueError("bad destination size")
            os.replace(p,dst)
            return info
        except (TransferTimeout,ValueError,OSError,subprocess.TimeoutExpired) as e:
            LOG.warning("P31 transfer attempt %d failed blob=%s reason=%s",i+1,src.name,str(e))
            if i==retries:raise
        finally:p.unlink(missing_ok=True)

def patch(src):
    anchor='                copy_checked(source, temp, info)'
    if src.count(anchor)!=1:raise ValueError("unexpected hydration call")
    out=src.replace(anchor,'''                if os.getenv("SPATIALA_HYDRATE_WATCHDOG")=="1" and info["bytes"]>=64*1024**2:
                    from hydration_watchdog_candidate import copy_bounded
                    copy_bounded(source,temp,info,idle=20,deadline=120,retries=1,min_rate=8*1024**2,grace=30)
                else:
                    copy_checked(source, temp, info)''',1)
    compile(out,"global_weights.py","exec");return out
if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--copy":raise SystemExit(2)
    child(sys.argv[2],sys.argv[3])
