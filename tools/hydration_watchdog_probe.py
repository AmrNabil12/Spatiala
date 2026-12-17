import os,sys,json,hashlib,tempfile,time
from pathlib import Path
from hydration_watchdog_candidate import copy_bounded,TransferTimeout
def main():
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);src=d/"src";dst=d/"dst";src.write_bytes(os.urandom(8*1024**2))
        info={"bytes":src.stat().st_size,"sha256":hashlib.sha256(src.read_bytes()).hexdigest()}
        def normal(s,p,i):return [sys.executable,str(Path(__file__).with_name("hydration_watchdog_candidate.py")),"--copy",str(s),str(p)]
        def stall(s,p,i):return [sys.executable,"-c","import time;time.sleep(60)"] if i==0 else normal(s,p,i)
        def partial(s,p,i):return [sys.executable,"-c","import sys,time;sys.stdout.write('{');sys.stdout.flush();time.sleep(60)"]
        t=time.monotonic()
        copy_bounded(src,dst,info,idle=.5,deadline=8,retries=1,command=stall)
        elapsed=time.monotonic()-t;assert elapsed<5 and dst.read_bytes()==src.read_bytes()
        saved=dst.read_bytes()
        for fn in (partial,lambda s,p,i:[sys.executable,"-c","import time;time.sleep(60)"]):
            t=time.monotonic()
            try:copy_bounded(src,dst,info,idle=.5,deadline=2,retries=0,command=fn)
            except TransferTimeout:pass
            else:raise AssertionError("stall accepted")
            assert time.monotonic()-t<4 and dst.read_bytes()==saved
        wrong=dict(info,sha256="0"*64)
        try:copy_bounded(src,dst,wrong,idle=2,deadline=5,retries=0)
        except ValueError:pass
        else:raise AssertionError("corrupt transfer accepted")
        assert dst.read_bytes()==saved
        # A stream sending progress too slowly must not bypass the overall deadline.
        def slow(s,p,i):
            return [sys.executable,"-c","import time,json\nfor i in range(1,100):\n print(json.dumps({'progress':i}),flush=True);time.sleep(.1)"]
        try:copy_bounded(src,dst,info,idle=.5,deadline=.8,retries=0,command=slow)
        except TransferTimeout:pass
        else:raise AssertionError("deadline ignored")
        try:copy_bounded(src,dst,info,idle=1,deadline=5,retries=0,min_rate=1000,grace=.3,command=slow)
        except TransferTimeout:pass
        else:raise AssertionError("minimum rate ignored")
        assert dst.read_bytes()==saved and not list(d.glob(".watchdog-*"))
        print("P31_WATCHDOG "+json.dumps({"cases":6,"stall_retry_s":elapsed,"exact":True,"partial_cleanup":True,"blocked_read_test":"simulated child"}),flush=True)
if __name__=="__main__":main()
