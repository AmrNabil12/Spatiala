"""P38 specialize the existing native neighbor lookup for 3x3x3/dilation 1.
Test the actual kernel body as C++ host code; compile an isolated CUDA kernel
offline when nvcc is available. No claim of GPU timing or full extension ABI."""
import argparse,hashlib,json,subprocess,tempfile
from pathlib import Path

def body(src):
    start=src.index("template<typename T>\n__global__ void hashmap_lookup_submanifold_conv_neighbour_map_kernel(")
    end=src.index("\n\n\n/**",start)
    return src[start:end]

def specialize(raw):
    s=body(raw)
    s=s.replace("template<typename T>","template<typename T, int FixedK=0>",1)
    for name in ("Kw","Kh","Kd","Dw","Dh","Dd","V"):
        anchor="const int "+name+","
        assert s.count(anchor)==1
        s=s.replace(anchor,"const int runtime_"+name+",",1)
    anchor="    const size_t thread_id ="
    assert s.count(anchor)==1
    s=s.replace(anchor,"""    const int Kw=FixedK ? FixedK : runtime_Kw;
    const int Kh=FixedK ? FixedK : runtime_Kh;
    const int Kd=FixedK ? FixedK : runtime_Kd;
    const int Dw=FixedK ? 1 : runtime_Dw;
    const int Dh=FixedK ? 1 : runtime_Dh;
    const int Dd=FixedK ? 1 : runtime_Dd;
    const int V=FixedK ? FixedK*FixedK*FixedK : runtime_V;
"""+anchor,1)
    return s

def patch(src):
    original=body(src);s=src.replace(original,specialize(src),1)
    # Keep launch geometry and the original default CUDA stream. Both key
    # widths dispatch to the same generic fallback for every other shape.
    import re
    pattern=r"hashmap_lookup_submanifold_conv_neighbour_map_kernel<<<(.*?)>>>\((.*?)\);"
    def repl(m):
        args=m[2];launch=m[1]
        ty="uint32_t" if "data_ptr<uint32_t>()" in args.split("hashmap_vals")[0] else "uint64_t"
        name="hashmap_lookup_submanifold_conv_neighbour_map_kernel"
        return ("if (Kw==3 && Kh==3 && Kd==3 && Dw==1 && Dh==1 && Dd==1) {\n"
                +name+"<"+ty+",3><<<"+launch+">>>("+args+");\n        } else {\n"
                +name+"<"+ty+",0><<<"+launch+">>>("+args+");\n        }")
    s,count=re.subn(pattern,repl,s,flags=re.S)
    assert count==2 and s.count("<uint32_t,3><<<")==1 and s.count("<uint64_t,3><<<")==1
    return s

HEAD=r'''
#include <cstdint>
#include <cstddef>
#include <limits>
#include <vector>
#include <unordered_map>
#include <random>
#include <iostream>
#include <cassert>
#include <algorithm>
#define __global__ __attribute__((noinline))
#define __restrict__ __restrict
struct int4 {int x,y,z,w;};
struct Dim {size_t x;};
Dim blockIdx,blockDim,threadIdx;
// Exact key lookup semantics, with a CPU map replacing CUDA hash probing.
// Input/output neighbor kernel body itself is the pinned native source.
namespace flex_gemm {namespace hash {
template<class T> uint32_t linear_probing_lookup(const T* keys,const uint32_t* vals,T key,size_t n){
    size_t p=static_cast<size_t>(key%n);
    for(size_t i=0;i<n;++i,p=(p+1)%n) {
        if(keys[p]==key)return vals[p];
        if(keys[p]==std::numeric_limits<T>::max())return UINT32_MAX;
    }
    return UINT32_MAX;
}
}}
'''
TAIL=r'''
template<class T> void check(std::vector<int4> coords,int W,int H,int D,int K,int dilation) {
    size_t M=coords.size(),N=M*3+17;
    std::vector<T> keys(N,std::numeric_limits<T>::max());
    std::vector<uint32_t> vals(N,UINT32_MAX);
    for(size_t i=0;i<M;++i){
        auto c=coords[i];T key=static_cast<T>((size_t)c.x*W*H*D+(size_t)c.y*H*D+(size_t)c.z*D+c.w);
        size_t p=key%N;while(keys[p]!=std::numeric_limits<T>::max())p=(p+1)%N;
        keys[p]=key;vals[p]=i;
    }
    int V=K*K*K;std::vector<uint32_t> a(M*V,UINT32_MAX),b=a,c=a;
    blockDim.x=128;
    for(size_t i=0;i<M*(V/2+1);++i){
        blockIdx.x=i/128;threadIdx.x=i%128;
        stock(N,M,W,H,D,V,K,K,K,dilation,dilation,dilation,keys.data(),vals.data(),reinterpret_cast<int32_t*>(coords.data()),a.data());
        candidate<T,0>(N,M,W,H,D,V,K,K,K,dilation,dilation,dilation,keys.data(),vals.data(),reinterpret_cast<int32_t*>(coords.data()),b.data());
        if(K==3&&dilation==1)
            candidate<T,3>(N,M,W,H,D,V,K,K,K,dilation,dilation,dilation,keys.data(),vals.data(),reinterpret_cast<int32_t*>(coords.data()),c.data());
    }
    if(a!=b||(K==3&&dilation==1&&a!=c))std::abort();
    // Independent direct coordinate lookup including boundary rejection.
    std::unordered_map<T,uint32_t> map;
    for(size_t i=0;i<M;++i){auto p=coords[i];map[(size_t)p.x*W*H*D+(size_t)p.y*H*D+(size_t)p.z*D+p.w]=i;}
    for(size_t i=0;i<M;++i){
        auto p=coords[i];
        for(int k=0;k<V;++k){
            int x=p.y+(k/(K*K)-K/2)*dilation;
            int y=p.z+(k/K%K-K/2)*dilation;
            int z=p.w+(k%K-K/2)*dilation;
            uint32_t want=UINT32_MAX;
            if(x>=0&&x<W&&y>=0&&y<H&&z>=0&&z<D){
                auto it=map.find((size_t)p.x*W*H*D+(size_t)x*H*D+(size_t)y*D+z);
                if(it!=map.end())want=it->second;
            }
            if(a[i*V+k]!=want)std::abort();
        }
    }
}
int main(){
    std::mt19937 rng(42);int cases=0;
    for(int mode=0;mode<3;++mode)for(int K:{1,3})for(int d:{1,2})for(int rep=0;rep<4;++rep){
        std::vector<int4> c;
        for(int b=0;b<2;++b)for(int x=0;x<16;++x)for(int y=0;y<12;++y)for(int z=0;z<10;++z)
            if(mode==0||(mode==1?rng()%5==0:rng()%50==0))c.push_back({b,x,y,z});
        std::shuffle(c.begin(),c.end(),rng);
        check<uint32_t>(c,16,12,10,K,d);++cases;
        check<uint64_t>(c,16,12,10,K,d);++cases;
        // Exercise true 64-bit flattened keys, with dense local coordinates.
        check<uint64_t>(c,4096,4096,4096,K,d);++cases;
    }
    std::cout<<"P38_NATIVE {\"cases\":"<<cases<<",\"exact\":true,\"native_cuda_execution\":false}"<<std::endl;
}
'''

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);a=p.parse_args()
    src=(a.source/"flex_gemm/kernels/cuda/spconv/subm_neighbor_map.cu").read_text()
    patched=patch(src)
    print("P38_SOURCE "+json.dumps({"source_sha256":hashlib.sha256(src.encode()).hexdigest(),"patched_sha256":hashlib.sha256(patched.encode()).hexdigest(),"specialized_launches":2,"generic_launches":2}),flush=True)
    name="hashmap_lookup_submanifold_conv_neighbour_map_kernel"
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);p=d/"probe.cpp"
        p.write_text(HEAD+body(src).replace(name,"stock")+"\n"+specialize(src).replace(name,"candidate")+TAIL)
        subprocess.run(["g++","-std=c++17","-O3",str(p),"-o",str(d/"probe")],check=True)
        subprocess.run([str(d/"probe")],check=True)
if __name__=="__main__":main()
