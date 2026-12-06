// Deterministic two-sided orthographic depth at pixel centers, CPU only.
// No mesh mutation, RNG, graphics context or GPU allocations.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
extern "C" int spatiala_depth(const float* v, int64_t nv, const int32_t* f,
 int64_t nf, const float* camera, int n, float* depth, float* front) {
    // camera rows = right, up, depth (towards viewer), all in world coordinates.
    // Fixed ortho window [-0.6,0.6] on horizontal and vertical axes.
    auto project = [&](int32_t i, double* p) {
        const float* a=v+3LL*i;
        for(int j=0;j<3;j++)
            p[j]=double(a[0])*camera[3*j]+double(a[1])*camera[3*j+1]+double(a[2])*camera[3*j+2];
        p[0]=(p[0]/1.2+0.5)*n-0.5;
        p[1]=(0.5-p[1]/1.2)*n-0.5;
    };
    for(int64_t i=0;i<nf;i++){
        int32_t a=f[3*i],b=f[3*i+1],c=f[3*i+2];
        if(a<0||b<0||c<0||a>=nv||b>=nv||c>=nv)return 1;
        double p[3],q[3],r[3];project(a,p);project(b,q);project(c,r);
        if(!std::isfinite(p[0]+p[1]+p[2]+q[0]+q[1]+q[2]+r[0]+r[1]+r[2]))return 2;
        double den=(q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0]);
        if(den==0)continue;
        int x0=int(std::clamp(std::ceil(std::min({p[0],q[0],r[0]})),0.0,double(n)));
        int x1=int(std::clamp(std::floor(std::max({p[0],q[0],r[0]})),-1.0,double(n-1)));
        int y0=int(std::clamp(std::ceil(std::min({p[1],q[1],r[1]})),0.0,double(n)));
        int y1=int(std::clamp(std::floor(std::max({p[1],q[1],r[1]})),-1.0,double(n-1)));
        if(x0>x1||y0>y1)continue;
        for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
            double u=((x-p[0])*(r[1]-p[1])-(y-p[1])*(r[0]-p[0]))/den;
            double w=((q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0]))/den;
            if(u < -1e-10 || w < -1e-10 || u+w > 1+1e-10)continue;
            float z=float(p[2]+u*(q[2]-p[2])+w*(r[2]-p[2]));
            int k=y*n+x;
            depth[k]=std::max(depth[k],z);
            // Camera axes are right-handed; screen y points down.
            if(den<0)front[k]=std::max(front[k],z);
        }
    }
    return 0;
}
