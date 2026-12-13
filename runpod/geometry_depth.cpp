// CPU-only, double-sided orthographic triangle rasterizer. No CUDA dependencies.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

extern "C" int raster_layers(const float* vertices, int64_t nv,
                            const int64_t* faces, int64_t nf,
                            const double* projection, float* depth,
                            int width, int height, double near, double far,
                            float* second, int64_t* hit, int64_t base,
                            int64_t* local, int64_t capacity, int64_t* count) {
    for (int64_t i = 0; i < nf; ++i) {
        double x[3], y[3], z[3];
        for (int k = 0; k < 3; ++k) {
            int64_t idx = faces[3*i+k];
            if (idx < 0 || idx >= nv) return 1;
            const float* p = vertices + 3*idx;
            x[k] = projection[0]*p[0] + projection[1]*p[1] + projection[2]*p[2] + projection[3];
            y[k] = projection[4]*p[0] + projection[5]*p[1] + projection[6]*p[2] + projection[7];
            z[k] = projection[8]*p[0] + projection[9]*p[1] + projection[10]*p[2] + projection[11];
            if (!std::isfinite(x[k]) || !std::isfinite(y[k]) || !std::isfinite(z[k])) return 2;
        }
        double xmin = std::min({x[0],x[1],x[2]});
        double xmax = std::max({x[0],x[1],x[2]});
        double ymin = std::min({y[0],y[1],y[2]});
        double ymax = std::max({y[0],y[1],y[2]});
        if (xmax < 0.5 || xmin > width-0.5 || ymax < 0.5 || ymin > height-0.5) continue;
        if (std::max({z[0],z[1],z[2]}) < near || std::min({z[0],z[1],z[2]}) > far) continue;
        if (local) {
            if (*count < capacity) local[*count] = i;
            ++*count;
        }
        int x0 = int(std::ceil(std::max(0.0, xmin-0.5)));
        int x1 = int(std::floor(std::min(double(width-1), xmax-0.5)));
        int y0 = int(std::ceil(std::max(0.0, ymin-0.5)));
        int y1 = int(std::floor(std::min(double(height-1), ymax-0.5)));
        double ax=x[1]-x[0], ay=y[1]-y[0], bx=x[2]-x[0], by=y[2]-y[0];
        double det=ax*by-ay*bx;
        if (det == 0.0) continue;
        for (int py=y0; py<=y1; ++py) {
            for (int px=x0; px<=x1; ++px) {
                double dx=px+0.5-x[0], dy=py+0.5-y[0];
                double u=(dx*by-dy*bx)/det, v=(ax*dy-ay*dx)/det;
                if (u < -1e-10 || v < -1e-10 || u+v > 1.0+1e-10) continue;
                float d=float(z[0]+u*(z[1]-z[0])+v*(z[2]-z[0]));
                if (d <= 0 || d < near || d > far) continue;
                int j = py*width+px;
                if (d < depth[j]) {
                    if (second && depth[j]-d > 1e-7f) second[j] = depth[j];
                    depth[j] = d;
                    if (hit) hit[j] = base+i;
                } else if (second && d-depth[j] > 1e-7f && d < second[j]) {
                    second[j] = d;
                }
            }
        }
    }
    return 0;
}

// Preserve the single-layer ABI for historical captures.
extern "C" int raster_depth(const float* vertices, int64_t nv,
                            const int64_t* faces, int64_t nf,
                            const double* projection, float* depth,
                            int width, int height) {
    return raster_layers(vertices,nv,faces,nf,projection,depth,width,height,
                         0,std::numeric_limits<double>::infinity(),nullptr,nullptr,
                         0,nullptr,0,nullptr);
}
