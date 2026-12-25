// Native gfx1100 training kernels. Every pointer is supplied by PyTorch on
// its current stream. The host checks shapes, strides and dtypes before launch.
#include <hip/hip_runtime.h>

#define KERNEL extern "C" __global__
using U16 = unsigned short;
using I64 = long long;
constexpr int Block = 256;
static_assert(Block == 256, "reduce_rows expects eight groups of 32 lanes");
using B8 = U16 __attribute__((ext_vector_type(8)));
using F4 = float __attribute__((ext_vector_type(4)));
using F2 = float __attribute__((ext_vector_type(2)));
constexpr int D = 512;

__device__ __forceinline__ float bf_load(U16 x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}
__device__ __forceinline__ U16 bf_store(float x) {
    const unsigned a = __float_as_uint(x);
    // RNE must not turn a NaN payload (e.g. 0x7fffffff) into a signed zero.
    return (a & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u : (a + 0x7fffu + ((a >> 16) & 1u)) >> 16;
}

template<int K>
__device__ __forceinline__ void reduce_rows(float (&v)[K]) {
    __shared__ float local[K][8];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x / 32;
    #pragma unroll
    for (int j = 0; j < K; ++j) {
        #pragma unroll
        for (int s = 16; s; s >>= 1) v[j] += __shfl_xor(v[j], s, 32);
        if (!lane) local[j][wave] = v[j];
    }
    __syncthreads();
    if (!wave) {
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            v[j] = lane < 8 ? local[j][lane] : 0.f;
            #pragma unroll
            for (int s = 4; s; s >>= 1) v[j] += __shfl_xor(v[j], s, 32);
        }
    }
}

// One row is one (batch, time) position. rel resets on BOS and at the
// beginning of each input window. Both forward and adjoint obey every reset.
KERNEL void canon(float* out, const float* x, const float* w, const I64* rel, int dim) {
    const int r = blockIdx.y, c = blockIdx.x * Block + threadIdx.x;
    const int i = r * dim + c;
    const I64 valid = rel[r];
    float sum = x[i] * w[c];
    #pragma unroll
    for (int j = 1; j < 4; ++j)
        sum += ((valid >= j && r >= j) ? x[i-j*dim] : 0.f) * w[c + j*dim];
    out[i] = sum;
}

constexpr int Strip = 16;
KERNEL void canon_grad(float* dx, float* dw, const float* grad, const float* x,
                       const float* w, const I64* rel, int rows, int dim) {
    const int c = blockIdx.x * Block + threadIdx.x;
    float a[4] = {};
    const int end = min(rows, (static_cast<int>(blockIdx.y) + 1) * Strip);
    for (int r = blockIdx.y * Strip; r < end; r++) {
        const int i = r * dim + c;
        float g = 0.f;
        #pragma unroll
        for (int j = 3; j > 0; --j) {
            if (r + j < rows && rel[r+j] >= j) g += grad[i+j*dim] * w[c + j*dim];
        }
        dx[i] = g + grad[i] * w[c];
        a[0] += grad[i] * x[i];
        #pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (r >= j && rel[r] >= j) a[j] += grad[i] * x[i-j*dim];
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) dw[(blockIdx.y * 4 + j) * dim + c] = a[j];
}

KERNEL void hc_read(float* out, const float* streams, const float* a) {
    const int r = blockIdx.x;
    const float p = a[r];
    #pragma unroll
    for (int j = 0; j < D; j += Block) {
        const int c = threadIdx.x + j, i = r*2*D+c;
        out[r*D+c] = p * streams[i] + (1.f-p) * streams[i+D];
    }
}

KERNEL void hc_read_grad(float* dx, float* da, const float* grad, const float* x, const float* a) {
    const int r = blockIdx.x;
    const float p = a[r];
    float v[2] = {};
    #pragma unroll
    for (int j = 0; j < D; j += Block) {
        const int c = threadIdx.x + j, i = r*2*D+c;
        const float g = grad[r*D+c];
        dx[i] = p * g;
        dx[i+D] = (1.f-p) * g;
        v[0] += g * x[i];
        v[1] += g * x[i+D];
    }
    reduce_rows(v);
    if (!threadIdx.x) da[r] = v[0] - v[1];
}

KERNEL void hc_write(float* out, const float* x, const float* p, const float* w0,
                     const float* w1, const void* delta, int bf16) {
    const int r = blockIdx.x;
    const float a = p[r], b = 1.f-a;
    #pragma unroll
    for (int j = 0; j < D; j += Block) {
        const int c = threadIdx.x + j, i = r*2*D+c, u = r*D+c;
        const float d = bf16 ? bf_load(static_cast<const U16*>(delta)[u]) : static_cast<const float*>(delta)[u];
        out[i] = a*x[i] + b*x[i+D] + w0[r]*d;
        out[i+D] = b*x[i] + a*x[i+D] + w1[r]*d;
    }
}

KERNEL void hc_write_grad(float* dx, float* dp, float* dw0, float* dw1, void* dd,
                          const float* grad, const float* x, const float* p, const float* w0,
                          const float* w1, const void* delta, int bf16) {
    const int r = blockIdx.x;
    const float a = p[r], b = 1.f-a;
    float v[6] = {};
    #pragma unroll
    for (int j = 0; j < D; j += Block) {
        const int c = threadIdx.x + j, i = r * 2 * D + c, u = r * D + c;
        const float d = bf16 ? bf_load(static_cast<const U16*>(delta)[u]) : static_cast<const float*>(delta)[u];
        const float g = grad[i], h = grad[i+D];
        dx[i] = a*g + b*h;
        dx[i+D] = b*g + a*h;
        v[0] += g*x[i]; v[1] += h*x[i+D];
        v[2] += g*x[i+D]; v[3] += h*x[i];
        v[4] += g*d; v[5] += h*d;
        const float da = g*w0[r], db = h*w1[r];
        if (bf16) static_cast<U16*>(dd)[u] = bf_store(bf_load(bf_store(da)) + bf_load(bf_store(db)));
        else static_cast<float*>(dd)[u] = da + db;
    }
    reduce_rows(v);
    if (!threadIdx.x) {
        dp[r] = (v[0]+v[1]) - (v[2]+v[3]);
        dw0[r] = v[4];
        dw1[r] = v[5];
    }
}

// Logits are produced by the normal autocast linear. Keep them in BF16
// through the backward pass, and accumulate all vocabulary reductions in
// FP32. Peak is the detached confidence statistic, never a gradient source.
constexpr int V = 16384;
template<bool Maximum>
__device__ __forceinline__ float reduce_vocab(float x) {
    __shared__ float warp[8];
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x / 32;
    #pragma unroll
    for (int i = 16; i; i >>= 1) {
        const float y = __shfl_xor(x, i, 32);
        x = Maximum ? fmaxf(x, y) : x + y;
    }
    if (lane == 0) warp[w] = x;
    __syncthreads();
    x = lane < 8 ? warp[lane] : (Maximum ? -INFINITY : 0.f);
    #pragma unroll
    for (int i = 4; i; i >>= 1) {
        const float y = __shfl_xor(x, i, 32);
        x = Maximum ? fmaxf(x, y) : x + y;
    }
    return __shfl(x, 0, 32);
}

KERNEL void vocab_loss(float* nll, float* peak, float* penalty, float* norm,
                       const U16* logits, const I64* labels, float z) {
    const int r = blockIdx.x;
    const U16* p = logits + r*V;
    const int t = threadIdx.x;
    float hi = -INFINITY;
    #pragma unroll 8
    for (int j = t; j < V; j += Block) hi = fmaxf(hi, bf_load(p[j]));
    hi = reduce_vocab<true>(hi);
    float a[4] = {};
    #pragma unroll 4
    for (int j = t; j < V; j += 4*Block) {
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            a[k] += expf(bf_load(p[j+k*Block]) - hi);
    }
    const float l = logf(reduce_vocab<false>((a[0]+a[2]) + (a[1]+a[3])));
    if (!t) {
        const I64 y = labels[r];
        const float total = hi + l;
        const bool ok = y >= 0 && y < V;
        nll[r] = ok ? (hi - bf_load(p[y])) + l : 0.f;
        peak[r] = -l;
        norm[r] = total;
        penalty[r] = ok ? (total * total) * z : 0.f;
    }
}

KERNEL void vocab_grad(U16* grad, const U16* logits, const I64* labels, const float* norm,
                       const float* dn, const float* dz, float z) {
    const int r = blockIdx.x;
    const I64 y = labels[r];
    const bool ok = y >= 0 && y < V;
    const float a = ok ? dn[r] : 0.f;
    const float total = norm[r];
    const float b = ok ? (2.f * total) * (z * dz[r]) : 0.f;
    const int i = r * V + blockIdx.y * Block * 8 + threadIdx.x;
    #pragma unroll
    for (int j = i; j < i + 8*Block; j += Block) {
        const float p = expf(bf_load(logits[j]) - total);
        grad[j] = bf_store((a*p - (j - r*V == y ? a : 0.f)) + b*p);
    }
}

// 16-byte transactions. A complete logit row stays in registers across the
// max and sum reductions. Keep expf, logf and the reference mask semantics.
KERNEL __launch_bounds__(256) void vocab_loss8(float* nll, float* peak, float* penalty, float* norm,
                                              const U16* logits, const I64* labels, float z) {
    const int r = blockIdx.x, t = threadIdx.x;
    const U16* p = logits + r*V;
    B8 data[8];
    float hi = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        data[i] = reinterpret_cast<const B8*>(p)[t + i*Block];
        #pragma unroll
        for (int k = 0; k < 8; ++k) hi = fmaxf(hi, bf_load(data[i][k]));
    }
    hi = reduce_vocab<true>(hi);
    float s[8] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) s[k] += expf(bf_load(data[i][k]) - hi);
    }
    const float l = logf(reduce_vocab<false>(((s[0]+s[2])+(s[1]+s[3])) + ((s[4]+s[6])+(s[5]+s[7]))));
    if (!t) {
        const I64 y = labels[r];
        const float total = hi + l;
        const bool ok = y >= 0 && y < V;
        nll[r] = ok ? (hi-bf_load(p[y])) + l : 0.f;
        peak[r] = -l;
        norm[r] = total;
        penalty[r] = ok ? (total*total)*z : 0.f;
    }
}

KERNEL __launch_bounds__(256) void vocab_grad8(B8* grad, const B8* logits, const I64* labels,
                                              const float* norm, const float* dn, const float* dz, float z) {
    const int r = blockIdx.x, j = blockIdx.y * Block + threadIdx.x, idx = r*(V/8)+j;
    const I64 y = labels[r];
    B8 out = {};
    if (y >= 0 && y < V) {
        const B8 data = logits[idx];
        const float a = dn[r], total = norm[r], b = (2.f*total)*(z*dz[r]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float p = expf(bf_load(data[k]) - total);
            out[k] = bf_store((a*p - (8*j+k == y ? a : 0.f)) + b*p);
        }
    }
    grad[idx] = out;
}

// Expert tiles are sorted by destination. Do not scatter-add repeated
// multi-megabyte matrices or allocate FP32 copies for every physical tile.
KERNEL void reduce_expert(float* out, const U16* g, const I64* ends, int size) {
    const int e = blockIdx.y;
    const int j = blockIdx.x * Block + threadIdx.x;
    if (j >= size) return;
    const int first = e == 0 ? 0 : ends[e-1];
    const int last = ends[e];
    float sum = 0.f;
    for (int i = first; i < last; ++i) sum += bf_load(g[i*size+j]);
    out[e*size+j] = sum;
}

KERNEL void pack_input(U16* out, const float* x, const I64* origin) {
    const int row = blockIdx.x;
    const int token = origin[row];
    #pragma unroll
    for (int j = 0; j < D; j += Block) {
        const int c = j + threadIdx.x;
        out[row*D+c] = token < 0 ? 0 : bf_store(x[token*D+c]);
    }
}

KERNEL void pack_grad(float* dx, const U16* g, const I64* slot) {
    const int row = blockIdx.x;
    const int a = slot[2*row], b = slot[2*row+1];
    #pragma unroll
    for (int j = 0; j < D; j += Block) {
        const int c = j + threadIdx.x;
        dx[row*D+c] = bf_load(g[a*D+c]) + bf_load(g[b*D+c]);
    }
}

// Preserve the original frequency grid and untouched upper pairs for pRoPE.
KERNEL void rope_pairs(U16* out, const U16* x, const float* co, const float* si,
                        int heads, int elements, int rotated, int adjoint) {
    const int t = blockIdx.x * Block + threadIdx.x;
    if (t >= elements) return;
    const int i = t / 32, j = t % 32, a = i * 64 + j;
    if (j >= rotated) {
        out[a] = x[a];
        out[a+32] = x[a+32];
        return;
    }
    const int r = (i / heads) * 32 + j;
    const float u = bf_load(x[a]), v = bf_load(x[a+32]);
    const float c = co[r], s = si[r];
    if (adjoint) {
        out[a] = bf_store(bf_load(bf_store(u*c)) + bf_load(bf_store(v*s)));
        out[a+32] = bf_store(bf_load(bf_store(v*c)) - bf_load(bf_store(u*s)));
    } else {
        out[a] = bf_store(u*c - v*s);
        out[a+32] = bf_store(v*c + u*s);
    }
}

// DepthRoute keeps a distinct prior, query and RMS scale for each token.
// The backward computes the Jacobian-vector product of the depth softmax.
// The last reductions of query and identity gradients are over tokens.
template<int K>
__device__ __forceinline__ void route_forward(float* out, float* weights, float* rms,
                                              const float* x, const float* bank,
                                              const float* query, const float* identity) {
    const int r = blockIdx.x;
    float stats[K+1] = {};
    float rows[2][K], h[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = j*Block + threadIdx.x;
        h[j] = x[r*D+c];
        stats[0] += h[j] * h[j];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            rows[j][k] = bank[(r*K+k)*D+c];
            stats[1+k] += rows[j][k] * query[c];
        }
    }
    reduce_rows(stats);
    __shared__ float prob[K+1], scale;
    if (threadIdx.x == 0) {
        scale = sqrtf(stats[0] * (1.f/D) + 1.e-5f);
        rms[r] = scale;
        stats[0] = identity[0] + logf(static_cast<float>(K));
        float peak = stats[0];
        #pragma unroll
        for (int k = 1; k <= K; ++k) peak = fmaxf(peak, stats[k]);
        float sum = 0.f;
        #pragma unroll
        for (int k = 0; k <= K; ++k) {
            stats[k] = expf(stats[k] - peak);
            sum += stats[k];
        }
        #pragma unroll
        for (int k = 0; k <= K; ++k) {
            prob[k] = stats[k]/sum;
            weights[r*(K+1)+k] = prob[k];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float read = 0.f;
        #pragma unroll
        for (int k = 0; k < K; ++k) read += prob[k+1]*rows[j][k];
        out[r*D + j*Block + threadIdx.x] = h[j]*prob[0] + read*scale;
    }
}

template<int K, bool Striped=false>
__device__ __forceinline__ void route_backward(float* dx, float* dbank, float* dq, float* di,
                                                const float* grad, const float* x, const float* bank,
                                                const float* query, const float* weights, const float* rms,
                                                int n = 0) {
    constexpr int R = Striped ? 8 : 1;
    const int begin = R * blockIdx.x;
    float sum[2] = {}, identity = 0.f;
    #pragma unroll 1
    for (int r = begin; r < (Striped ? min(n, begin+R) : begin+1); ++r) {
    const float* p = weights + r*(K+1);
    const float scale = rms[r];
    float g[2], h[2], rows[2][K], dw[K+1] = {};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = j*Block + threadIdx.x;
        g[j] = grad[r*D+c];
        h[j] = x[r*D+c];
        dw[0] += g[j]*h[j];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            rows[j][k] = bank[(r*K+k)*D+c];
            dw[k+1] += g[j]*rows[j][k];
        }
    }
    reduce_rows(dw);
    __shared__ float coeff[K], dr;
    if (threadIdx.x == 0) {
        float dscale = 0.f;
        #pragma unroll
        for (int k = 1; k <= K; ++k) dscale += p[k] * dw[k];
        dr = dscale / (D*scale);
        const float dot = p[0]*dw[0] + scale*dscale;
        identity += p[0]*(dw[0]-dot);
        #pragma unroll
        for (int k = 0; k < K; ++k) coeff[k] = p[k+1]*(scale*dw[k+1]-dot);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int c = j*Block + threadIdx.x;
        dx[r*D+c] = g[j]*p[0] + dr*h[j];
        float update = 0.f;
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            dbank[(r*K+k)*D+c] = scale*g[j]*p[k+1] + coeff[k]*query[c];
            update += coeff[k]*rows[j][k];
        }
        sum[j] += update;
    }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) dq[blockIdx.x*D+j*Block+threadIdx.x] = sum[j];
    if (!threadIdx.x) di[blockIdx.x] = identity;
}

#define ROUTE_KERNELS(k) \
KERNEL void route##k(float* out, float* p, float* rms, const float* x, const float* bank, \
                     const float* q, const float* identity) { \
    route_forward<k>(out, p, rms, x, bank, q, identity); \
} \
KERNEL void route_grad##k(float* dx, float* db, float* dq, float* di, const float* g, \
                     const float* x, const float* bank, const float* q, const float* p, const float* rms) { \
    route_backward<k>(dx, db, dq, di, g, x, bank, q, p, rms); \
} \
KERNEL __launch_bounds__(256) void route_strip##k(float* dx, float* db, float* dq, float* di, \
                const float* g, const float* x, const float* bank, const float* q, \
                const float* p, const float* rms, int n) { \
    route_backward<k, true>(dx, db, dq, di, g, x, bank, q, p, rms, n); \
}
ROUTE_KERNELS(1)
ROUTE_KERNELS(2)
ROUTE_KERNELS(3)
ROUTE_KERNELS(4)

// Apply two FP32 coefficients before a single BF16 rounding. Every
// expert matrix and logical Q/K head keeps its own coefficient pair.
KERNEL void polar_axpby(U16* out, const U16* x, const U16* y, const float* ax,
                        const float* ay, int size, int add_unscaled) {
    const int m = blockIdx.y;
    const int start = m * size + blockIdx.x * Block * 4 + threadIdx.x;
    const float a = ax[m], b = add_unscaled ? 1.f : ay[m];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = start + k*Block;
        if (j < (m+1)*size) out[j] = bf_store(bf_load(x[j])*a + bf_load(y[j])*b);
    }
}

KERNEL void polar_scale(U16* out, const void* src, const float* factors, int size, int init) {
    const int m = blockIdx.y;
    const int start = m * size + blockIdx.x * Block * 4 + threadIdx.x;
    const float f = factors[m];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = start + k*Block;
        if (j < (m+1)*size) {
            if (init) out[j] = bf_store(static_cast<const float*>(src)[j] / f);
            else out[j] = bf_store(bf_load(static_cast<const U16*>(src)[j]) * f);
        }
    }
}

KERNEL void polar_axpby8(B8* out, const B8* x, const B8* y, const float* ax,
                         const float* ay, int vectors, int add_unscaled) {
    const int m = blockIdx.y, t = blockIdx.x * Block + threadIdx.x;
    if (t >= vectors) return;
    const int i = m * vectors + t;
    const float a = ax[m], b = add_unscaled ? 1.f : ay[m];
    B8 u=x[i], v=y[i], z;
    #pragma unroll
    for (int j=0; j<8; ++j) z[j]=bf_store(bf_load(u[j])*a + bf_load(v[j])*b);
    out[i]=z;
}

KERNEL void polar_scale8(B8* out, const B8* src, const float* factors, int vectors) {
    const int m = blockIdx.y, t = blockIdx.x * Block + threadIdx.x;
    if (t >= vectors) return;
    const int i = m * vectors + t;
    const float a = factors[m];
    B8 u = src[i];
    #pragma unroll
    for (int j=0; j<8; ++j) u[j] = bf_store(bf_load(u[j])*a);
    out[i] = u;
}

// Teacher-forced CopyDoc. Diagonal Witness credit for row r is derived
// only from the unmodified alignment at row r-1, column j-1.
KERNEL void witness(float* out, float* extra, float* lift, float* inverse, const float* raw,
                    const float* score, const bool* hit, const int* count,
                    const float* credit, const float* trust, int width) {
    const int r = blockIdx.x;
    const int base = r*width;
    const float n = static_cast<float>(max(count[r]-1, 0));
    float v[2] = {};
    for (int j = threadIdx.x; j < width; j+=Block) {
        const int i = base+j;
        const bool ok = hit[i];
        const float ratio = (ok && j && r%width) ? n*raw[i-width-1] : 0.f;
        const float local = ok ? fminf(3.f, log1pf(ratio) - 0.6931471805599453f) : 0.f;
        v[0] += ratio;
        v[1] += ok ? 1.f : 0.f;
        out[i] = score[i] + credit[0]*local;
    }
    reduce_rows(v);
    if (!threadIdx.x) {
        const float value = log1pf(v[0]) - log1pf(v[1]);
        inverse[r] = fabsf(value) <= 3.f ? 1.f/(1.f+v[0]) : 0.f;
        const float clipped = fminf(3.f,fmaxf(-3.f,value));
        extra[r] = trust[0] * clipped;
        lift[r] = clipped;
    }
}

KERNEL void witness_grad(float* ds, float* dc, const float* grad, const float* de,
                         const float* raw, const bool* hit, const int* count,
                         const float* credit, const float* trust, const float* inverse, int width) {
    const int r = blockIdx.x;
    const bool active = r%width != width-1;
    const float n = active ? static_cast<float>(max(count[r+1]-1, 0)) : 0.f;
    float v[2] = {};
    float dr[4] = {};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = k*Block+threadIdx.x;
        const int i = r*width+j;
        if (active && j < width-1 && hit[i+width+1]) {
            const float ratio = n * raw[i];
            const float local = log1pf(ratio) - 0.6931471805599453f;
            const float upstream = grad[i+width+1];
            dr[k] = n * ((local <= 3.f ? upstream * credit[0] / (1.f+ratio) : 0.f)
                       + de[r+1]*trust[0]*inverse[r+1]);
            v[0] += dr[k]*raw[i];
            v[1] += upstream*fminf(3.f, local);
        }
    }
    reduce_rows(v);
    __shared__ float mean;
    if (!threadIdx.x) {
        mean = v[0];
        dc[r] = v[1];
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = k*Block+threadIdx.x;
        if (j < width) {
            const int i = r*width+j;
            ds[i] = grad[i] + raw[i]*(dr[k]-mean);
        }
    }
}

// RMSNorm -> four skinny BF16 controls -> gated FP32 two-stream read.
// Save the BF16 projection input for the exact tied projection gradient.
__device__ __forceinline__ float rounded(float value) {
    return bf_load(bf_store(value));
}
__device__ __forceinline__ float logistic(float x) { return 1.f/(1.f+expf(-x)); }

KERNEL void hc_project(float* read, float* ctrl, float* inv, U16* normalized,
                       const float* x, const U16* w) {
    const int r = blockIdx.x, n = gridDim.x, t = threadIdx.x;
    float h[4], v[1] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        h[j] = x[r*1024+j*Block+t];
        v[0] += h[j]*h[j];
    }
    reduce_rows(v);
    __shared__ float factor, mix;
    if (!t) {
        factor = rsqrtf(v[0]/1024.f + 1.e-5f);
        inv[r] = factor;
    }
    __syncthreads();
    float logits[4] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = j*Block+t;
        const U16 z = bf_store(h[j]*factor);
        normalized[r*1024+c] = z;
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            logits[k] += bf_load(z)*bf_load(w[k*1024+c]);
    }
    reduce_rows(logits);
    if (!t) {
        mix = logistic(rounded(logits[1]));
        ctrl[r] = logistic(rounded(logits[0])+3.f);
        ctrl[n+r] = mix;
        ctrl[2*n+r] = 2.f*logistic(rounded(logits[2])+.2f);
        ctrl[3*n+r] = 2.f*logistic(rounded(logits[3])-.2f);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        read[r*D+j*Block+t] = mix*h[j]+(1.f-mix)*h[j+2];
}

KERNEL void hc_project_grad(float* dx, U16* dlogits, const float* dr, const float* dc,
                            const float* x, const float* ctrl, const float* inv, const U16* w) {
    const int r = blockIdx.x, n = gridDim.x, t = threadIdx.x;
    float h[4], grad[2], da[2] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = x[r*1024+j*Block+t];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        grad[j] = dr[r*D+j*Block+t];
        da[0] += grad[j]*h[j];
        da[1] += grad[j]*h[j+2];
    }
    reduce_rows(da);
    const float a = ctrl[n+r], f = inv[r];
    __shared__ float dl[4], dot;
    if (!t) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = ctrl[j*n+r] * (j<2 ? 1.f : .5f);
            const float g = j == 1 ? da[0]-da[1] : dc[j*n+r]*(j<2 ? 1.f : 2.f);
            const U16 b = bf_store(g*(1.f-p)*p);
            dlogits[4*r+j] = b;
            dl[j] = bf_load(b);
        }
    }
    __syncthreads();
    float gz[4] = {}, product[1] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = j*Block+t;
        #pragma unroll
        for (int k = 0; k < 4; ++k) gz[j] += dl[k]*bf_load(w[k*1024+c]);
        gz[j] = rounded(gz[j]);
        product[0] += gz[j]*h[j];
    }
    reduce_rows(product);
    if (!t) dot = product[0]*f*f/1024.f;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        dx[r*1024+j*Block+t] = (j<2 ? a : 1.f-a)*grad[j%2] + f*(gz[j]-h[j]*dot);
}

// Physical weights/state never move. One descriptor per logical matrix gives
// Q/K heads independent norms, and each bank row its own EMA. See _MuonPlan.
struct MuMatrix {
    const float* g;
    float *momentum, *weight, *ema;
    U16* shadow;
    int rows, cols;
    float lr, decay, mu, one_minus_mu;
};
static_assert(sizeof(MuMatrix) == 64, "matrix descriptor ABI");

__device__ __forceinline__ float look(float g, float m, float mu) {
    // torch.lerp(g, m, mu) uses the end-anchored expression for mu >= .5.
    return __builtin_fmaf(mu-1.f, m-g, m);
}

KERNEL __launch_bounds__(256) void mu_momentum(float* part, const MuMatrix* table) {
    const int m = blockIdx.y;
    const MuMatrix rec = table[m];
    const int sz = rec.rows*rec.cols;
    float a[1] = {};
    #pragma unroll
    for (int j=0; j<2; ++j) {
        const int base = (blockIdx.x * 2 + j) * Block + threadIdx.x;
        if (4*base < sz) {
            F4 g = reinterpret_cast<const F4*>(rec.g)[base];
            F4 v = reinterpret_cast<const F4*>(rec.momentum)[base];
            #pragma unroll
            for (int k=0; k<4; ++k) {
                v[k] = __builtin_fmaf(rec.one_minus_mu, g[k]-v[k], v[k]);
                float h = look(g[k], v[k], rec.mu);
                a[0] += h*h;
            }
            reinterpret_cast<F4*>(rec.momentum)[base] = v;
        }
    }
    reduce_rows(a);
    if (!threadIdx.x) part[m*gridDim.x+blockIdx.x] = a[0];
}

KERNEL void mu_reduce(float* norm, const float* part, int n) {
    const int m = blockIdx.x;
    float v[1] = {};
    for (int k=threadIdx.x; k<n; k+=Block) v[0] += part[m*n+k];
    reduce_rows(v);
    if (!threadIdx.x) norm[m] = fmaxf(sqrtf(v[0]), 1.e-7f);
}

// Coalesced physical reads and writes in both orientations. The shared
// transpose has a two-element pad. All padding on the long axis is zero.
KERNEL __launch_bounds__(256) void mu_pack(U16* dst, const MuMatrix* table, const float* norm) {
    __shared__ U16 tile[32][34];
    const int m=blockIdx.z, ld=32*gridDim.x;
    const int a=blockIdx.y*32, b=blockIdx.x*32;
    const MuMatrix rec=table[m];
    const bool tr=rec.rows > rec.cols;
    const int i=threadIdx.x/32, j=threadIdx.x%32;
    const int r0 = (tr ? b : a) + i, col = (tr ? a : b) + j;
    U16 v[4];
    #pragma unroll
    for (int l=0; l<4; ++l) {
        int row = r0+l*8, idx = row*rec.cols+col;
        v[l] = row < rec.rows && col < rec.cols
               ? bf_store(look(rec.g[idx], rec.momentum[idx], rec.mu) / norm[m]) : 0;
    }
    if (tr) {
        #pragma unroll
        for (int l=0; l<4; ++l) tile[i+8*l][j]=v[l];
        __syncthreads();
        #pragma unroll
        for (int l=0; l<4; ++l) v[l]=tile[j][i+8*l];
    }
    dst += (m*gridDim.y*32+a+i)*ld+b+j;
    #pragma unroll
    for (int l=0; l<4; ++l) dst[l*8*ld] = v[l];
}

KERNEL __launch_bounds__(256) void mu_square_norm(float* part, const B8* x, int n8) {
    const int m = blockIdx.y;
    const int start = blockIdx.x*Block + threadIdx.x;
    float a[1] = {};
    if (start < n8) {
        const B8 v = x[m*n8+start];
        #pragma unroll
        for (int i=0; i<8; ++i) {
            float t=bf_load(v[i]);
            a[0] += t*t;
        }
    }
    reduce_rows(a);
    if (!threadIdx.x) part[m*gridDim.x+blockIdx.x] = a[0];
}

// Iteration 0 keeps the norm of the rounded square. Iterations 3/4 use the
// trace of the rounded Gram. One launch each, no FP32 copy of the matrix.
KERNEL void mu_coeff(float* coeff, const float* part, const U16* gram, int n, int r, int first) {
    const int m=blockIdx.x, batch=gridDim.x;
    float a[1]={};
    if (first) {
        for (int j=threadIdx.x; j<n; j+=Block) a[0]+=part[m*n+j];
    } else {
        for (int j=threadIdx.x; j<r; j+=Block) a[0]+=bf_load(gram[m*r*r+j*(r+1)]);
    }
    reduce_rows(a);
    if (!threadIdx.x) {
        if (first) {
            float s=.97f*powf(fmaxf(sqrtf(a[0]),1.e-12f),-.25f), s2=s*s;
            coeff[m]=s;
            coeff[batch+m]=-4.775f*s2;
            coeff[2*batch+m]=2.0315f*(s2*s2);
        } else {
            const float p=fminf(1.f,fmaxf(0.f,(.8f-a[0]/r)/.3f));
            coeff[m]=1.875f+1.5695f*p;
            coeff[batch+m]=-1.25f-3.525f*p;
            coeff[2*batch+m]=.375f+1.6565f*p;
        }
    }
}

// One workgroup handles 32 physical output rows. Short-side-first matrices
// are consumed directly, including transposed up projections.
KERNEL __launch_bounds__(256) void mu_rows(float* inv, float* energy, const U16* x, const MuMatrix* table,
                                         int r, int ld) {
    __shared__ float partial[8][32];
    const int m=blockIdx.y, t=threadIdx.x, w=t/32, l=t%32;
    const MuMatrix rec=table[m];
    const int row0=blockIdx.x*32;
    if (row0>=rec.rows) return;
    x += m*r*ld;
    float sum=0.f;
    if (rec.rows>rec.cols) {
        const int row=row0+l;
        #pragma unroll 4
        for (int c=w; c<rec.cols; c+=8) {
            float u=bf_load(x[c*ld+row]);
            sum+=u*u;
        }
        partial[w][l]=sum;
        __syncthreads();
        if (w) return;
        sum=0.f;
        #pragma unroll
        for (int k=0; k<8; ++k) sum+=partial[k][l];
    } else {
        if (row0>=r) return;
        float acc[4]={};
        for (int c=l; c<rec.cols; c+=32) {
            #pragma unroll
            for (int k=0; k<4; ++k) {
                float u=bf_load(x[(row0+w+8*k)*ld+c]);
                acc[k]+=u*u;
            }
        }
        #pragma unroll
        for (int k=0; k<4; ++k) {
            #pragma unroll
            for (int s=16; s; s>>=1) acc[k]+=__shfl_xor(acc[k],s,32);
            if (!l) partial[0][w+8*k]=acc[k];
        }
        __syncthreads();
        if (w) return;
        sum=partial[0][l];
    }
    const int row=row0+l;
    if (row < rec.rows) {
        const float e=sum/rec.cols;
        const float prev=rec.ema[row];
        const float avg=__builtin_fmaf(.05f, e-prev, prev);
        rec.ema[row]=avg;
        inv[m*ld+row]=1.f/(sqrtf(avg)+1.e-8f);
        energy[m*ld+row]=e;
    }
}

KERNEL void mu_ratio(float* ratio, const float* inv, const float* energy, const MuMatrix* table, int ld) {
    const int m=blockIdx.x;
    float a[2]={};
    for (int j=threadIdx.x; j<table[m].rows; j+=Block) {
        const float e=energy[m*ld+j], v=inv[m*ld+j];
        a[0]+=e;
        a[1]+=e*(v*v);
    }
    reduce_rows(a);
    if (!threadIdx.x) ratio[m]=sqrtf(a[0]/fmaxf(a[1],1.e-30f));
}

KERNEL __launch_bounds__(256) void mu_apply(const U16* x, const MuMatrix* table, const float* inv,
                                           const float* ratio, int normalized, int cautious) {
    __shared__ U16 tile[32][34];
    const int m=blockIdx.z, ld=32*gridDim.x, a=blockIdx.y*32, b=blockIdx.x*32;
    const int i=threadIdx.x/32, j=threadIdx.x%32;
    const MuMatrix rec=table[m];
    const bool tr=rec.rows>rec.cols;
    const int row0=(tr?b:a)+i, c=(tr?a:b)+j;
    x += (m*gridDim.y*32+a+i)*ld+b+j;
    U16 v[4];
    #pragma unroll
    for (int k=0; k<4; ++k) v[k]=x[k*8*ld];
    if (tr) {
        #pragma unroll
        for (int k=0; k<4; ++k) tile[i+8*k][j]=v[k];
        __syncthreads();
        #pragma unroll
        for (int k=0; k<4; ++k) v[k]=tile[j][i+8*k];
    }
    #pragma unroll
    for (int k=0; k<4; ++k) {
        const int row=row0+8*k;
        if (row<rec.rows && c<rec.cols) {
            const int pos=row*rec.cols+c;
            const float u=bf_load(v[k]) * (normalized ? inv[m*ld+row]*ratio[m] : 1.f);
            float p=rec.weight[pos];
            p=cautious ? __builtin_fmaf(-rec.decay, p*u>0.f ? p : 0.f, p) : p*rec.decay;
            p=__builtin_fmaf(-rec.lr, u, p);
            rec.weight[pos]=p;
            if (rec.shadow) rec.shadow[pos]=bf_store(p);
        }
    }
}

// A complete projection is one row of two FP32 streams. Warp partials are
// broadcast to every wave. Adjacent reductions use different LDS slots so
// the barrier in the next reduction protects all readers of the previous one.
using B2 = U16 __attribute__((ext_vector_type(2)));
template<int K>
__device__ __forceinline__ void all_rows(float (&v)[K], float scratch[][8]) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    #pragma unroll
    for (int j=0; j<K; ++j) {
        #pragma unroll
        for (int s=16; s; s>>=1) v[j]+=__shfl_xor(v[j],s,32);
        if (!lane) scratch[j][wave] = v[j];
    }
    __syncthreads();
    #pragma unroll
    for (int j=0; j<K; ++j) {
        float a = scratch[j][lane&7];
        #pragma unroll
        for (int s=4; s; s>>=1) a+=__shfl_xor(a,s,32);
        v[j] = a;
    }
}

__device__ __forceinline__ F2 load_delta(const void* ptr, int idx, int bf) {
    if (!bf) return static_cast<const F2*>(ptr)[idx];
    const B2 b = static_cast<const B2*>(ptr)[idx];
    return F2{bf_load(b[0]),bf_load(b[1])};
}

__device__ __forceinline__ void save_delta(void* dst, int idx, int bf, F2 a, F2 b) {
    if (bf) {
        B2 v;
        #pragma unroll
        for (int i=0; i<2; ++i) v[i]=bf_store(rounded(a[i])+rounded(b[i]));
        static_cast<B2*>(dst)[idx]=v;
    } else static_cast<F2*>(dst)[idx]=a+b;
}

template<bool Write>
__device__ __forceinline__ void hc_entry(F2* read, float* ctrl, float* inv, F2* mid, const F2* x,
                        const B2* weight, const float* prev, const void* delta, int bf, int n, int strip,
                        const F2* change, int corrected) {
    __shared__ float buf0[1][8], buf1[4][8];
    const int t=threadIdx.x;
    const int first=blockIdx.x*strip, end=min(n,first+strip);
    B2 w[4][2];
    #pragma unroll
    for (int k=0; k<4; ++k)
        #pragma unroll
        for (int j=0; j<2; ++j) w[k][j]=weight[k*512+j*256+t];
    F2 next0=x[first*512+t], next1=x[first*512+t+256];
    #pragma unroll 1
    for (int r=first; r<end; ++r) {
        const int base=r*512+t, z=r*256+t;
        F2 h[2]={next0,next1};
        if (r+1<end) {
            next0=x[base+512];
            next1=x[base+768];
        }
        if (Write) {
            const float p=prev[r], q=1.f-p;
            const F2 d=load_delta(delta,z,bf), a=h[0], b=h[1];
            h[0]=p*a+q*b+prev[2*n+r]*d;
            h[1]=q*a+p*b+prev[3*n+r]*d;
            mid[base]=h[0];
            mid[base+256]=h[1];
        } else if (corrected) {
            const F2 diff=change[z]-(.6f*h[0]+.4f*h[1]);
            h[0]+=diff;
            h[1]+=diff;
            mid[base]=h[0];
            mid[base+256]=h[1];
        }
        float e[1]={};
        #pragma unroll
        for (int j=0; j<2; ++j) e[0]+=h[j][0]*h[j][0]+h[j][1]*h[j][1];
        all_rows(e,buf0);
        const float f=rsqrtf(e[0]/1024.f+1.e-5f);
        float logits[4]={};
        #pragma unroll
        for (int j=0; j<2; ++j)
            #pragma unroll
            for (int l=0; l<2; ++l) {
                const float a=rounded(h[j][l]*f);
                #pragma unroll
                for (int k=0; k<4; ++k) logits[k]+=a*bf_load(w[k][j][l]);
            }
        all_rows(logits,buf1);
        const float mix=logistic(rounded(logits[1]));
        if (!t) {
            inv[r]=f;
            ctrl[r]=logistic(rounded(logits[0])+3.f);
            ctrl[n+r]=mix;
            ctrl[2*n+r]=2.f*logistic(rounded(logits[2])+.2f);
            ctrl[3*n+r]=2.f*logistic(rounded(logits[3])-.2f);
        }
        read[z]=mix*h[0]+(1.f-mix)*h[1];
    }
}

template<bool Write>
__device__ __forceinline__ void hc_entry_grad(F2* dx, float* part, float* dprev, void* dd,
        const F2* dr, const float* dc, const F2* hand, const F2* x, const B2* weight,
        const float* ctrl, const float* inv, const float* prev, const void* delta, int bf, int n, int strip,
        F2* dh, F2* dbefore, int corrected) {
    __shared__ float buf0[2][8], buf1[1][8], buf2[6][8];
    const int t=threadIdx.x, first=blockIdx.x*strip, end=min(n,first+strip);
    B2 w[4][2];
    F2 accum[4][2]={};
    #pragma unroll
    for (int k=0; k<4; ++k)
        #pragma unroll
        for (int j=0; j<2; ++j) w[k][j]=weight[k*512+j*256+t];
    #pragma unroll 1
    for (int r=first; r<end; ++r) {
        const int base=r*512+t, z=r*256+t;
        const F2 a=x[base], b=x[base+256], grad=dr[z];
        const float f=inv[r], mix=ctrl[n+r];
        F2 h[2]={a,b}, d={};
        float p=0, q=0, u=0, v=0;
        if (Write) {
            p=prev[r]; q=1.f-p; u=prev[2*n+r]; v=prev[3*n+r];
            d=load_delta(delta,z,bf);
            h[0]=p*a+q*b+u*d;
            h[1]=q*a+p*b+v*d;
        }
        float da[2]={};
        #pragma unroll
        for (int j=0; j<2; ++j) da[j]=grad[0]*h[j][0]+grad[1]*h[j][1];
        all_rows(da,buf0);
        float dl[4];
        #pragma unroll
        for (int k=0; k<4; ++k) {
            const float prob=ctrl[k*n+r]*(k<2 ? 1.f : .5f);
            const float g=k==1 ? da[0]-da[1] : dc[k*n+r]*(k<2 ? 1.f : 2.f);
            dl[k]=rounded(g*(1.f-prob)*prob);
        }
        F2 gz[2]={};
        float dot[1]={};
        #pragma unroll
        for (int j=0; j<2; ++j) {
            #pragma unroll
            for (int l=0; l<2; ++l) {
                const float nh=rounded(h[j][l]*f);
                #pragma unroll
                for (int k=0; k<4; ++k) {
                    accum[k][j][l]+=dl[k]*nh;
                    gz[j][l]+=dl[k]*bf_load(w[k][j][l]);
                }
                gz[j][l]=rounded(gz[j][l]);
                dot[0]+=gz[j][l]*h[j][l];
            }
        }
        all_rows(dot,buf1);
        const float s=dot[0]*f*f/1024.f;
        const F2 g=hand[base]+(mix*grad+f*(gz[0]-h[0]*s));
        const F2 k=hand[base+256]+((1.f-mix)*grad+f*(gz[1]-h[1]*s));
        if (Write) {
            dx[base]=p*g+q*k;
            dx[base+256]=q*g+p*k;
            save_delta(dd,z,bf,g*u,k*v);
            float dw[6]={};
            #pragma unroll
            for (int j=0; j<2; ++j) {
                dw[0]+=g[j]*a[j]; dw[1]+=k[j]*b[j];
                dw[2]+=g[j]*b[j]; dw[3]+=k[j]*a[j];
                dw[4]+=g[j]*d[j]; dw[5]+=k[j]*d[j];
            }
            all_rows(dw,buf2);
            if (!t) {
                dprev[r]=(dw[0]+dw[1])-(dw[2]+dw[3]);
                dprev[n+r]=0.f;
                dprev[2*n+r]=dw[4];
                dprev[3*n+r]=dw[5];
            }
        } else {
            dx[base]=g;
            dx[base+256]=k;
            if (corrected) {
                dh[z]=g+k;
                dbefore[z]=-(g+k);
            }
        }
    }
    #pragma unroll
    for (int k=0; k<4; ++k)
        #pragma unroll
        for (int j=0; j<2; ++j)
            reinterpret_cast<F2*>(part)[blockIdx.x*2048+k*512+j*256+t]=accum[k][j];
}

#define HC_STAGE(tag,write) \
KERNEL __launch_bounds__(256) void hc_##tag(F2* h, float* c, float* inv, F2* m, const F2* x, \
        const B2* w, const float* prev, const void* d, int bf, int n, int strip, const F2* change, int corrected) { \
    hc_entry<write>(h,c,inv,m,x,w,prev,d,bf,n,strip,change,corrected); \
} \
KERNEL __launch_bounds__(256) void hc_##tag##_grad(F2* dx, float* part, float* dp, void* dd, \
        const F2* dr, const float* dc, const F2* hand, const F2* x, const B2* w, const float* c, \
        const float* inv, const float* prev, const void* d, int bf, int n, int strip, \
        F2* dh, F2* dbefore, int corrected) { \
    hc_entry_grad<write>(dx,part,dp,dd,dr,dc,hand,x,w,c,inv,prev,d,bf,n,strip,dh,dbefore,corrected); \
}
HC_STAGE(start2,false)
HC_STAGE(middle2,true)

KERNEL void hc_finish(float* dw, const float* part, int n) {
    __shared__ float acc[8][32];
    const int w=threadIdx.x/32, l=threadIdx.x%32, j=blockIdx.x*32+l;
    float sum=0.f;
    #pragma unroll 4
    for (int i=w; i<n; i+=8) sum+=part[i*4096+j];
    acc[w][l]=sum;
    __syncthreads();
    if (!w) {
        float v=0.f;
        #pragma unroll
        for (int k=0; k<8; ++k) v+=acc[k][l];
        dw[j]=rounded(v);
    }
}

// Stable, device-only expert plan. One lane owns one flat (token, choice)
// assignment. The integer prefix is split at workgroup boundaries, so no
// last-block protocol or global ticket is needed.
KERNEL __launch_bounds__(256) void moe_count(int* rank, int* prefix, const I64* ids, int n, int experts) {
    __shared__ int counts[24][8];
    const int t=threadIdx.x, w=t/32, l=t%32, j=blockIdx.x*Block+t;
    const int e=j<n ? int(ids[j]) : -1;
    unsigned match=0;
    for (int k=0; k<experts; ++k) {
        const unsigned mask=static_cast<unsigned>(__ballot(k==e));
        if (k==e) match=mask;
        if (!l) counts[k][w]=__popc(mask);
    }
    __syncthreads();
    if (t<experts) {
        int base=0;
        #pragma unroll
        for (int i=0; i<8; ++i) {
            const int v=counts[t][i];
            counts[t][i]=base;
            base+=v;
        }
        prefix[blockIdx.x*experts+t]=base;
    }
    __syncthreads();
    if (j<n) rank[j]=counts[e][w]+__popc(match&((1u<<l)-1u));
}

KERNEL void moe_scan(int* prefix, int4* tiles, int2* ranges, I64* counts, I64* work,
                     int blocks, int experts, int capacity) {
    __shared__ int starts[25], sizes[24];
    const int t=threadIdx.x;
    if (t<experts) {
        int sum=0;
        for (int b=0; b<blocks; ++b) {
            int v=prefix[b*experts+t];
            prefix[b*experts+t]=sum;
            sum+=v;
        }
        sizes[t]=sum;
        counts[t]=sum;
    }
    __syncthreads();
    if (!t) {
        int pos=0;
        for (int e=0; e<experts; ++e) {
            starts[e]=pos;
            ranges[e]=make_int2(pos*64,sizes[e]);
            pos+=(sizes[e]+63)/64;
        }
        starts[experts]=pos;
        *work=pos*64;
    }
    __syncthreads();
    for (int j=t; j<capacity; j+=Block) {
        int e=0;
        while (e<experts && j>=starts[e+1]) ++e;
        int valid=e==experts ? 0 : min(64,sizes[e]-64*(j-starts[e]));
        tiles[j]=make_int4(e,64*j,valid,0);
    }
}

KERNEL void moe_place(int* slot, int* order, const I64* ids, const int* rank, const int* prefix,
                      const int2* ranges, int n, int experts) {
    const int j=blockIdx.x*Block+threadIdx.x;
    if (j<n) {
        const int e=ids[j];
        const int i=ranges[e].x+prefix[blockIdx.x*experts+e]+rank[j];
        slot[j]=i;
        order[i]=j;
    }
}

KERNEL void moe_pack8(B8* out, const F4* x, const int* order, const int4* tiles) {
    const int pos=blockIdx.x*4+threadIdx.x/64, c=threadIdx.x%64;
    const int n=tiles[pos/64].z;
    if (!n) return;
    B8 v={};
    if (pos%64<n) {
        const int i=(order[pos]/2)*128+c*2;
        F4 a=x[i], b=x[i+1];
        #pragma unroll
        for (int j=0; j<4; ++j) { v[j]=bf_store(a[j]); v[j+4]=bf_store(b[j]); }
    }
    out[pos*64+c]=v;
}

KERNEL void moe_unsort(B8* out, const B8* x, const int* slot, int n, int adjoint) {
    const int j=blockIdx.x*4+threadIdx.x/64, c=threadIdx.x%64;
    if (j>=n) return;
    const int a=j*64+c, b=slot[j]*64+c;
    if (adjoint) out[b]=x[a];
    else out[a]=x[b];
}

KERNEL void moe_merge(F4* dx, const B8* g, const int* slot, int n) {
    const int t=blockIdx.x*4+threadIdx.x/64, c=threadIdx.x%64;
    if (t>=n) return;
    const B8 a=g[slot[2*t]*64+c], b=g[slot[2*t+1]*64+c];
    F4 p,q;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        p[j]=bf_load(a[j])+bf_load(b[j]);
        q[j]=bf_load(a[j+4])+bf_load(b[j+4]);
    }
    dx[t*128+2*c]=p;
    dx[t*128+2*c+1]=q;
}

using A16 = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ Acc mma(A16 a, A16 b, Acc c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

// Single-wave canary for the gfx11 duplicated fragments and interleaved C.
KERNEL void wmma_layout(float* out, const A16* lhs, const A16* rhs) {
    int t=threadIdx.x, j=t&15;
    Acc c={};
    c=mma(lhs[j],rhs[j],c);
    #pragma unroll
    for (int i=0; i<8; ++i) out[(2*i+t/16)*16+j]=c[i];
}

// 64x64x32 grouped product. Each of four wave32 groups owns four WMMA
// fragments. A 40-BF16 LDS pitch permits aligned 128-bit fragment reads.
// A/B are normally [output,K]. The transpose variants load contiguous
// vectors from [K,output] and scatter only within the local tile.
struct alignas(16) Slab { B8 x[64][5]; };

template<bool Transpose>
__device__ __forceinline__ A16 fragment(const Slab& s, int row, int bank) {
    const int perm=Transpose ? ((row/8)&3) : 0;
    const B8 a=s.x[row][(2*bank)^perm], b=s.x[row][(2*bank+1)^perm];
    return __builtin_bit_cast(A16,__builtin_shufflevector(a,b,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
}

template<bool Transpose>
__device__ __forceinline__ void prefetch(B8 (&v)[2], const U16* src, int ld, int k) {
    const int t=threadIdx.x;
    if (Transpose) {
        const int offset=(k+2*(t/8))*ld+(t%8)*8;
        v[0]=*reinterpret_cast<const B8*>(src+offset);
        v[1]=*reinterpret_cast<const B8*>(src+offset+ld);
    } else {
        const int offset=(t/4)*ld+k+(t%4)*8;
        v[0]=*reinterpret_cast<const B8*>(src+offset);
        v[1]=*reinterpret_cast<const B8*>(src+offset+32*ld);
    }
}

template<bool Transpose, bool Square>
__device__ __forceinline__ void stage(Slab& s, B8 (&v)[2]) {
    const int t=threadIdx.x;
    #pragma unroll
    for (int i=0; i<2; ++i) {
        if (Square) {
            #pragma unroll
            for (int j=0; j<8; ++j) {
                const float f=bf_load(v[i][j]);
                v[i][j]=f<=0.f ? 0 : bf_store(f*f);
            }
        }
        if (!Transpose) s.x[t/4+32*i][t%4]=v[i];
    }
    if (Transpose) {
        // Pair adjacent K elements in one LDS store. Permuting the four
        // 16-byte chunks avoids an eight-way conflict between row groups.
        const int row=(t%8)*8, col=(t/8)^((t&3)*4);
        #pragma unroll
        for (int j=0; j<8; ++j)
            reinterpret_cast<B2*>(&s)[(row+j)*20+col]=B2{v[0][j],v[1][j]};
    }
}

template<bool TA, bool TB, bool ReluA=false, bool ReluB=false>
__device__ __forceinline__ void product(Acc (&c)[2][2], const U16* a, const U16* b,
                                        int lda, int ldb, int K) {
    __shared__ Slab slots[2][2];
    const int t=threadIdx.x, w=t/32, row=(w/2)*32+(t%16), col=(w%2)*32+(t%16);
    B8 u[2], v[2];
    if (!K) return;
    prefetch<TA>(u,a,lda,0);
    prefetch<TB>(v,b,ldb,0);
    stage<TA,ReluA>(slots[0][0],u);
    stage<TB,ReluB>(slots[0][1],v);
    #pragma unroll 1
    for (int k=0; k<K; k+=32) {
        const int buf=(k/32)&1;
        if (k+32<K) {
            prefetch<TA>(u,a,lda,k+32);
            prefetch<TB>(v,b,ldb,k+32);
        }
        __syncthreads();
        #pragma unroll
        for (int l=0; l<2; ++l) {
            A16 aa[2],bb[2];
            #pragma unroll
            for (int j=0; j<2; ++j) {
                aa[j]=fragment<TA>(slots[buf][0],row+16*j,l);
                bb[j]=fragment<TB>(slots[buf][1],col+16*j,l);
            }
            #pragma unroll
            for (int i=0; i<2; ++i)
                #pragma unroll
                for (int j=0; j<2; ++j) c[i][j]=mma(aa[i],bb[j],c[i][j]);
        }
        if (k+32<K) {
            stage<TA,ReluA>(slots[buf^1][0],u);
            stage<TB,ReluB>(slots[buf^1][1],v);
        }
    }
}

template<int K,int N,bool Grad,bool Act>
__device__ __forceinline__ void grouped_mm(U16* dst, const U16* a, const U16* b,
                                            const int4* tiles, const U16* pre) {
    const int4 tile=tiles[blockIdx.x];
    if (!tile.z) return;
    const int n=blockIdx.y*64, t=threadIdx.x, w=t/32;
    const int row=(w/2)*32+(t%32)/16, col=(w%2)*32+(t%16);
    a+=tile.y*K;
    b+=tile.x*K*N+(Grad?n:n*K);
    Acc c[2][2]={};
    product<false,Grad,Act && !Grad>(c,a,b,K,Grad?N:K,K);
    #pragma unroll
    for (int i=0; i<2; ++i)
        #pragma unroll
        for (int j=0; j<2; ++j)
            #pragma unroll
            for (int k=0; k<8; ++k) {
                const int lr=row+16*i+2*k, idx=(tile.y+lr)*N+n+col+16*j;
                U16 v=bf_store(c[i][j][k]);
                if (Grad && Act) {
                    const float x=bf_load(pre[idx]);
                    v=x<=0.f ? 0 : bf_store(bf_load(v)*(2.f*x));
                }
                dst[idx]=lr<tile.z ? v : 0;
            }
}

// Four products with either a direct weight or its in-LDS transpose.
#define MOE_GEMM(name,K,N,grad,act) \
KERNEL __launch_bounds__(128,4) void name(U16* dst, const U16* a, const U16* b, const int4* tiles, \
                                          const U16* pre) { grouped_mm<K,N,grad,act>(dst,a,b,tiles,pre); }
MOE_GEMM(moe_up,512,576,false,false)
MOE_GEMM(moe_down,576,512,false,true)
MOE_GEMM(moe_ddown,512,576,true,true)
MOE_GEMM(moe_dup,576,512,true,false)

// Rows past the expert count up to the last 64-row boundary are initialized
// zeros. The loop order and the unique owner of each dW element are fixed.
template<int M,int N,bool Act>
__device__ __forceinline__ void grouped_dw(float* dst, const U16* grad, const U16* x, const int2* ranges) {
    const int t=threadIdx.x, w=t/32, e=blockIdx.z;
    const int m=blockIdx.y*64, n=blockIdx.x*64;
    const int row=m+w/2*32+t%32/16, col=n+w%2*32+t%16;
    const int2 span=ranges[e];
    Acc c[2][2]={};
    product<true,true,false,Act>(c,grad+span.x*M+m,x+span.x*N+n,M,N,(span.y+31)&~31);
    #pragma unroll
    for (int i=0; i<2; ++i)
        #pragma unroll
        for (int j=0; j<2; ++j)
            #pragma unroll
            for (int k=0; k<8; ++k)
                dst[(e*M+row+16*i+2*k)*N+col+16*j]=c[i][j][k];
}
KERNEL __launch_bounds__(128,4) void moe_wup(float* dst, const U16* g, const U16* x, const int2* ranges) {
    grouped_dw<576,512,false>(dst,g,x,ranges);
}
KERNEL __launch_bounds__(128,4) void moe_wdown(float* dst, const U16* g, const U16* x, const int2* ranges) {
    grouped_dw<512,576,true>(dst,g,x,ranges);
}

// Symmetric short-side products for the large polar family. A single block
// writes a lower triangle tile and its transpose, including diagonal tiles.
KERNEL __launch_bounds__(128,4) void polar_syrk(U16* dst, const U16* a, int K) {
    const int t=threadIdx.x, w=t/32, i=blockIdx.x, batch=blockIdx.y;
    int m=0, j=i;
    while (j>m) { j-=m+1; ++m; }
    a+=batch*512*K;
    dst+=batch*512*512;
    Acc c[2][2]={};
    product<false,false>(c,a+m*64*K,a+j*64*K,K,K,K);
    const int row=m*64+w/2*32+t%32/16, col=j*64+w%2*32+t%16;
    #pragma unroll
    for (int u=0; u<2; ++u)
        #pragma unroll
        for (int v=0; v<2; ++v)
            #pragma unroll
            for (int k=0; k<8; ++k) {
                const U16 value=bf_store(c[u][v][k]);
                const int r=row+u*16+k*2, p=col+v*16;
                dst[r*512+p]=value;
                if (m!=j) dst[p*512+r]=value;
            }
}

// W1 consumes the sorted BF16 outputs directly. There is a unique writer
// for each sorted assignment in the adjoint, even when both choices agree.
template<bool Routed>
__device__ __forceinline__ void hc_exit(F2* out, F2* before, float* sms, float* rms,
        const F2* mid, const float* ctrl, const void* shared, const float* prob,
        const B2* values, const int* slot, int bf, int boundary) {
    const int t=threadIdx.x, r=blockIdx.x, n=gridDim.x, i=r*512+t, z=r*256+t;
    const F2 x=mid[i], y=mid[i+256];
    const float p=ctrl[r], q=1.f-p;
    const F2 s=load_delta(shared,z,bf);
    F2 delta=s;
    if (Routed) {
        const B2 a=values[slot[2*r]*256+t], b=values[slot[2*r+1]*256+t];
        const float u=prob[2*r], v=prob[2*r+1];
        float e[2]={};
        #pragma unroll
        for (int l=0; l<2; ++l) {
            const float m=2.f*(u*bf_load(a[l])+v*bf_load(b[l]));
            delta[l]+=m;
            e[0]+=s[l]*s[l];
            e[1]+=m*m;
        }
        reduce_rows(e);
        if (!t) {
            sms[r]=e[0]/D;
            rms[r]=e[1]/D;
        }
    }
    const F2 f=p*x+q*y+ctrl[2*n+r]*delta;
    const F2 g=q*x+p*y+ctrl[3*n+r]*delta;
    out[i]=f;
    out[i+256]=g;
    if (boundary) before[z]=.6f*f+.4f*g;
}

template<bool Routed>
__device__ __forceinline__ void hc_exit_grad(F2* dx, float* dc, void* ds, float* dp, B2* dv,
        const F2* grad, const F2* dbefore, const F2* mid, const float* ctrl, const void* shared,
        const float* prob, const B2* values, const int* slot, int bf, int boundary) {
    const int t=threadIdx.x, r=blockIdx.x, n=gridDim.x, i=r*512+t, z=r*256+t;
    const F2 x=mid[i], y=mid[i+256];
    F2 g=grad[i], h=grad[i+256];
    if (boundary) {
        F2 u=dbefore[z];
        g+=.6f*u;
        h+=.4f*u;
    }
    const float p=ctrl[r], q=1.f-p;
    const F2 a=g*ctrl[2*n+r], b=h*ctrl[3*n+r];
    dx[i]=p*g+q*h;
    dx[i+256]=q*g+p*h;
    F2 d=load_delta(shared,z,bf);
    float v[Routed?8:6]={};
    if (Routed) {
        const F2 dd=a+b;
        const int j0=slot[2*r]*256+t, j1=slot[2*r+1]*256+t;
        const B2 y0=values[j0], y1=values[j1];
        const float p0=prob[2*r], p1=prob[2*r+1];
        B2 g0, g1, gs;
        #pragma unroll
        for (int l=0; l<2; ++l) {
            const float f=bf_load(y0[l]), k=bf_load(y1[l]);
            d[l]+=2.f*(p0*f+p1*k);
            v[6]+=(2.f*dd[l])*f;
            v[7]+=(2.f*dd[l])*k;
            g0[l]=bf_store((2.f*dd[l])*p0);
            g1[l]=bf_store((2.f*dd[l])*p1);
            gs[l]=bf_store(dd[l]);
        }
        dv[j0]=g0;
        dv[j1]=g1;
        if (bf) static_cast<B2*>(ds)[z]=gs;
        else static_cast<F2*>(ds)[z]=dd;
    } else save_delta(ds,z,bf,a,b);
    #pragma unroll
    for (int l=0; l<2; ++l) {
        v[0]+=g[l]*x[l]; v[1]+=h[l]*y[l];
        v[2]+=g[l]*y[l]; v[3]+=h[l]*x[l];
        v[4]+=g[l]*d[l]; v[5]+=h[l]*d[l];
    }
    reduce_rows(v);
    if (!t) {
        dc[r]=(v[0]+v[1])-(v[2]+v[3]);
        dc[n+r]=0.f;
        dc[2*n+r]=v[4];
        dc[3*n+r]=v[5];
        if (Routed) {
            dp[2*r]=v[6];
            dp[2*r+1]=v[7];
        }
    }
}

#define HC_EXIT(tag,routed) \
KERNEL __launch_bounds__(256) void hc_##tag(F2* out, F2* before, float* sms, float* rms, const F2* mid, \
        const float* ctrl, const void* shared, const float* p, const B2* v, const int* slot, int bf, int boundary) { \
    hc_exit<routed>(out,before,sms,rms,mid,ctrl,shared,p,v,slot,bf,boundary); \
} \
KERNEL __launch_bounds__(256) void hc_##tag##_grad(F2* dx, float* dc, void* ds, float* dp, B2* dv, \
        const F2* grad, const F2* dbefore, const F2* mid, const float* ctrl, const void* shared, \
        const float* p, const B2* v, const int* slot, int bf, int boundary) { \
    hc_exit_grad<routed>(dx,dc,ds,dp,dv,grad,dbefore,mid,ctrl,shared,p,v,slot,bf,boundary); \
}
HC_EXIT(combine,true)
HC_EXIT(exit,false)

// Q/K/V physical order after the joined projection is [8*64,4*64,4*64].
// Each wave processes four heads of a single position. A lane owns the
// frequency pair (j,j+32). The third group also handles the four V heads.
__device__ __forceinline__ float wave_sum(float a) {
    #pragma unroll
    for (int j=16; j; j>>=1) a+=__shfl_xor(a,j,32);
    return a;
}
KERNEL __launch_bounds__(256) void qkv_post(U16* q, U16* k, U16* v, float* stats, const U16* raw,
        const float* wq, const float* wk, const float* co, const float* si, const U16* v0,
        const float* logits, int mix, int rotated, int n) {
    const int r=blockIdx.x*8+threadIdx.x/32, j=threadIdx.x%32, group=blockIdx.y;
    if (r>=n) return;
    const int cols=group==2 ? 256 : 512;
    const float* w=group==2 ? wk : wq;
    U16* dst=(group==2 ? k : q)+r*cols+(group==1 ? 256:0);
    const float a=rounded(w[j]), b=rounded(w[j+32]), c=co[r*32+j], s=si[r*32+j];
    #pragma unroll
    for (int h=0; h<4; ++h) {
        const int offset=r*1024+group*256+h*64+j;
        const float x=bf_load(raw[offset]), y=bf_load(raw[offset+32]);
        const float f=rsqrtf(wave_sum(x*x+y*y)/64.f+1.e-5f);
        if (!j) stats[r*12+4*group+h]=f;
        const float u=rounded(x*f*a), t=rounded(y*f*b);
        dst[h*64+j]=bf_store(j<rotated ? u*c-t*s:u);
        dst[h*64+j+32]=bf_store(j<rotated ? t*c+u*s:t);
        if (group==2) {
            const float p=mix ? rounded(logistic(logits[h])):0.f;
            #pragma unroll
            for (int i=0; i<2; ++i) {
                const int idx=r*256+h*64+j+32*i;
                U16 ov=raw[offset+256+i*32];
                if (mix) {
                    const float t0=bf_load(ov), t1=bf_load(v0[idx]);
                    ov=bf_store(p<.5f ? __builtin_fmaf(p,t1-t0,t0) : __builtin_fmaf(p-1.f,t1-t0,t1));
                }
                v[idx]=ov;
            }
        }
    }
}

KERNEL __launch_bounds__(256) void qkv_backward(U16* draw, float* part, U16* dv0, float* dlogit,
        const U16* dq, const U16* dk, const U16* dv, const U16* raw, const float* stats,
        const float* wq, const float* wk, const float* co, const float* si, const U16* v0,
        const float* logits, int mix, int rotated, int n) {
    const int r=blockIdx.x*8+threadIdx.x/32, j=threadIdx.x%32, group=blockIdx.y;
    if (r>=n) return;
    const int cols=group==2 ? 256 : 512;
    const float* w=group==2 ? wk : wq;
    const U16* src=(group==2 ? dk : dq)+r*cols+(group==1 ? 256:0);
    const float a=rounded(w[j]), b=rounded(w[j+32]), c=co[r*32+j], s=si[r*32+j];
    float da=0.f, db=0.f;
    #pragma unroll
    for (int h=0; h<4; ++h) {
        const int offset=r*1024+group*256+h*64+j;
        const float x=bf_load(raw[offset]), y=bf_load(raw[offset+32]);
        const float f=stats[r*12+4*group+h];
        const float g=bf_load(src[h*64+j]), l=bf_load(src[h*64+j+32]);
        const float du=j<rotated ? rounded(rounded(g*c)+rounded(l*s)):g;
        const float dt=j<rotated ? rounded(rounded(l*c)-rounded(g*s)):l;
        da+=du*(x*f);
        db+=dt*(y*f);
        const float d0=du*a, d1=dt*b;
        const float dot=wave_sum(d0*x+d1*y)*f*f/64.f;
        draw[offset]=bf_store(f*(d0-x*dot));
        draw[offset+32]=bf_store(f*(d1-y*dot));
        if (group==2) {
            const float p=mix ? rounded(logistic(logits[h])):0.f;
            float dp=0.f;
            #pragma unroll
            for (int i=0; i<2; ++i) {
                const int idx=r*256+h*64+j+32*i;
                const int ov=offset+256+i*32;
                const float gv=bf_load(dv[idx]);
                if (mix) {
                    dp+=rounded(gv*rounded(bf_load(v0[idx])-bf_load(raw[ov])));
                    dv0[idx]=bf_store(gv*p);
                }
                draw[ov]=bf_store(gv*rounded(1.f-p));
            }
            if (mix) {
                dp=wave_sum(dp);
                if (!j) dlogit[4*r+h]=dp;
            }
        }
    }
    part[(group*n+r)*64+j]=da;
    part[(group*n+r)*64+j+32]=db;
}

KERNEL void qkv_finish(float* dwq, float* dwk, float* dl, const float* part,
                       const float* dlogit, const float* logits, int mix, int n) {
    const int c=blockIdx.x, t=threadIdx.x;
    float sum[1]={};
    if (c<128) {
        const int start=c<64 ? 0 : 2*n, len=c<64 ? 2*n:n;
        const float* src=part+64*start+(c%64);
        #pragma unroll 4
        for (int i=t; i<len; i+=Block) sum[0]+=src[i*64];
    } else {
        for (int i=t; i<n; i+=Block) sum[0]+=dlogit[4*i+c-128];
    }
    reduce_rows(sum);
    if (!t) {
        const float g=rounded(sum[0]);
        if (c<64) dwq[c]=g;
        else if (c<128) dwk[c-64]=g;
        else if (mix) {
            const float p=logistic(logits[c-128]);
            dl[c-128]=g*(1.f-p)*p;
        }
    }
}

// Four-tap forward/backward. Shift register windows instead of reloading
// the three overlapping rows. A strip may start or end inside a document.
KERNEL __launch_bounds__(128) void canon_window(F4* out, const F4* x, const F4* w, const I64* rel,
                                               int rows, int d, int strip) {
    const int c=blockIdx.x*128+threadIdx.x;
    const int start=blockIdx.y*strip, end=min(rows,start+strip);
    const F4 w0=w[c], w1=w[d+c], w2=w[2*d+c], w3=w[3*d+c];
    F4 a=start>=3 ? x[(start-3)*d+c]:F4{};
    F4 b=start>=2 ? x[(start-2)*d+c]:F4{};
    F4 e=start>=1 ? x[(start-1)*d+c]:F4{};
    #pragma unroll 4
    for (int r=start; r<end; ++r) {
        const F4 u=x[r*d+c];
        const I64 k=rel[r];
        F4 v=u*w0;
        v+=(k>=1 ? e:F4{})*w1;
        v+=(k>=2 ? b:F4{})*w2;
        v+=(k>=3 ? a:F4{})*w3;
        out[r*d+c]=v;
        a=b; b=e; e=u;
    }
}

KERNEL __launch_bounds__(128) void canon_window_grad(F4* dx, F4* dw, const F4* grad, const F4* x,
                                              const F4* w, const I64* rel, int rows, int d, int strip) {
    const int c=blockIdx.x*128+threadIdx.x;
    const int start=blockIdx.y*strip, end=min(rows,start+strip);
    const F4 w0=w[c], w1=w[d+c], w2=w[2*d+c], w3=w[3*d+c];
    F4 a=start>=3 ? x[(start-3)*d+c]:F4{};
    F4 b=start>=2 ? x[(start-2)*d+c]:F4{};
    F4 e=start>=1 ? x[(start-1)*d+c]:F4{};
    F4 g0=grad[start*d+c];
    F4 g1=start+1<rows ? grad[(start+1)*d+c]:F4{};
    F4 g2=start+2<rows ? grad[(start+2)*d+c]:F4{};
    I64 r0=rel[start], r1=start+1<rows ? rel[start+1]:0, r2=start+2<rows ? rel[start+2]:0;
    F4 da={}, db={}, de={}, du={};
    #pragma unroll 4
    for (int r=start; r<end; ++r) {
        const F4 u=x[r*d+c];
        const F4 g3=r+3<rows ? grad[(r+3)*d+c]:F4{};
        const I64 r3=r+3<rows ? rel[r+3]:0;
        F4 g={};
        if (r3>=3) g+=g3*w3;
        if (r2>=2) g+=g2*w2;
        if (r1>=1) g+=g1*w1;
        dx[r*d+c]=g+g0*w0;
        du+=g0*u;
        if (r0>=1) de+=g0*e;
        if (r0>=2) db+=g0*b;
        if (r0>=3) da+=g0*a;
        a=b; b=e; e=u;
        g0=g1; g1=g2; g2=g3;
        r0=r1; r1=r2; r2=r3;
    }
    const int pos=blockIdx.y*4*d+c;
    dw[pos]=du;
    dw[pos+d]=de;
    dw[pos+2*d]=db;
    dw[pos+3*d]=da;
}
