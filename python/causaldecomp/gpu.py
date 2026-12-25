# -*- coding: utf-8 -*-
"""GPU backend for causaldecomp - the same arithmetic as the CPU engine, on an
NVIDIA GPU, BIT-IDENTICAL to MATLAB at the IMF level (checked by --verify).

    from causaldecomp import gpu
    imfs = gpu.eemd_batch([x1, x2, ...], 0.35, 1000)          # list of (numImf, n)
    cms  = gpu.causal_decomposition_batch([(a1, b1), (a2, b2)], 0.35, 1000)
    python -m causaldecomp.gpu --verify        # against the MATLAB reference file
    python -m causaldecomp.gpu --bench 600     # timing vs the CPU engine

How the bits are kept:
  * the sifter (_envelope/_sift/_emd of _engine.py) is written again in
    CUDA C with the SAME operation order, in float64, compiled with
    --fmad=false so no a*b+c is fused (the compiled MATLAB sifter does not
    fuse them either);
  * division and reciprocal are IEEE round-to-nearest in CUDA double;
  * one GPU thread = one ensemble member; the members' IMFs are summed in
    member order (0, 1, ..., ne-1) by a second kernel, exactly like eemd.m's
    loop - never a tree reduction;
  * the noise (MATLAB randn('seed',1)), matlab_std (MATLAB's 4-lane sum) and
    everything after the EEMD (Hilbert, coherence, nvar, the causal matrix)
    stay on the CPU, unchanged.

No CUDA toolkit is needed: kernels are compiled at run time with NVRTC and
launched through the CUDA driver API (ctypes). NVRTC is found in, in order:
$CAUSALDECOMP_NVRTC, the CUDA toolkit ($CUDA_HOME/$CUDA_PATH), the
nvidia-cuda-nvrtc pip package, PyTorch's bundled copy.
"""
import ctypes, ctypes.util, glob, os, sys, math, time
import numpy as np
from . import _engine as E

# =========================================================================
# CUDA C source - a line-by-line transcription of _engine._envelope/_sift/_emd
# =========================================================================
_SRC = r'''
#define IX(i) ((size_t)(i) * T + t)

__device__ void envelope(const double* x, const int* idx, int cnt, int is_max, double* out,
                         int* tk, double* yk, double* C, double* D, double* s,
                         int n, size_t T, size_t t)
{
    int m = cnt + 2;
    tk[IX(0)] = 0; yk[IX(0)] = x[IX(0)];
    for (int k = 0; k < cnt; k++) { int ii = idx[IX(k)]; tk[IX(k + 1)] = ii; yk[IX(k + 1)] = x[IX(ii)]; }
    tk[IX(m - 1)] = n - 1; yk[IX(m - 1)] = x[IX(n - 1)];

    if (m >= 4) {                                     /* modified linear extrapolation */
        double e1 = (yk[IX(1)] - yk[IX(2)]) / (double)(tk[IX(1)] - tk[IX(2)]);
        e1 = e1 * (double)(tk[IX(0)] - tk[IX(1)]) + yk[IX(1)];
        double e2 = (yk[IX(m - 2)] - yk[IX(m - 3)]) / (double)(tk[IX(m - 2)] - tk[IX(m - 3)]);
        e2 = e2 * (double)(tk[IX(m - 1)] - tk[IX(m - 2)]) + yk[IX(m - 2)];
        if (is_max) {
            if (e1 > yk[IX(0)]) yk[IX(0)] = e1;
            if (e2 > yk[IX(m - 1)]) yk[IX(m - 1)] = e2;
        } else {
            if (yk[IX(0)] > e1) yk[IX(0)] = e1;
            if (yk[IX(m - 1)] > e2) yk[IX(m - 1)] = e2;
        }
    }
    if (m == 2) {                                     /* chord */
        double sl = (yk[IX(1)] - yk[IX(0)]) / (double)(tk[IX(1)] - tk[IX(0)]);
        for (int j = 0; j < n; j++) out[IX(j)] = (double)(j - tk[IX(0)]) * sl + yk[IX(0)];
        return;
    }
    if (m == 3) {                                     /* parabola, power form */
        double a = (double)(tk[IX(1)] - tk[IX(0)]);
        double b = (double)(tk[IX(2)] - tk[IX(0)]);
        double d1 = yk[IX(1)] - yk[IX(0)];
        double d2 = yk[IX(2)] - yk[IX(0)];
        double t0 = (a / b) * d2;
        double bma = b - a;
        double c1 = (b / a) * d1;
        double c2 = d2 / b;
        double d1a = d1 / a;
        c1 = c1 - t0;
        double inv = 1.0 / bma;
        c2 = c2 - d1a;
        c2 = c2 / bma;
        c1 = c1 * inv;
        double y0 = yk[IX(0)]; int tk0 = tk[IX(0)];
        for (int j = 0; j < n; j++) {
            double u = (double)(j - tk0);
            out[IX(j)] = (u * c2 * u) + (u * c1 + y0);
        }
        return;
    }
    /* not-a-knot solver */
    int N = m - 2;
    int h0i = tk[IX(1)] - tk[IX(0)];
    int h1i = tk[IX(2)] - tk[IX(1)];
    double h0 = (double)h0i, h1 = (double)h1i;
    double q = (h0 * h0) / h1;
    double b0 = (h0 / h1) * (double)(h0i + h1i) + (double)(h0i + h1i) * 2.0;
    C[IX(0)] = h1 - q;
    double g_next = ((yk[IX(2)] - yk[IX(1)]) * 6.0) / h1;
    double g_prev = ((yk[IX(1)] - yk[IX(0)]) * 6.0) / h0;
    D[IX(0)] = g_next - g_prev;
    C[IX(0)] = C[IX(0)] / b0;
    D[IX(0)] = D[IX(0)] / b0;
    g_prev = g_next;
    int hp_i = h1i;
    for (int k = 1; k < N - 1; k++) {
        int hn_i = tk[IX(k + 2)] - tk[IX(k + 1)];
        g_next = ((yk[IX(k + 2)] - yk[IX(k + 1)]) * 6.0) / (double)hn_i;
        double den = (double)(hn_i + hp_i) * 2.0 - (double)hp_i * C[IX(k - 1)];
        double rhs = g_next - g_prev;
        double inv = 1.0 / den;
        C[IX(k)] = (double)hn_i * inv;
        D[IX(k)] = (rhs - (double)hp_i * D[IX(k - 1)]) * inv;
        g_prev = g_next;
        hp_i = hn_i;
    }
    int hl_i = tk[IX(m - 1)] - tk[IX(m - 2)];
    int hm_i = hp_i;
    double hl = (double)hl_i, hm = (double)hm_i;
    double g_last = ((yk[IX(m - 1)] - yk[IX(m - 2)]) * 6.0) / hl;
    D[IX(N - 1)] = g_last - g_prev;
    double r2 = (hl * hl) / hm;
    double rq = hl / hm;
    double a_l = hm - r2;
    double b_l = rq * (double)(hl_i + hm_i) + (double)(hl_i + hm_i) * 2.0;
    b_l = b_l - a_l * C[IX(N - 2)];
    double inv = 1.0 / b_l;
    D[IX(N - 1)] = (D[IX(N - 1)] - a_l * D[IX(N - 2)]) * inv;
    s[IX(m - 2)] = D[IX(N - 1)];
    for (int k = N - 2; k >= 0; k--) s[IX(k + 1)] = D[IX(k)] - C[IX(k)] * s[IX(k + 2)];
    s[IX(0)] = ((double)(h0i + h1i) * s[IX(1)] - h0 * s[IX(2)]) * (1.0 / h1);
    s[IX(m - 1)] = ((double)(hl_i + hm_i) * s[IX(m - 2)] - hl * s[IX(m - 3)]) * (1.0 / hm);

    /* evaluation: segment i covers [tk[i], tk[i+1]), the last also the final sample */
    for (int i = 0; i < m - 1; i++) {
        int ti = tk[IX(i)], ti1 = tk[IX(i + 1)];
        double hi = (double)(ti1 - ti);
        double ih = 1.0 / hi;
        double si = s[IX(i)], si1 = s[IX(i + 1)];
        double A = ((si1 - si) / 6.0) * ih;
        double B = si * 0.5;
        double Cc = (yk[IX(i + 1)] - yk[IX(i)]) * ih - ((si * 2.0 + si1) * hi) / 6.0;
        double Dd = yk[IX(i)];
        int j0 = ti;
        int j1 = (i < m - 2) ? ti1 : ti1 + 1;
        if (i > 0) { out[IX(j0)] = Dd; j0 += 1; }
        for (int j = j0; j < j1; j++) {
            double tau = (double)(j - ti);
            out[IX(j)] = ((tau * A + B) * tau + Cc) * tau + Dd;
        }
    }
}

__device__ void sift(const double* x, double* y, double* U, double* L, int* mx, int* mn,
                     int* tk, double* yk, double* C, double* D, double* s,
                     int n, size_t T, size_t t)
{
    int nmx = 0, nmn = 0;
    for (int j = 1; j < n - 1; j++) {
        double xj = x[IX(j)], xa = x[IX(j - 1)], xb = x[IX(j + 1)];
        if (xj > xa && xj > xb) { mx[IX(nmx)] = j; nmx++; }
        if (xj < xa && xj < xb) { mn[IX(nmn)] = j; nmn++; }
    }
    envelope(x, mx, nmx, 1, U, tk, yk, C, D, s, n, T, t);
    envelope(x, mn, nmn, 0, L, tk, yk, C, D, s, n, T, t);
    for (int j = 0; j < n; j++) y[IX(j)] = x[IX(j)] - (U[IX(j)] + L[IX(j)]) * 0.5;
}

/* one thread = one ensemble member of one series */
extern "C" __global__ void emd_members(const double* __restrict__ Y, const double* __restrict__ Z,
        long long z_bstride, const double* __restrict__ ystd, double noise_level,
        int n, int K, int max_sift, int k0, int cm, int B,
        double* out, double* work, int* iwork)
{
    size_t T = (size_t)B * (size_t)cm;
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int b = (int)(t / cm);
    int k = k0 + (int)(t % cm);
    size_t L1 = (size_t)(n + 2) * T;
    double *r = work, *hh = work + L1, *hn = work + 2 * L1, *U = work + 3 * L1, *Lw = work + 4 * L1,
           *yk = work + 5 * L1, *Cw = work + 6 * L1, *Dw = work + 7 * L1, *sw = work + 8 * L1;
    int *mx = iwork, *mn = iwork + L1, *tk = iwork + 2 * L1;
    const double* Yb = Y + (size_t)b * n;
    const double* Zk = Z + (size_t)b * (size_t)z_bstride + (size_t)k * n;
    double sd = ystd[b];
    for (int j = 0; j < n; j++) r[IX(j)] = Yb[j] + (Zk[j] * noise_level) * sd;
    for (int q = 0; q < K - 1; q++) {
        for (int j = 0; j < n; j++) hh[IX(j)] = r[IX(j)];
        double *cur = hh, *nxt = hn;
        for (int it = 0; it < max_sift; it++) {
            sift(cur, nxt, U, Lw, mx, mn, tk, yk, Cw, Dw, sw, n, T, t);
            double* tmp = cur; cur = nxt; nxt = tmp;
        }
        for (int j = 0; j < n; j++) {
            out[((size_t)q * n + j) * T + t] = cur[IX(j)];
            r[IX(j)] = r[IX(j)] - cur[IX(j)];
        }
    }
    for (int j = 0; j < n; j++) out[((size_t)(K - 1) * n + j) * T + t] = r[IX(j)];
}

/* ordered ensemble sum: acc[b, q, j] += member k for k = 0 .. cm-1, in order */
extern "C" __global__ void accumulate(const double* __restrict__ out, double* acc,
                                      int n, int K, int cm, int B)
{
    size_t T = (size_t)B * (size_t)cm;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)B * K * n;
    if (i >= tot) return;
    int b = (int)(i / ((size_t)K * n));
    size_t rem = i % ((size_t)K * n);
    int q = (int)(rem / n), j = (int)(rem % n);
    const double* o = out + ((size_t)q * n + j) * T + (size_t)b * cm;
    double a = acc[i];
    for (int k = 0; k < cm; k++) a = a + o[k];
    acc[i] = a;
}
'''

# =========================================================================
# minimal CUDA driver API + NVRTC through ctypes
# =========================================================================
_P = ctypes.c_void_p


def _find_nvrtc():
    env = os.environ.get('CAUSALDECOMP_NVRTC')
    if env:
        return env
    win = sys.platform.startswith('win')
    pats = ['nvrtc64_*.dll'] if win else ['libnvrtc.so.12', 'libnvrtc.so.1*', 'libnvrtc.so']
    dirs = []
    for v in ('CUDA_HOME', 'CUDA_PATH'):
        if os.environ.get(v):
            dirs += [os.path.join(os.environ[v], 'bin'), os.path.join(os.environ[v], 'lib64')]
    for sp in sys.path:
        dirs += [os.path.join(sp, 'nvidia', 'cuda_nvrtc', 'bin'), os.path.join(sp, 'nvidia', 'cuda_nvrtc', 'lib'),
                 os.path.join(sp, 'torch', 'lib')]
    for d in dirs:
        for p in pats:
            hits = sorted(f for f in glob.glob(os.path.join(d, p)) if 'builtins' not in f)
            if hits:
                return hits[-1]
    if not win:
        f = ctypes.util.find_library('nvrtc')
        if f:
            return f
    raise RuntimeError('NVRTC not found: set CAUSALDECOMP_NVRTC to the nvrtc library, '
                       'load a CUDA module, or pip install nvidia-cuda-nvrtc-cu12')


class _Cuda:
    def __init__(self, device=0):
        win = sys.platform.startswith('win')
        self.cu = ctypes.WinDLL('nvcuda.dll') if win else ctypes.CDLL('libcuda.so.1')
        nv = _find_nvrtc()
        d = os.path.dirname(nv)
        if d:
            # NVRTC opens its builtins library by name at compile time: put its
            # folder on the search path and preload it
            if win:
                os.add_dll_directory(d)
                os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')
            for b in sorted(glob.glob(os.path.join(d, 'nvrtc-builtins64_*.dll' if win else 'libnvrtc-builtins.so*'))):
                try:
                    ctypes.CDLL(b)
                except OSError:
                    pass
        self.nvrtc = ctypes.CDLL(nv)
        self.nvrtc_path = nv
        self._ck(self.cu.cuInit(0))
        dev = ctypes.c_int()
        self._ck(self.cu.cuDeviceGet(ctypes.byref(dev), int(device)))
        self.dev = dev
        ctx = _P()
        self._ck(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev))
        self._ck(self.cu.cuCtxSetCurrent(ctx))
        self.ctx = ctx
        name = ctypes.create_string_buffer(256)
        self._ck(self.cu.cuDeviceGetName(name, 256, dev))
        self.name = name.value.decode()
        major, minor = ctypes.c_int(), ctypes.c_int()
        self._ck(self.cu.cuDeviceGetAttribute(ctypes.byref(major), 75, dev))
        self._ck(self.cu.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev))
        self.cc = major.value * 10 + minor.value
        self.mod, self.k_members, self.k_acc = self._build()

    def _ck(self, r):
        if r != 0:
            s = ctypes.c_char_p()
            self.cu.cuGetErrorString(r, ctypes.byref(s))
            raise RuntimeError(f'CUDA error {r}: {s.value.decode() if s.value else "?"}')

    def _arch(self):
        """Highest PTX target NVRTC supports that does not exceed the device;
        PTX is forward compatible, the driver JIT-compiles it for newer GPUs."""
        n = ctypes.c_int()
        try:
            self.nvrtc.nvrtcGetNumSupportedArchs(ctypes.byref(n))
            arr = (ctypes.c_int * n.value)()
            self.nvrtc.nvrtcGetSupportedArchs(arr)
            sup = sorted(arr)
        except AttributeError:
            sup = [52, 60, 70, 75, 80, 86, 90]
        ok = [a for a in sup if a <= self.cc]
        return ok[-1] if ok else sup[0]

    def _build(self):
        prog = _P()
        src = _SRC.encode()
        r = self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b'causaldecomp_gpu.cu', 0, None, None)
        if r:
            raise RuntimeError(f'nvrtcCreateProgram {r}')
        self.arch = self._arch()
        opts = [b'--fmad=false', f'--gpu-architecture=compute_{self.arch}'.encode(), b'-default-device']
        arr = (ctypes.c_char_p * len(opts))(*opts)
        r = self.nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
        if r:
            sz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
            log = ctypes.create_string_buffer(sz.value)
            self.nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError('NVRTC compile failed:\n' + log.value.decode(errors='replace'))
        sz = ctypes.c_size_t()
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz))
        ptx = ctypes.create_string_buffer(sz.value)
        self.nvrtc.nvrtcGetPTX(prog, ptx)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        self.ptx = ptx.value.decode()
        mod = _P()
        self._ck(self.cu.cuModuleLoadData(ctypes.byref(mod), ptx))
        f1, f2 = _P(), _P()
        self._ck(self.cu.cuModuleGetFunction(ctypes.byref(f1), mod, b'emd_members'))
        self._ck(self.cu.cuModuleGetFunction(ctypes.byref(f2), mod, b'accumulate'))
        return mod, f1, f2

    # memory
    def alloc(self, nbytes):
        p = ctypes.c_uint64()
        self._ck(self.cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(max(int(nbytes), 8))))
        return p

    def free(self, p):
        self.cu.cuMemFree_v2(p)

    def h2d(self, p, a):
        a = np.ascontiguousarray(a)
        self._ck(self.cu.cuMemcpyHtoD_v2(p, a.ctypes.data_as(_P), ctypes.c_size_t(a.nbytes)))

    def d2h(self, a, p):
        self._ck(self.cu.cuMemcpyDtoH_v2(a.ctypes.data_as(_P), p, ctypes.c_size_t(a.nbytes)))

    def zero(self, p, nbytes):
        self._ck(self.cu.cuMemsetD8_v2(p, ctypes.c_ubyte(0), ctypes.c_size_t(int(nbytes))))

    def mem_free(self):
        f, t = ctypes.c_size_t(), ctypes.c_size_t()
        self._ck(self.cu.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t)))
        return f.value, t.value

    def launch(self, fn, nthreads, args, block=128):
        grid = (int(nthreads) + block - 1) // block
        holders = [a if isinstance(a, (ctypes.c_uint64, ctypes.c_int, ctypes.c_double, ctypes.c_longlong))
                   else a for a in args]
        ptrs = (_P * len(holders))(*[ctypes.cast(ctypes.byref(h), _P) for h in holders])
        self._ck(self.cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, None, ptrs, None))

    def sync(self):
        self._ck(self.cu.cuCtxSynchronize())


_CTX = {}


def device(index=0):
    """The (cached) GPU context for device `index` (respects CUDA_VISIBLE_DEVICES)."""
    if index not in _CTX:
        _CTX[index] = _Cuda(index)
    return _CTX[index]


# =========================================================================
# EEMD on the GPU
# =========================================================================
def _bytes_per_thread(n, K):
    return 9 * (n + 2) * 8 + 3 * (n + 2) * 4 + K * n * 8


def eemd_batch(series, noise_level, ne, num_imf=0, max_sift=10, seed=1, noise=None,
               dev=0, mem_fraction=0.6, block=128):
    """EEMD of several equal-length series at once; each result identical to
    _engine.eemd(series[i], noise_level, ne, num_imf, max_sift, seed).
    Returns an array (B, numImf, n) - MATLAB eemd's orientation per series.

    noise: None = MATLAB's randn('seed',1) noise shared by every series (what
    eemd.m does); or an array (B, ne, n) of per-series standard normals
    (sensitivity analyses only)."""
    Ys = np.ascontiguousarray(np.asarray(series, float))
    if Ys.ndim == 1:
        Ys = Ys[None]
    B, n = Ys.shape
    K = E._num_imf(n, num_imf)
    if noise_level == 0:
        return np.stack([E._emd(np.ascontiguousarray(y), K, int(max_sift)).T.copy() for y in Ys])
    if noise is None:
        Z = E._ensemble_noise(n, int(ne), seed); zb = 0
    else:
        Z = np.ascontiguousarray(np.asarray(noise, float))
        if Z.shape != (B, int(ne), n):
            raise ValueError(f'noise must be ({B}, {int(ne)}, {n})')
        zb = int(ne) * n
    sd = np.array([E.matlab_std(y) for y in Ys])
    cu = device(dev)
    free, _ = cu.mem_free()
    budget = int(free * mem_fraction) - Z.nbytes - Ys.nbytes - B * K * n * 8
    bpt = _bytes_per_thread(n, K)
    max_threads = max(1, budget // bpt)
    G = B if B * min(ne, 32) <= max_threads else max(1, max_threads // min(ne, 32))
    out_all = np.empty((B, K, n))
    dZ = cu.alloc(Z.nbytes); cu.h2d(dZ, Z)
    try:
        for g0 in range(0, B, G):
            Yg = Ys[g0:g0 + G]; Bg = len(Yg)
            cm = int(min(ne, max(1, max_threads // Bg)))
            T = Bg * cm
            dY = cu.alloc(Yg.nbytes); cu.h2d(dY, Yg)
            dS = cu.alloc(Bg * 8); cu.h2d(dS, sd[g0:g0 + G])
            dacc = cu.alloc(Bg * K * n * 8); cu.zero(dacc, Bg * K * n * 8)
            dout = cu.alloc(K * n * T * 8)
            dwork = cu.alloc(9 * (n + 2) * T * 8)
            diw = cu.alloc(3 * (n + 2) * T * 4)
            zoff = ctypes.c_uint64(dZ.value + (g0 * zb * 8 if zb else 0))
            try:
                for k0 in range(0, int(ne), cm):
                    c = int(min(cm, ne - k0)); Tc = Bg * c
                    cu.launch(cu.k_members, Tc,
                              [dY, zoff, ctypes.c_longlong(zb), dS, ctypes.c_double(float(noise_level)),
                               ctypes.c_int(n), ctypes.c_int(K), ctypes.c_int(int(max_sift)), ctypes.c_int(k0),
                               ctypes.c_int(c), ctypes.c_int(Bg), dout, dwork, diw], block)
                    cu.launch(cu.k_acc, Bg * K * n,
                              [dout, dacc, ctypes.c_int(n), ctypes.c_int(K), ctypes.c_int(c), ctypes.c_int(Bg)], 256)
                cu.sync()
                acc = np.empty((Bg, K, n)); cu.d2h(acc, dacc)
            finally:
                for p in (dY, dS, dacc, dout, dwork, diw):
                    cu.free(p)
            out_all[g0:g0 + Bg] = acc / ne          # eemd.m: acc / ne, element by element
    finally:
        cu.free(dZ)
    return out_all


def eemd(y, noise_level, ne, num_imf=0, max_sift=10, seed=1, dev=0):
    """Drop-in for causaldecomp.eemd on the GPU; returns (numImf, n)."""
    return eemd_batch([y], noise_level, ne, num_imf, max_sift, seed, dev=dev)[0]


# =========================================================================
# causal decomposition, batched over pairs
# =========================================================================
def _post(s1, s2, imfs1, imfs2, rimfs1, rimfs2, return_details):
    """causal_decomposition.m after the decompositions - the same NumPy code
    as _engine.causal_decomposition, so the CPU and GPU paths share it bit for bit."""
    imfsize = imfs1.shape[1] - 1
    ps, pd = E.phasefcimf(imfs1, imfs2)
    v1 = E.nvar(imfs1); v2 = E.nvar(imfs2)
    w = v1 * v2
    p12 = np.zeros(imfsize); p21 = np.zeros(imfsize)
    ps12_all = np.zeros((imfsize, imfsize)); ps21_all = np.zeros((imfsize, imfsize))
    for i in range(imfsize):
        ps12, _ = E.phasefcimf(imfs1, rimfs2[i])
        ps21, _ = E.phasefcimf(rimfs1[i], imfs2)
        ps12_all[i] = ps12; ps21_all[i] = ps21
        p12[i] = math.sqrt(np.sum(w * (ps12 - ps) ** 2) / np.sum(w))
        p21[i] = math.sqrt(np.sum(w * (ps21 - ps) ** 2) / np.sum(w))
    cm = np.zeros((imfsize, 4))
    for i in range(imfsize):
        alpha = 1.0 if (p12[i] < 0.05 and p21[i] < 0.05) else 0.0
        den = 2 * alpha + p12[i] + p21[i]
        cm[i] = [(alpha + p12[i]) / den, (alpha + p21[i]) / den, p12[i], p21[i]]
    if return_details:
        return cm, dict(imfs1=imfs1, imfs2=imfs2, ps=ps, pd=pd, v1=v1, v2=v2, ps12=ps12_all, ps21=ps21_all)
    return cm


# ---- batched post-processing ------------------------------------------------
# The same arithmetic as _engine.phasefcimf / pscoherence, applied to whole
# batches: every IMF's unwrapped phase is computed ONCE (the engine recomputes
# the phases of imfs1 and imfs2 in each of its 1 + 2(K-1) phasefcimf calls), and
# FFT / unwrap / exp / sum run as a few array calls over (pairs, IMFs, n).
# Checked bit-identical to the per-column engine code: FFT, ifft, unwrap, angle,
# exp and the complex sum along the last (contiguous) axis agree element for
# element; the vectorised np.abs does NOT (38% of values differ in the last bit
# from Python's abs on a complex scalar), so the final abs and angle of the few
# coherence values per pair are taken exactly as the engine takes them.
def _hilbert_mult(n):
    hh = np.zeros(n)
    if n % 2 == 0:
        hh[0] = 1.0
        hh[1:n // 2] = 2.0
        hh[n // 2] = 1.0
    else:
        hh[0] = 1.0
        hh[1:(n + 1) // 2] = 2.0
    return hh


def _phases(A, max_elems=25_000_000):
    """A: (..., m, n) real, rows contiguous -> np.unwrap(np.angle(hilbert(row))) per row."""
    A = np.ascontiguousarray(A)
    n = A.shape[-1]
    hh = _hilbert_mult(n)
    flat = A.reshape(-1, n)
    out = np.empty(flat.shape)
    step = max(1, max_elems // n)
    for r0 in range(0, flat.shape[0], step):
        blk = flat[r0:r0 + step]
        out[r0:r0 + step] = np.unwrap(np.angle(np.fft.ifft(np.fft.fft(blk, axis=-1) * hh, axis=-1)), axis=-1)
    return out.reshape(A.shape)


def _coherence(Pa, Pb):
    """pscoherence(Pa - Pb) along the last axis (broadcasting) -> (psi, pdi)."""
    n = Pa.shape[-1]
    pcv = np.sum(np.exp(1j * (Pa - Pb)), axis=-1) / n
    flat = pcv.ravel()
    psi = np.array([abs(v) for v in flat]).reshape(pcv.shape)              # engine: abs(pcv)
    pdi = np.array([np.angle(v) / np.pi * 180.0 for v in flat]).reshape(pcv.shape)
    return psi, pdi


def _post_batch(S1, S2, F1, F2, R1, R2, return_details):
    """S1, S2 (P, n) normalised series; F1, F2 (P, K, n) their EEMDs (MATLAB
    orientation, residue last); R1, R2 (P, K-1, K, n) the EEMDs of S - IMF_i.
    Returns the list of causal matrices (and details), as _engine does."""
    P1 = _phases(F1[:, :-1, :]); P2 = _phases(F2[:, :-1, :])                 # (P, K-1, n)
    Q1 = _phases(R1[:, :, :-1, :]); Q2 = _phases(R2[:, :, :-1, :])           # (P, K-1, K-1, n)
    PS, PD = _coherence(P1, P2)                                              # (P, K-1)
    PS12, _ = _coherence(P1[:, None], Q2)                                    # (P, i, K-1)
    PS21, _ = _coherence(Q1, P2[:, None])
    out = []
    imfsize = F1.shape[1] - 1
    for p in range(len(S1)):
        imfs1, imfs2 = F1[p].T, F2[p].T                                      # (n, numImf)
        ps = PS[p]
        v1 = E.nvar(imfs1); v2 = E.nvar(imfs2)
        w = v1 * v2
        p12 = np.zeros(imfsize); p21 = np.zeros(imfsize)
        for i in range(imfsize):
            ps12 = PS12[p, i]; ps21 = PS21[p, i]
            p12[i] = math.sqrt(np.sum(w * (ps12 - ps) ** 2) / np.sum(w))
            p21[i] = math.sqrt(np.sum(w * (ps21 - ps) ** 2) / np.sum(w))
        cm = np.zeros((imfsize, 4))
        for i in range(imfsize):
            alpha = 1.0 if (p12[i] < 0.05 and p21[i] < 0.05) else 0.0
            den = 2 * alpha + p12[i] + p21[i]
            cm[i] = [(alpha + p12[i]) / den, (alpha + p21[i]) / den, p12[i], p21[i]]
        if return_details:
            out.append((cm, dict(imfs1=imfs1, imfs2=imfs2, ps=ps.copy(), pd=PD[p].copy(), v1=v1, v2=v2,
                                 ps12=PS12[p].copy(), ps21=PS21[p].copy())))
        else:
            out.append(cm)
    return out


def _gpu_stage(S1, S2, rnoise, ne, dev, kw):
    """Both EEMD rounds for a block of equal-length pairs."""
    Pn, n = S1.shape
    first = eemd_batch(np.concatenate([S1, S2]), rnoise, ne, dev=dev, **kw)  # (2P, K, n)
    F1, F2 = first[:Pn], first[Pn:]
    K1 = first.shape[1] - 1
    Rin1 = S1[:, None, :] - F1[:, :K1, :]                                    # engine: s1 - imfs1[:, i]
    Rin2 = S2[:, None, :] - F2[:, :K1, :]
    second = eemd_batch(np.concatenate([Rin1.reshape(-1, n), Rin2.reshape(-1, n)]), rnoise, ne, dev=dev, **kw)
    K = second.shape[1]
    R1 = second[:Pn * K1].reshape(Pn, K1, K, n)
    R2 = second[Pn * K1:].reshape(Pn, K1, K, n)
    return F1, F2, R1, R2


def causal_decomposition_batch(pairs, rnoise, nensemble, return_details=False, dev=0,
                               block=None, post_threads=None, **kw):
    """causal_decomposition(s1, s2, rnoise, nensemble) for many pairs; pairs of
    equal length share GPU launches. Returns a list in the input order, each
    identical to the CPU engine's result.

    block: pairs per GPU stage (default: all pairs of a length at once, or 128
    when there are more). While the GPU computes block k+1, CPU threads
    post-process block k (post_threads, default: CPUs available - 1, at least 1)."""
    from concurrent.futures import ThreadPoolExecutor
    pairs = [(E._normalise(np.asarray(a, float)), E._normalise(np.asarray(b, float))) for a, b in pairs]
    ne = nensemble if rnoise > 0 else 1
    out = [None] * len(pairs)
    by_n = {}
    for i, (a, b) in enumerate(pairs):
        by_n.setdefault(len(a), []).append(i)
    if post_threads is None:
        try:
            ncpu = len(os.sched_getaffinity(0))
        except AttributeError:
            ncpu = os.cpu_count() or 2
        post_threads = max(1, ncpu - 1)
    jobs = []
    with ThreadPoolExecutor(max_workers=post_threads) as ex:
        for n, idx in by_n.items():
            bs = block or (len(idx) if len(idx) <= 128 else 128)
            for b0 in range(0, len(idx), bs):
                ii = idx[b0:b0 + bs]
                S1 = np.stack([pairs[i][0] for i in ii]); S2 = np.stack([pairs[i][1] for i in ii])
                F1, F2, R1, R2 = _gpu_stage(S1, S2, rnoise, ne, dev, kw)
                jobs.append((ii, ex.submit(_post_batch, S1, S2, F1, F2, R1, R2, return_details)))
        for ii, f in jobs:
            for i, r in zip(ii, f.result()):
                out[i] = r
    return out


def causal_decomposition(s1, s2, rnoise, nensemble, return_details=False, dev=0):
    """Drop-in for causaldecomp.causal_decomposition on the GPU."""
    return causal_decomposition_batch([(s1, s2)], rnoise, nensemble, return_details, dev=dev)[0]


# =========================================================================
# verification and benchmark
# =========================================================================
def verify(dev=0, quick=False):
    from . import verify as V
    F = V.Reference()
    RN, NE = F.scalar('rnoise'), int(F.scalar('nensemble'))
    cu = device(dev)
    print(f'causaldecomp GPU verification on {cu.name} (sm_{cu.cc}, PTX compute_{cu.arch}, NVRTC {os.path.basename(cu.nvrtc_path)})')
    print(f'  noise source: {E.noise_source(20000)}')
    names = F.names('single_names')
    if quick:
        names = [x for x in names if x in ('didi', 'para', 'wolf', 'lynx', 'ar190a_x', 'ar600a_x')]
    ok = True
    by_n = {}
    for nm in names:
        by_n.setdefault(len(F['x_' + nm]), []).append(nm)
    for n, nms in sorted(by_n.items()):
        G = eemd_batch([F['x_' + nm] for nm in nms], RN, NE, dev=dev)
        for nm, g in zip(nms, G):
            d = float(np.abs(g - F['EEMD_' + nm]).max())
            ok &= d == 0.0
            print(f'  [{"OK" if d == 0 else "FAIL"}] EEMD {nm:10s} n={n:4d}  max|GPU - MATLAB| {d:.1e}')
    pn = F.names('pair_names')
    if quick:
        pn = [p for p in pn if p in ('DIDIPARA', 'wolf_moose', 'lynx_hare', 'ar190a')]
    res = causal_decomposition_batch([(F['a_' + p], F['b_' + p]) for p in pn], RN, NE, return_details=True, dev=dev)
    for p, (cm, D) in zip(pn, res):
        cpu = E.causal_decomposition(F['a_' + p], F['b_' + p], RN, NE)
        dv = max(np.abs(D['v1'] - F['V1_' + p]).max(), np.abs(D['v2'] - F['V2_' + p]).max())
        same = np.array_equal(cm, cpu)
        dm = float(np.abs(cm - F['CM_' + p]).max())
        ok &= (dv == 0.0) and same and dm <= V.ROUNDING
        print(f'  [{"OK" if (dv == 0 and same and dm <= V.ROUNDING) else "FAIL"}] pair {p:11s} variances vs MATLAB {dv:.1e}  '
              f'causal matrix identical to CPU engine: {same}  vs MATLAB {dm:.1e}')
    print('RESULT: ' + ('GPU path IDENTICAL to the original MATLAB at the IMF level, and to the CPU engine.' if ok
                        else 'MISMATCH - do not use the GPU path.'))
    return ok


def bench(n=600, pairs=4, ne=1000, dev=0):
    rng = np.random.default_rng(0)
    P = [(np.cumsum(rng.standard_normal(n)), np.cumsum(rng.standard_normal(n))) for _ in range(pairs)]
    E.causal_decomposition(P[0][0][:64], P[0][1][:64], 0.35, 10)      # JIT warm-up
    causal_decomposition_batch([(P[0][0][:64], P[0][1][:64])], 0.35, 10, dev=dev)
    t = time.time(); cpu = E.causal_decomposition(P[0][0], P[0][1], 0.35, ne); tc = time.time() - t
    t = time.time(); g = causal_decomposition_batch(P, 0.35, ne, dev=dev); tg = time.time() - t
    same = np.array_equal(g[0], cpu)
    cu = device(dev)
    print(f'{cu.name}: n={n}, ne={ne}. CPU engine (1 core) {tc:.1f} s per pair; GPU {tg:.1f} s for {pairs} pairs '
          f'= {tg / pairs:.2f} s per pair  -> {tc / (tg / pairs):.1f}x one core. Identical to CPU: {same}')
    return tc, tg / pairs


if __name__ == '__main__':
    a = sys.argv[1:]
    dev = int(a[a.index('--device') + 1]) if '--device' in a else 0
    if '--bench' in a:
        i = a.index('--bench')
        n = int(a[i + 1]) if len(a) > i + 1 and a[i + 1].isdigit() else 600
        bench(n, int(a[a.index('--pairs') + 1]) if '--pairs' in a else 4, dev=dev)
    else:
        sys.exit(0 if verify(dev, quick='--quick' in a) else 1)
