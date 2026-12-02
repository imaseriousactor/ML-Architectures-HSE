#if USE_DOUBLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif

#ifndef TS
#define TS 16
#endif

__kernel void binary_kernel(const __global TYPE *a, const __global TYPE *b,
                            __global TYPE *c, ulong n, int op) {
  const size_t id = get_global_id(0);
  if (id < n) {
    switch (op) {
      case 0: c[id] = a[id] + b[id]; break;
      case 1: c[id] = a[id] - b[id]; break;
      case 2: c[id] = a[id] * b[id]; break;
      case 3: c[id] = a[id] / b[id]; break;
    }
  }
}

__kernel void activation_kernel(const __global TYPE *in, __global REAL *out,
                                ulong n, int act) {
  const size_t id = get_global_id(0);
  if (id < n) {
    const REAL x = (REAL)in[id];
    if (act == 0) {
      out[id] = x / ((REAL)1 + exp(-x));
    } else if (x < (REAL)-10) {
      out[id] = (REAL)0;
    } else if (x > (REAL)10) {
      out[id] = x;
    } else {
      const REAL k = (REAL)0.7978845608028654;
      out[id] = (REAL)0.5 * x * ((REAL)1 +
          tanh(k * (x + (REAL)0.044715 * x * x * x)));
    }
  }
}

ACC block_reduce(ACC val, __local ACC *s) {
  const size_t lid = get_local_id(0);
  s[lid] = val;

  barrier(CLK_LOCAL_MEM_FENCE);
  for (size_t stride = get_local_size(0) / 2; stride > 0; stride /= 2) {
    if (lid < stride) s[lid] += s[lid + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  return s[0];
}

#define REDUCE_PASS(NAME, INPUT) \
__kernel void NAME(const __global INPUT *data, __global ACC *partials, \
                  ulong n, __local ACC *s) { \
  ACC val = 0; \
  for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) \
    val += (ACC)data[i]; \
  val = block_reduce(val, s); \
  if (get_local_id(0) == 0) partials[get_group_id(0)] = val; \
}

REDUCE_PASS(reduce_first, TYPE)
REDUCE_PASS(reduce_pass, ACC)

__kernel void naive_gemm(ulong M, ulong N, ulong K, const __global TYPE *A,
                         const __global TYPE *B, __global TYPE *C) {
  const size_t row = get_global_id(0);
  const size_t col = get_global_id(1);

  if (row >= M || col >= N)
    return;

  TYPE acc = 0;
  for (size_t x = 0; x < K; ++x)
    acc += A[row * K + x] * B[x * N + col];

  C[row * N + col] = acc;
}

__kernel void tiled_gemm(ulong M, ulong N, ulong K, const __global TYPE *A,
                         const __global TYPE *B, __global TYPE *C) {
  const size_t row = get_local_id(0);
  const size_t col = get_local_id(1);
  const size_t baseRow = TS * get_group_id(0);
  const size_t baseCol = TS * get_group_id(1);

  __local TYPE Asub[TS][TS];
  __local TYPE Bsub[TS][TS];

  TYPE acc = 0;

  const size_t numTiles = (K + TS - 1) / TS;

  for (size_t t = 0; t < numTiles; ++t) {
    Asub[row][col] = (baseRow + row < M && t * TS + col < K)
        ? A[(baseRow + row) * K + t * TS + col] : (TYPE)0;
    Bsub[row][col] = (t * TS + row < K && baseCol + col < N)
        ? B[(t * TS + row) * N + baseCol + col] : (TYPE)0;

    barrier(CLK_LOCAL_MEM_FENCE);

    for (size_t x = 0; x < TS; ++x)
      acc += Asub[row][x] * Bsub[x][col];

    barrier(CLK_LOCAL_MEM_FENCE);
  }

  if (baseRow + row < M && baseCol + col < N)
    C[(baseRow + row) * N + baseCol + col] = acc;
}
