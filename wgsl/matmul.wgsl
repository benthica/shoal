// Reference WebGPU WGSL compute shader for deterministic matrix multiplication.
// Matches indexing and sequential left-to-right accumulation in `gpu_kernels.isr`:
//   A[row * K + i], B[i * N + col], C[row * N + col]
//   acc = acc + a * b (no FMA reassociation; core WGSL uses IEEE-754 f32).

struct MatmulParams {
    M: u32,
    K: u32,
    N: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: MatmulParams;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row: u32 = gid.y;
    let col: u32 = gid.x;
    if (row >= params.M || col >= params.N) {
        return;
    }

    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < params.K; i = i + 1u) {
        let a_idx: u32 = row * params.K + i;
        let b_idx: u32 = i * params.N + col;
        let prod: f32 = A[a_idx] * B[b_idx];
        acc = acc + prod;
    }

    let c_idx: u32 = row * params.N + col;
    C[c_idx] = acc;
}
