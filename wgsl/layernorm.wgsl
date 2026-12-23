// Reference WebGPU WGSL compute shader for deterministic LayerNorm.
// Matches `det_sqrt_f64` (12 Newton-Raphson iterations) and `layer_norm_step`
// in `gpu_kernels.isr`:
//   gamma * ((x - mean) / det_sqrt(variance + eps, 12)) + beta
// Core WGSL uses IEEE-754 f32 (avoiding non-portable hardware inverseSqrt).

struct LayerNormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: LayerNormParams;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

fn det_sqrt(x: f32) -> f32 {
    if (x <= 0.0) {
        return 0.0;
    }
    var g: f32 = x;
    if (g < 1.0) {
        g = 1.0;
    }
    for (var i: u32 = 0u; i < 12u; i = i + 1u) {
        g = 0.5 * (g + x / g);
    }
    return g;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row: u32 = gid.x;
    if (row >= params.rows) {
        return;
    }

    let base: u32 = row * params.cols;
    let cols_f: f32 = f32(params.cols);

    // Pass 1: sequential row mean
    var sum: f32 = 0.0;
    for (var c: u32 = 0u; c < params.cols; c = c + 1u) {
        sum = sum + X[base + c];
    }
    let mean: f32 = sum / cols_f;

    // Pass 2: sequential row variance
    var var_sum: f32 = 0.0;
    for (var c: u32 = 0u; c < params.cols; c = c + 1u) {
        let diff: f32 = X[base + c] - mean;
        var_sum = var_sum + diff * diff;
    }
    let variance: f32 = var_sum / cols_f;
    let std: f32 = det_sqrt(variance + params.eps);

    // Pass 3: elementwise affine normalization
    for (var c: u32 = 0u; c < params.cols; c = c + 1u) {
        let norm: f32 = (X[base + c] - mean) / std;
        Y[base + c] = gamma[c] * norm + beta[c];
    }
}
