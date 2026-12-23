// Reference WebGPU WGSL compute shader for deterministic ReLU activation.
// Matches `relu_f64` in `gpu_kernels.isr`:
//   if (x > 0.0) { return x; } return 0.0;
// Core WGSL uses IEEE-754 f32.

struct ReluParams {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: ReluParams;
@group(0) @binding(1) var<storage, read> input_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_buf: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx: u32 = gid.x;
    if (idx >= params.len) {
        return;
    }

    let x: f32 = input_buf[idx];
    if (x > 0.0) {
        output_buf[idx] = x;
    } else {
        output_buf[idx] = 0.0;
    }
}
