// Compute shader for DPM force calculation
struct GpuNode {
    initial_position: vec4<f32>, // vec3 padded to vec4 for alignment
    position: vec4<f32>,
    velocity: vec4<f32>,
    mass: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

struct GpuElement {
    node_indices: vec4<u32>, // a, b, c, d
    stress_col0: vec4<f32>,  // Matrix columns padded for alignment
    stress_col1: vec4<f32>,
    stress_col2: vec4<f32>,
    is_broken: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> nodes: array<GpuNode>;
@group(0) @binding(1) var<storage, read> elements: array<GpuElement>;
@group(0) @binding(2) var<storage, read_write> forces: array<vec4<f32>>;

fn inverse3x3(m: mat3x3<f32>) -> mat3x3<f32> {
    let cross01 = cross(m[0], m[1]);
    let cross12 = cross(m[1], m[2]);
    let cross20 = cross(m[2], m[0]);
    let invDet = 1.0 / dot(m[2], cross01);

    return mat3x3<f32>(
        cross12.x * invDet, cross20.x * invDet, cross01.x * invDet,
        cross12.y * invDet, cross20.y * invDet, cross01.y * invDet,
        cross12.z * invDet, cross20.z * invDet, cross01.z * invDet
    );
}

fn determinant3x3(m: mat3x3<f32>) -> f32 {
    return dot(m[0], cross(m[1], m[2]));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= arrayLength(&elements)) {
        return;
    }

    let element = elements[idx];
    if (element.is_broken == 1u) {
        return;
    }

    let n0 = nodes[element.node_indices.x];
    let n1 = nodes[element.node_indices.y];
    let n2 = nodes[element.node_indices.z];
    let n3 = nodes[element.node_indices.w];

    let r_ba = n1.initial_position.xyz - n0.initial_position.xyz;
    let r_ca = n2.initial_position.xyz - n0.initial_position.xyz;
    let r_da = n3.initial_position.xyz - n0.initial_position.xyz;
    let r = mat3x3<f32>(r_ba, r_ca, r_da);
    
    let volume = abs(determinant3x3(r)) / 6.0;
    let h = inverse3x3(r);

    let d_ba = n1.position.xyz - n0.position.xyz;
    let d_ca = n2.position.xyz - n0.position.xyz;
    let d_da = n3.position.xyz - n0.position.xyz;
    let d = mat3x3<f32>(d_ba, d_ca, d_da);

    let f_mat = d * h;
    
    // Reconstruct stress matrix from vec4s
    let stress = mat3x3<f32>(
        element.stress_col0.xyz,
        element.stress_col1.xyz,
        element.stress_col2.xyz
    );

    let p = f_mat * stress;
    
    // The columns of H correspond to the shape function gradients for nodes B, C, D
    let force_b = -volume * (p * h[0]);
    let force_c = -volume * (p * h[1]);
    let force_d = -volume * (p * h[2]);
    // Force on node A is the negative sum of forces on B, C, and D
    let force_a = -(force_b + force_c + force_d);

    // In a real WebGPU implementation, we would use atomicAdd here on an array of atomic<i32> 
    // using fixed-point math, or write to a sparse buffer for parallel reduction.
    // For this prototype, we output the 4 forces to the forces buffer sequentially.
    forces[idx * 4 + 0] = vec4<f32>(force_a, 0.0);
    forces[idx * 4 + 1] = vec4<f32>(force_b, 0.0);
    forces[idx * 4 + 2] = vec4<f32>(force_c, 0.0);
    forces[idx * 4 + 3] = vec4<f32>(force_d, 0.0);
}
