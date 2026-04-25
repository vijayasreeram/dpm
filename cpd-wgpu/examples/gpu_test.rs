use cpd_wgpu::{ComputePipeline, GpuNode, GpuElement};
use pollster::block_on;

fn main() {
    println!("Initializing GPU compute pipeline...");
    let pipeline = block_on(ComputePipeline::new()).expect("Failed to create WGPU pipeline");

    // Create some dummy nodes to represent a simple tetrahedron
    let mut nodes = vec![
        GpuNode {
            initial_position: [0.0, 0.0, 0.0, 0.0],
            position: [0.0, 0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0, 0.0],
            mass: 1.0,
            _padding: [0.0; 3],
        },
        GpuNode {
            initial_position: [1.0, 0.0, 0.0, 0.0],
            position: [1.1, 0.0, 0.0, 0.0], // Slightly deformed
            velocity: [0.0, 0.0, 0.0, 0.0],
            mass: 1.0,
            _padding: [0.0; 3],
        },
        GpuNode {
            initial_position: [0.0, 1.0, 0.0, 0.0],
            position: [0.0, 1.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0, 0.0],
            mass: 1.0,
            _padding: [0.0; 3],
        },
        GpuNode {
            initial_position: [0.0, 0.0, 1.0, 0.0],
            position: [0.0, 0.0, 1.0, 0.0],
            velocity: [0.0, 0.0, 0.0, 0.0],
            mass: 1.0,
            _padding: [0.0; 3],
        },
    ];

    // Create a dummy element connecting these 4 nodes
    let elements = vec![
        GpuElement {
            node_indices: [0, 1, 2, 3],
            stress_col0: [1.0, 0.0, 0.0, 0.0], // Identity stress matrix for test
            stress_col1: [0.0, 1.0, 0.0, 0.0],
            stress_col2: [0.0, 0.0, 1.0, 0.0],
            is_broken: 0,
            _padding: [0; 3],
        }
    ];

    println!("Executing compute shader...");
    let element_node_forces = pipeline.execute(&nodes, &elements);

    // Scatter step: accumulate the forces back to the nodes on the CPU
    // The shader outputs 4 forces per element (one for each node in the tetrahedron)
    println!("Accumulating forces...");
    let mut node_forces = vec![[0.0, 0.0, 0.0]; nodes.len()];

    for (element_idx, element) in elements.iter().enumerate() {
        for local_node_idx in 0..4 {
            let global_node_idx = element.node_indices[local_node_idx] as usize;
            let force = element_node_forces[element_idx * 4 + local_node_idx];
            
            node_forces[global_node_idx][0] += force[0];
            node_forces[global_node_idx][1] += force[1];
            node_forces[global_node_idx][2] += force[2];
        }
    }

    println!("Simulation tick complete! Node forces:");
    for (i, force) in node_forces.iter().enumerate() {
        println!("Node {}: {:?}", i, force);
    }
}
