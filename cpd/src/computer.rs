use super::{
    boundary_average::ForceAndDisplacement, boundary_condition::BoundaryCondition, config::Config,
    element::Element, node, BoundaryAverage, BoundaryInfo, ExportData, Matrix3, Node,
    TimeSeriesValue, TimeStampedValue,
};
use cgal::{triangulation, BoundaryId};
use fxhash::{FxHashMap, FxHashSet};
use nalgebra::Vector3;
use rayon::prelude::*;
use std::{
    cmp::Ordering,
    fmt::Debug,
    time::{Duration, Instant},
};

#[derive(Debug)]
pub struct Unconfigured;

#[derive(Debug)]
pub struct InProgress {
    steps: u128,
    iterations: u128,
    runtime: Option<Duration>,
    config: Box<Config>,
}

#[derive(Debug)]
pub struct Done {
    steps: u128,
    iterations: u128,
    runtime: Option<Duration>,
    config: Box<Config>,
}

#[sealed::sealed]
pub trait State {
    fn iterations(&self) -> u128;
    fn runtime(&self) -> Option<Duration>;
    fn time_elapsed(&self) -> f32;
    fn config(&self) -> Option<&Config>;
}

#[sealed::sealed]
impl State for Unconfigured {
    fn iterations(&self) -> u128 {
        0
    }

    fn runtime(&self) -> Option<Duration> {
        Some(Duration::ZERO)
    }

    fn time_elapsed(&self) -> f32 {
        0.0
    }

    fn config(&self) -> Option<&Config> {
        None
    }
}

#[sealed::sealed]
impl State for InProgress {
    fn iterations(&self) -> u128 {
        self.iterations
    }

    fn runtime(&self) -> Option<Duration> {
        self.runtime
    }

    fn time_elapsed(&self) -> f32 {
        self.config.time_delta().as_secs_f32() * self.iterations as f32
    }

    fn config(&self) -> Option<&Config> {
        Some(&self.config)
    }
}

#[sealed::sealed]
impl State for Done {
    fn iterations(&self) -> u128 {
        self.iterations
    }

    fn runtime(&self) -> Option<Duration> {
        self.runtime
    }

    fn time_elapsed(&self) -> f32 {
        self.config.duration().as_secs_f32()
    }

    fn config(&self) -> Option<&Config> {
        Some(&self.config)
    }
}

#[derive(Debug)]
pub struct Computer<S: State> {
    nodes: Box<[Node]>,
    elements: Box<[Element]>,
    state: S,
    boundary_infos: FxHashMap<BoundaryId, BoundaryInfo>,
    data_recorded_boundary: Option<(FxHashSet<usize>, BoundaryAverage)>,
}

impl<S: State> Computer<S> {
    fn min_max_stress(&self) -> (Matrix3<f32>, Matrix3<f32>) {
        let iter = || self.elements.iter().map(Element::stress).copied();
        iter().zip(iter()).par_bridge().reduce(
            || (Matrix3::from_element(f32::MAX), Matrix3::zeros()),
            |a, b| (a.0.zip_map(&b.0, f32::min), a.1.zip_map(&b.1, f32::max)),
        )
    }

    pub fn iterations(&self) -> u128 {
        self.state.iterations()
    }

    pub fn runtime(&self) -> Option<Duration> {
        self.state.runtime()
    }

    pub fn record_stress_data(&mut self, index: usize) {
        let time_stamp = self.state.time_elapsed();
        let element = &mut self.elements[index];
        element.stress_time_series = TimeSeriesValue::Series(vec![TimeStampedValue {
            time_stamp,
            value: *element.stress(),
        }]);
    }

    pub fn stop_recording_stress_data(&mut self, index: usize) {
        let element = &mut self.elements[index];
        element.stress_time_series = TimeSeriesValue::Single(*element.stress());
    }

    pub fn record_vertex_position(&mut self, index: usize) {
        let time_stamp = self.state.time_elapsed();
        let node = &mut self.nodes[index];
        node.position_time_series = TimeSeriesValue::Series(vec![TimeStampedValue {
            time_stamp,
            value: *node.position(),
        }]);
    }

    pub fn stop_recording_vertex_position(&mut self, index: usize) {
        self.nodes[index].position_time_series =
            TimeSeriesValue::Single(*self.nodes[index].position());
    }

    pub fn record_boundary_data(&mut self, id: BoundaryId) {
        let info = &self.boundary_infos[&id];
        let data = match info.boundary_condition {
            BoundaryCondition::Free => BoundaryAverage::ForceAndDisplacement(vec![]),
            BoundaryCondition::Force(_) => BoundaryAverage::Displacement(vec![]),
            BoundaryCondition::Displacement(_) => BoundaryAverage::Force(vec![]),
        };
        self.data_recorded_boundary = Some((info.node_indices.clone(), data));
    }

    pub fn stop_recording_boundary_data(&mut self) {
        self.data_recorded_boundary = None;
    }

    fn reset_boundary_data(&mut self) {
        if let Some((_, data)) = &mut self.data_recorded_boundary {
            data.reset();
        }
    }

    pub fn export_data(&self) -> ExportData {
        let (min_stress, max_stress) = self.min_max_stress();
        ExportData {
            nodes: self.nodes.clone(),
            elements: self.elements.clone(),
            boundary_infos: self.boundary_infos.clone(),
            boundary_average_data: self
                .data_recorded_boundary
                .as_ref()
                .map(|(_, data)| data.clone()),
            config: self.state.config().copied(),
            iterations: self.iterations(),
            min_stress,
            max_stress,
        }
    }
}

fn apply_config(
    mut nodes: Box<[Node]>,
    initial_density: f32,
    config: Config,
    reset: bool,
) -> (Box<[Node]>, InProgress) {
    let scale = config.material_props().bulk_props().density() / initial_density;
    nodes.par_iter_mut().for_each(|node| {
        node.scale_mass(scale);
        if reset {
            node.reset();
        }
    });
    (
        nodes,
        InProgress {
            steps: config.duration().as_nanos() / config.time_delta().as_nanos(),
            iterations: 0,
            runtime: Some(Duration::ZERO),
            config: Box::new(config),
        },
    )
}

impl Computer<Unconfigured> {
    pub fn configure(self, config: Config) -> Computer<InProgress> {
        let (nodes, state) = apply_config(self.nodes, 1.0, config, false);
        Computer {
            nodes,
            state,
            elements: self.elements,
            boundary_infos: self.boundary_infos,
            data_recorded_boundary: self.data_recorded_boundary,
        }
    }
}

fn delaunay_deformation_tensor(
    d_ba: &Vector3<f32>,
    d_ca: &Vector3<f32>,
    d_da: &Vector3<f32>,
    r_ba: &Vector3<f32>,
    r_ca: &Vector3<f32>,
    r_da: &Vector3<f32>,
) -> Matrix3<f32> {
    let d = Matrix3::from_columns(&[*d_ba, *d_ca, *d_da]);
    let r = Matrix3::from_columns(&[*r_ba, *r_ca, *r_da]);
    d * r.try_inverse().expect("Malformed delaunay configuration")
}

fn green_lagrange_strain_tensor(f: &Matrix3<f32>) -> Matrix3<f32> {
    let c: Matrix3<f32> = f.transpose() * f;
    (c - Matrix3::identity()) / 2.0
}

fn strain_energy(stress: &Matrix3<f32>, strain: &Matrix3<f32>) -> f32 {
    stress.component_mul(strain).sum() / 2.0
}

fn update_element(time_stamp: f32, element: &mut Element, config: &Config, nodes: [&Node; 4]) {
    element.strain = {
        let r_ba: Vector3<f32> = nodes[1].initial_position() - nodes[0].initial_position();
        let r_ca: Vector3<f32> = nodes[2].initial_position() - nodes[0].initial_position();
        let r_da: Vector3<f32> = nodes[3].initial_position() - nodes[0].initial_position();

        let d_ba: Vector3<f32> = nodes[1].position() - nodes[0].position();
        let d_ca: Vector3<f32> = nodes[2].position() - nodes[0].position();
        let d_da: Vector3<f32> = nodes[3].position() - nodes[0].position();

        let f: Matrix3<f32> = delaunay_deformation_tensor(&d_ba, &d_ca, &d_da, &r_ba, &r_ca, &r_da);

        green_lagrange_strain_tensor(&f)
    };
    element.stress_time_series.set_or_push(
        time_stamp,
        config.material_props().eval_stress(&element.strain),
    );
    element.strain_energy = strain_energy(element.stress(), &element.strain);
    element.is_broken = config
        .material_props()
        .bulk_props()
        .failure_criteria()
        .satisfies(element.strain_energy, element.stress());
}

fn force(_config: &Config, nodes: [&Node; 4], element: &Element) -> Vector3<f32> {
    let r_ba: Vector3<f32> = nodes[1].initial_position() - nodes[0].initial_position();
    let r_ca: Vector3<f32> = nodes[2].initial_position() - nodes[0].initial_position();
    let r_da: Vector3<f32> = nodes[3].initial_position() - nodes[0].initial_position();

    let r = Matrix3::from_columns(&[r_ba, r_ca, r_da]);
    let volume = r.determinant().abs() / 6.0;

    let h = r.try_inverse().unwrap_or_else(Matrix3::zeros);

    let d_ba: Vector3<f32> = nodes[1].position() - nodes[0].position();
    let d_ca: Vector3<f32> = nodes[2].position() - nodes[0].position();
    let d_da: Vector3<f32> = nodes[3].position() - nodes[0].position();
    let d = Matrix3::from_columns(&[d_ba, d_ca, d_da]);
    let f_mat = d * h;

    // First Piola-Kirchhoff stress tensor: P = F · S (here we use Cauchy stress directly)
    let p = f_mat * element.stress();

    // Force on node 'a' = -V * P * H^T * (1,1,1)^T
    // (sum of shape-function gradients for nodes b, c, d)
    // Since grad_b + grad_c + grad_d = -grad_a = H^T * [1,1,1]^T,
    // this correctly distributes force for node 'a' (always index 0 due to caller reordering).
    let col_sum = h.column_sum();
    -(p * col_sum) * volume
}


pub enum AdvanceResult {
    InProgress(Computer<InProgress>),
    Done(Computer<Done>),
}

impl Computer<InProgress> {
    pub fn reconfigure(mut self, config: Config) -> Computer<InProgress> {
        let (nodes, state) = apply_config(
            self.nodes,
            *self.state.config.material_props().bulk_props().density(),
            config,
            self.state.iterations > 0,
        );
        self.elements.par_iter_mut().for_each(Element::reset);
        Computer {
            nodes,
            state,
            elements: self.elements,
            boundary_infos: self.boundary_infos,
            data_recorded_boundary: self.data_recorded_boundary,
        }
    }

    pub fn progress(&self) -> f32 {
        (self.iterations() as f32) / (self.total_iterations() as f32)
    }

    pub fn total_iterations(&self) -> u128 {
        self.state.steps
    }

    fn update_boundary_data(&mut self, time_stamp: f32) {
        let Some((node_indices, data)) = &mut self.data_recorded_boundary else {
            return;
        };
        let node_indices = &*node_indices;
        macro_rules! sum {
            ($map_node:expr) => {
                node_indices
                    .par_iter()
                    .map(|index| &self.nodes[*index])
                    .map($map_node)
                    .sum()
            };
        }
        let boundary_nodes = node_indices.len() as f32;
        match data {
            BoundaryAverage::Force(series) => {
                let sum: Vector3<f32> = sum!(|node| node.force());
                series.push(TimeStampedValue {
                    time_stamp,
                    value: sum / boundary_nodes,
                });
            }
            BoundaryAverage::Displacement(series) => {
                let sum: Vector3<f32> = sum!(|node| node.position());
                series.push(TimeStampedValue {
                    time_stamp,
                    value: sum / boundary_nodes,
                });
            }
            BoundaryAverage::ForceAndDisplacement(series) => {
                let mut sum: ForceAndDisplacement = sum!(|node| ForceAndDisplacement {
                    force: node.force,
                    displacement: *node.position()
                });
                sum.force /= boundary_nodes;
                sum.displacement /= boundary_nodes;
                series.push(TimeStampedValue {
                    time_stamp,
                    value: sum,
                });
            }
        }
    }

    pub fn advance(mut self) -> AdvanceResult {
        let now = Instant::now();
        let config = &self.state.config;
        let time_stamp = self.state.time_elapsed();
        self.elements
            .par_iter_mut()
            .filter(|element| !element.is_broken)
            .for_each(|element| {
                let node = |i| &self.nodes[element.indices[i]];
                update_element(time_stamp, element, config, [node(0), node(1), node(2), node(3)])
            });
        let forces: Vec<Vector3<f32>> = self
            .nodes
            .par_iter()
            .enumerate()
            .map(|(index, node)| {
                node.incident_faces()
                    .iter()
                    .copied()
                    .filter(|index| !self.elements[*index].is_broken)
                    .map(|element_index| {
                        let element = &self.elements[element_index];
                        let indices = element.indices();
                        let pos_at_indices = indices
                            .iter()
                            .enumerate()
                            .find_map(|(idx, i)| (*i == index).then_some(idx))
                            .expect("Node index should match one of the indices");
                        let node_at = |i| &self.nodes[element.indices[i]];
                        let nodes = [
                            node,
                            node_at((pos_at_indices + 1) % 4),
                            node_at((pos_at_indices + 2) % 4),
                            node_at((pos_at_indices + 3) % 4),
                        ];
                        force(config, nodes, element)
                    })
                    .sum()
            })
            .collect();
        // Position update has to be done at the end otherwise it
        // will interfere with force calculation
        forces
            .into_par_iter()
            .zip(self.nodes.par_iter_mut())
            .for_each(|(force, node)| {
                node.apply_force_and_bc(
                    force,
                    self.state.iterations,
                    *config.material_props().bulk_props().damping(),
                    config.time_delta().as_secs_f32(),
                )
            });
        self.update_boundary_data(time_stamp);
        self.state.iterations += 1;
        if let Some(runtime) = &mut self.state.runtime {
            *runtime += now.elapsed();
        }
        if self.state.iterations >= self.state.steps {
            AdvanceResult::Done(Computer::<Done> {
                nodes: self.nodes,
                elements: self.elements,
                state: Done {
                    steps: self.state.steps,
                    iterations: self.state.iterations,
                    runtime: self.state.runtime,
                    config: self.state.config,
                },
                boundary_infos: self.boundary_infos,
                data_recorded_boundary: self.data_recorded_boundary,
            })
        } else {
            AdvanceResult::InProgress(self)
        }
    }

    pub fn set_duration(&mut self, duration: Duration) -> Result<(), String> {
        let config = &mut self.state.config;
        let completed_duration = (self.state.iterations as f32) * config.time_delta().as_secs_f32();
        let completed_duration = Duration::from_secs_f32(completed_duration);
        if duration < completed_duration {
            Err(String::from(
                "Cannot reduce duration to a value which is less than duration elapsed",
            ))
        } else {
            config.set_duration(duration);
            self.state.steps = config.duration().as_nanos() / config.time_delta().as_nanos();
            Ok(())
        }
    }

    pub fn reset(&mut self) {
        self.nodes.par_iter_mut().for_each(Node::reset);
        self.elements.par_iter_mut().for_each(Element::reset);
        self.state.iterations = 0;
        self.state.runtime = Some(Duration::ZERO);
        self.reset_boundary_data();
    }
}

pub type SetDurationResult = Result<Computer<InProgress>, (Computer<Done>, String)>;

impl Computer<Done> {
    pub fn reconfigure(mut self, config: Config) -> Computer<InProgress> {
        let (nodes, state) = apply_config(
            self.nodes,
            *self.state.config.material_props().bulk_props().density(),
            config,
            true,
        );
        self.elements.par_iter_mut().for_each(Element::reset);
        Computer {
            nodes,
            state,
            elements: self.elements,
            boundary_infos: self.boundary_infos,
            data_recorded_boundary: self.data_recorded_boundary,
        }
    }

    pub fn total_iterations(&self) -> u128 {
        self.state.steps
    }

    pub fn set_duration(mut self, duration: Duration) -> SetDurationResult {
        let config = &mut self.state.config;
        let completed_duration = (self.state.iterations as f32) * config.time_delta().as_secs_f32();
        let completed_duration = Duration::from_secs_f32(completed_duration);
        if duration < completed_duration {
            Err((
                self,
                String::from(
                    "Cannot reduce duration to a value which is less than duration elapsed",
                ),
            ))
        } else {
            config.set_duration(duration);
            Ok(Computer {
                nodes: self.nodes,
                elements: self.elements,
                state: InProgress {
                    steps: config.duration().as_nanos() / config.time_delta().as_nanos(),
                    iterations: self.state.iterations,
                    runtime: self.state.runtime,
                    config: self.state.config,
                },
                boundary_infos: self.boundary_infos,
                data_recorded_boundary: self.data_recorded_boundary,
            })
        }
    }

    pub fn reset(mut self) -> Computer<InProgress> {
        self.nodes.par_iter_mut().for_each(Node::reset);
        self.elements.par_iter_mut().for_each(Element::reset);
        self.reset_boundary_data();
        Computer {
            nodes: self.nodes,
            elements: self.elements,
            state: InProgress {
                steps: self.state.steps,
                iterations: 0,
                runtime: Some(Duration::ZERO),
                config: self.state.config,
            },
            boundary_infos: self.boundary_infos,
            data_recorded_boundary: self.data_recorded_boundary,
        }
    }
}

pub fn unconfigured(
    triangulation_data: &triangulation::Data,
    boundary_point_map: &FxHashMap<BoundaryId, FxHashSet<usize>>,
    boundary_conditions: &FxHashMap<BoundaryId, BoundaryCondition>,
    point_boundary_conditions: &FxHashMap<usize, BoundaryCondition>,
) -> Computer<Unconfigured> {
    Computer::<Unconfigured> {
        nodes: node::nodes(triangulation_data, point_boundary_conditions, 1.0),
        elements: triangulation_data
            .faces()
            .par_iter()
            .map(|face| face.0)
            .map(Element::new)
            .collect(),
        state: Unconfigured,
        boundary_infos: boundary_point_map
            .iter()
            .map(|(id, indices)| {
                let info = BoundaryInfo {
                    boundary_condition: boundary_conditions[id].clone(),
                    node_indices: indices.clone(),
                };
                (*id, info)
            })
            .collect(),
        data_recorded_boundary: None,
    }
}

pub enum ImportResult {
    Unconfigured(Computer<Unconfigured>),
    InProgress((Computer<InProgress>, Config)),
    Done((Computer<Done>, Config)),
    Err(String),
}

pub fn from_export_data(export_data: ExportData) -> ImportResult {
    let Some(config) = export_data.config else {
        return ImportResult::Unconfigured(Computer {
            nodes: export_data.nodes,
            elements: export_data.elements,
            state: Unconfigured,
            boundary_infos: export_data.boundary_infos,
            data_recorded_boundary: None,
        });
    };
    let steps = config.duration().as_nanos() / config.time_delta().as_nanos();
    match export_data.iterations.cmp(&steps) {
        Ordering::Less => ImportResult::InProgress((
            Computer {
                nodes: export_data.nodes,
                elements: export_data.elements,
                state: InProgress {
                    steps,
                    iterations: export_data.iterations,
                    runtime: (export_data.iterations == 0).then_some(Duration::ZERO),
                    config: Box::new(config),
                },
                boundary_infos: export_data.boundary_infos,
                data_recorded_boundary: None,
            },
            config,
        )),
        Ordering::Equal => ImportResult::Done((
            Computer {
                nodes: export_data.nodes,
                elements: export_data.elements,
                state: Done {
                    steps,
                    iterations: steps,
                    runtime: None,
                    config: Box::new(config),
                },
                boundary_infos: export_data.boundary_infos,
                data_recorded_boundary: None,
            },
            config,
        )),
        Ordering::Greater => ImportResult::Err(String::from(
            "Exported data has more iterations than allowed",
        )),
    }
}
