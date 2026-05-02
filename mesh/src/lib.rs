use cgal::{curve::Curve, triangulation, BoundaryId, PolygonWithHoles};
use derive_getters::Getters;
use fxhash::{FxHashMap, FxHashSet};
use nalgebra::Vector3;
use rayon::prelude::*;
use std::iter;

const ASPECT_BOUND: f64 = 0.125;

pub type PointIdxToIdsMap = FxHashMap<usize, FxHashSet<BoundaryId>>;
pub type BoundaryIdToCountMap = FxHashMap<BoundaryId, FxHashSet<usize>>;

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone)]
pub enum Constraint {
    Line([Vector3<f64>; 2]),
    PolyLine(Box<[[Vector3<f64>; 2]]>),
}

impl Constraint {
    fn create(curve: &Curve, num_points: f64, total_perimeter: f64) -> Self {
        match curve {
            Curve::Line(line) => {
                let start = line.end_points().start();
                let end = line.end_points().end();
                Constraint::Line([
                    Vector3::new(start.x().double_value(), start.y().double_value(), 0.0),
                    Vector3::new(end.x().double_value(), end.y().double_value(), 0.0),
                ])
            }
            Curve::Ellipse(_) => {
                let split_count = (curve.length() * num_points) / total_perimeter;
                let generated_points = curve.split(split_count as u32);
                Constraint::PolyLine(
                    generated_points
                        .iter()
                        .map(|p| Vector3::new(p.x().double_value(), p.y().double_value(), 0.0))
                        .zip(generated_points.iter().skip(1).map(|p| Vector3::new(p.x().double_value(), p.y().double_value(), 0.0)))
                        .map(|(a, b)| [a, b])
                        .collect(),
                )
            }
        }
    }

    fn contains_point(&self, q: &Vector3<f64>) -> bool {
        match self {
            Constraint::Line(arr) => is_on_same_segment(&arr[0], q, &arr[1]),
            Constraint::PolyLine(boxed) => {
                boxed.iter().any(|[p, r]| is_on_same_segment(p, q, r))
            }
        }
    }

    fn iter(&self) -> Box<dyn Iterator<Item = &[Vector3<f64>; 2]> + '_> {
        match self {
            Constraint::Line(arr) => Box::new(iter::once(arr)),
            Constraint::PolyLine(boxed) => Box::new(boxed.iter()),
        }
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Getters)]
pub struct Mesh {
    triangulation_data: triangulation::Data,
    constraints: Box<[(BoundaryId, Constraint)]>,
    point_id_map: PointIdxToIdsMap,
    boundary_point_map: BoundaryIdToCountMap,
    smallest_side_length: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Init,
    GeneratingConstraints,
    Triangulating,
    GeneratingAssociativeData,
    FindingSmallestEdge,
    Done,
}

#[derive(Default)]
pub enum Callback<'a> {
    Some(Box<dyn FnMut(State) + 'a>),
    #[default]
    None,
}

impl<'a> Callback<'a> {
    fn invoke(&mut self, state: State) {
        match self {
            Callback::Some(f) => f(state),
            Callback::None => {}
        }
    }
}

impl<'a, F> From<F> for Callback<'a>
where
    F: FnMut(State) + 'a,
{
    fn from(value: F) -> Self {
        Self::Some(Box::new(value))
    }
}

impl Mesh {
    pub fn generate(
        polygon: &PolygonWithHoles,
        num_points: u32,
        size_bound_override: Option<f64>,
        thickness: f64,
        primitive: Option<&cgal::PolygonSetInputKind>,
        mut state_callback: Callback,
    ) -> Result<Self, String> {
        state_callback.invoke(State::Init);

        if let Some(primitive) = primitive {
            match primitive {
                cgal::PolygonSetInputKind::Sphere { center, radius } => {
                    let r = f64::from(&cgal::num::Algebraic::from(radius));
                    return Self::generate_sphere(center, r, num_points, size_bound_override, state_callback);
                }
                cgal::PolygonSetInputKind::Cone { center, radius, height } => {
                    let r = f64::from(&cgal::num::Algebraic::from(radius));
                    let h = f64::from(&cgal::num::Algebraic::from(height));
                    return Self::generate_cone(center, r, h, num_points, size_bound_override, state_callback);
                }
                _ => {}
            }
        }

        let num_points = num_points as f64;
        let total_perimeter: f64 = polygon
            .boundaries_iter()
            .map(|(_, curve)| curve.length())
            .sum();
        
        if total_perimeter <= 0.0 {
            return Err(String::from("Polygon has zero perimeter. Cannot generate mesh."));
        }

        let size_bound = size_bound_override.unwrap_or(total_perimeter / num_points);
        if !size_bound.is_finite() || size_bound <= 0.0 {
             return Err(String::from("Invalid size bound calculated. Check your point count."));
        }

        state_callback.invoke(State::GeneratingConstraints);

        let constraints: Vec<(BoundaryId, Constraint)> = polygon
            .boundaries_iter()
            .map(|(boundary_id, curve)| {
                (
                    boundary_id,
                    Constraint::create(curve, num_points, total_perimeter),
                )
            })
            .collect();

        let mut point_cloud: Vec<Vector3<f64>> = constraints
            .iter()
            .flat_map(|(_, constraint)| constraint.iter())
            .flat_map(|line| vec![line[0], line[1]])
            .collect();
            
        // Extrude to 3D so triangulation doesn't fail due to coplanarity
        let mut top_points = point_cloud.clone();
        for p in &mut top_points {
            p.z += thickness;
        }
        point_cloud.extend(top_points);

        state_callback.invoke(State::Triangulating);

        let triangulation_data =
            triangulation::triangulate(&point_cloud, ASPECT_BOUND, size_bound)?;

        state_callback.invoke(State::GeneratingAssociativeData);

        let (point_id_map, boundary_point_map) =
            generate_associative_data(&triangulation_data, &constraints);

        state_callback.invoke(State::FindingSmallestEdge);

        let smallest_side_length = if triangulation_data.faces().is_empty() {
            0.0
        } else {
            triangulation_data
                .faces()
                .par_iter()
                .map(|face| {
                    let ith_point = |i: usize| triangulation_data.vertices()[i].point();
                    face.0
                        .into_iter()
                        .cycle()
                        .map(ith_point)
                        .zip(face.0.into_iter().skip(1).cycle().map(ith_point))
                        .take(face.0.len())
                        .map(|(p, q)| (p - q).magnitude_squared())
                        .reduce(f32::min)
                        .unwrap_or(f32::MAX)
                })
                .reduce(|| f32::MAX, f32::min)
                .sqrt() as f64
        };

        let constraints = constraints.into_boxed_slice();

        state_callback.invoke(State::Done);

        Ok(Self {
            point_id_map,
            boundary_point_map,
            constraints,
            smallest_side_length,
            triangulation_data,
        })
    }
}

// q = p + l(r - p). l belongs to [0, 1]
fn is_on_same_segment(p: &Vector3<f64>, q: &Vector3<f64>, r: &Vector3<f64>) -> bool {
    let tolerance = 1e-12;
    // Fast Bounding Box check
    if q.x < p.x.min(r.x) - tolerance || q.x > p.x.max(r.x) + tolerance ||
       q.y < p.y.min(r.y) - tolerance || q.y > p.y.max(r.y) + tolerance {
        return false;
    }

    let qp: Vector3<f64> = q - p;
    let rp: Vector3<f64> = r - p;

    let cross = qp.cross(&rp);
    // Use norm_squared to avoid sqrt
    if cross.norm_squared() > tolerance * tolerance {
        return false;
    }

    if qp.norm_squared() <= tolerance * tolerance {
        return true;
    }

    let dot = rp.dot(&qp);
    if dot.abs() < tolerance {
        return false;
    }

    let l = qp.dot(&qp) / dot;
    if !l.is_finite() {
        return false;
    }

    l >= -tolerance && l <= 1.0 + tolerance
}

fn generate_associative_data(
    data: &triangulation::Data,
    constraints: &[(BoundaryId, Constraint)],
) -> (PointIdxToIdsMap, BoundaryIdToCountMap) {
    let results: Vec<(usize, FxHashSet<BoundaryId>)> = data.vertices()
        .par_iter()
        .enumerate()
        .filter_map(|(index, vertex)| {
            let p = vertex.point().map(|v| v as f64);
            let boundary_ids: FxHashSet<BoundaryId> = constraints
                .iter()
                .filter_map(|(id, constraint)| {
                    if constraint.contains_point(&p) { Some(*id) } else { None }
                })
                .collect();
            if boundary_ids.is_empty() {
                None
            } else {
                Some((index, boundary_ids))
            }
        })
        .collect();

    let mut point_id_map = PointIdxToIdsMap::default();
    let mut boundary_point_map = BoundaryIdToCountMap::default();
    
    for (index, ids) in results {
        for id in &ids {
            boundary_point_map.entry(*id).or_default().insert(index);
        }
        point_id_map.insert(index, ids);
    }
    (point_id_map, boundary_point_map)
}

impl Mesh {
    fn generate_sphere(
        center: &cgal::RationalPoint,
        radius: f64,
        num_points: u32,
        size_bound_override: Option<f64>,
        mut state_callback: Callback,
    ) -> Result<Self, String> {
        state_callback.invoke(State::GeneratingConstraints);
        let cx = f64::from(&cgal::num::Algebraic::from(&center.x));
        let cy = f64::from(&cgal::num::Algebraic::from(&center.y));
        let center = Vector3::new(cx, cy, radius); // Center in 3D (z=radius)
        
        let mut point_cloud = Vec::with_capacity(num_points as usize);
        let n = num_points as f64;
        let phi = std::f64::consts::PI * (5.0f64.sqrt() - 1.0); // golden angle in radians

        for i in 0..num_points {
            let y = 1.0 - (i as f64 / (n - 1.0)) * 2.0; // y goes from 1 to -1
            let r = (1.0 - y * y).sqrt(); // radius at y

            let theta = phi * i as f64; // golden angle increment

            let x = theta.cos() * r;
            let z = theta.sin() * r;

            point_cloud.push(center + Vector3::new(x * radius, y * radius, z * radius));
        }

        let size_bound = size_bound_override.unwrap_or(4.0 * std::f64::consts::PI * radius * radius / (num_points as f64));
        Self::triangulate_and_build(point_cloud, size_bound, state_callback)
    }

    fn generate_cone(
        center: &cgal::RationalPoint,
        radius: f64,
        height: f64,
        num_points: u32,
        size_bound_override: Option<f64>,
        mut state_callback: Callback,
    ) -> Result<Self, String> {
        state_callback.invoke(State::GeneratingConstraints);
        let cx = f64::from(&cgal::num::Algebraic::from(&center.x));
        let cy = f64::from(&cgal::num::Algebraic::from(&center.y));
        let center_2d = Vector3::new(cx, cy, 0.0);
        
        let mut point_cloud = Vec::with_capacity(num_points as usize);
        
        // Point at the tip
        point_cloud.push(center_2d + Vector3::new(0.0, 0.0, height));
        
        // Points on the base circle and surface
        let num_base_points = (num_points as f64 * 0.5) as u32;
        let num_surface_points = num_points - num_base_points - 1;
        
        for i in 0..num_base_points {
            let angle = 2.0 * std::f64::consts::PI * (i as f64 / num_base_points as f64);
            point_cloud.push(center_2d + Vector3::new(angle.cos() * radius, angle.sin() * radius, 0.0));
        }
        
        // Layers for surface points
        let num_layers = (num_surface_points as f64).sqrt() as u32;
        if num_layers > 0 {
            let points_per_layer = num_surface_points / num_layers;
            for l in 1..=num_layers {
                let h_frac = l as f64 / (num_layers as f64 + 1.0);
                let h = height * h_frac;
                let r = radius * (1.0 - h_frac);
                for i in 0..points_per_layer {
                    let angle = 2.0 * std::f64::consts::PI * (i as f64 / points_per_layer as f64);
                    point_cloud.push(center_2d + Vector3::new(angle.cos() * r, angle.sin() * r, h));
                }
            }
        }

        let size_bound = size_bound_override.unwrap_or(radius * 2.0 / 10.0); // Heuristic
        Self::triangulate_and_build(point_cloud, size_bound, state_callback)
    }

    fn triangulate_and_build(
        point_cloud: Vec<Vector3<f64>>,
        size_bound: f64,
        mut state_callback: Callback,
    ) -> Result<Self, String> {
        state_callback.invoke(State::Triangulating);
        let triangulation_data = triangulation::triangulate(&point_cloud, 10.0, size_bound)?;

        state_callback.invoke(State::GeneratingAssociativeData);
        let point_id_map = PointIdxToIdsMap::default();
        let boundary_point_map = BoundaryIdToCountMap::default();

        state_callback.invoke(State::FindingSmallestEdge);
        let smallest_side_length = if triangulation_data.faces().is_empty() {
            0.0
        } else {
            triangulation_data
                .faces()
                .par_iter()
                .map(|face| {
                    let ith_point = |i: usize| triangulation_data.vertices()[i].point();
                    face.0
                        .into_iter()
                        .cycle()
                        .map(ith_point)
                        .zip(face.0.into_iter().skip(1).cycle().map(ith_point))
                        .take(face.0.len())
                        .map(|(p, q)| (p - q).magnitude_squared())
                        .reduce(f32::min)
                        .unwrap_or(f32::MAX)
                })
                .reduce(|| f32::MAX, f32::min)
                .sqrt() as f64
        };

        state_callback.invoke(State::Done);
        Ok(Self {
            triangulation_data,
            constraints: Box::new([]),
            point_id_map,
            boundary_point_map,
            smallest_side_length,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Callback, Mesh, State};
    use cgal::{num::Rational, PolygonSet, PolygonSetInput, PolygonSetInputKind, RationalPoint};
    use nalgebra::Vector3;
    use test_case::test_case;
    #[test_case(Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 1.0, 0.0), Vector3::new(2.0, 2.0, 0.0) => true)]
    #[test_case(Vector3::new(2.0, 2.0, 0.0), Vector3::new(1.0, 1.0, 0.0), Vector3::new(0.0, 0.0, 0.0) => true)]
    #[test_case(Vector3::new(0.0, 0.0, 0.0), Vector3::new(2.0, 2.0, 0.0), Vector3::new(2.0, 2.0, 0.0) => true)]
    #[test_case(Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.0, 0.0, 0.0), Vector3::new(2.0, 2.0, 0.0) => true)]
    #[test_case(Vector3::new(0.0, 0.0, 0.0), Vector3::new(2.0, 2.0, 0.0), Vector3::new(1.0, 1.0, 0.0) => false)]
    #[test_case(Vector3::new(1.0, 1.0, 0.0), Vector3::new(2.0, 2.0, 0.0), Vector3::new(0.0, 0.0, 0.0) => false)]
    #[test_case(Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 1.1, 0.0), Vector3::new(2.0, 2.0, 0.0) => false)]
    #[test_case(Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 0.9, 0.0), Vector3::new(2.0, 2.0, 0.0) => false)]
    #[test_case(Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.0, 0.1, 0.0), Vector3::new(2.0, 2.0, 0.0) => false)]
    #[test_case(Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 1.0, 0.0), Vector3::new(2.0, 1.9, 0.0) => false)]
    fn is_on_same_segment_works_within_err(
        p: Vector3<f64>,
        q: Vector3<f64>,
        r: Vector3<f64>,
    ) -> bool {
        super::is_on_same_segment(&p, &q, &r)
    }

    #[test_case(100)]
    #[test_case(300)]
    #[test_case(500)]
    #[test_case(1000)]
    fn generate_works(num_points: u32) {
        let mut polygon_set = PolygonSet::default();

        let fraction = |num, den| Rational::new_fraction_i32(num, den).unwrap();

        let input = PolygonSetInput::Join(PolygonSetInputKind::LinearPolygon(vec![
            RationalPoint::default(),
            RationalPoint::new(1, 0),
            RationalPoint::new(1, 1),
            RationalPoint::new(0, 1),
        ]));
        polygon_set.process_input(&input).unwrap();

        let input = PolygonSetInput::Difference(PolygonSetInputKind::Circle {
            center: RationalPoint::new(fraction(1, 2), fraction(1, 2)),
            diameter: fraction(3, 5),
        });
        polygon_set.process_input(&input).unwrap();

        let input = PolygonSetInput::Difference(PolygonSetInputKind::Circle {
            center: RationalPoint::new(fraction(3, 20), fraction(1, 2)),
            diameter: fraction(1, 5),
        });
        polygon_set.process_input(&input).unwrap();

        let input = PolygonSetInput::Difference(PolygonSetInputKind::Circle {
            center: RationalPoint::new(fraction(17, 20), fraction(1, 2)),
            diameter: fraction(1, 5),
        });
        polygon_set.process_input(&input).unwrap();

        let mut states = Vec::with_capacity(6);

        assert!(Mesh::generate(
            &polygon_set.polygon_with_holes()[0],
            num_points,
            None,
            1.0,
            Callback::from(|state| states.push(state))
        )
        .is_ok());

        let expected_states = vec![
            State::Init,
            State::GeneratingConstraints,
            State::Triangulating,
            State::GeneratingAssociativeData,
            State::FindingSmallestEdge,
            State::Done,
        ];

        assert_eq!(states, expected_states);
    }
}
