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
        mut state_callback: Callback,
    ) -> Result<Self, String> {
        state_callback.invoke(State::Init);
        let num_points = num_points as f64;
        let total_perimeter: f64 = polygon
            .boundaries_iter()
            .map(|(_, curve)| curve.length())
            .sum();
        let size_bound = size_bound_override.unwrap_or(total_perimeter / num_points);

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

        let smallest_side_length = triangulation_data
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
                    .unwrap_or_else(|| panic!("Mesh should not have any invalid vertex points"))
            })
            .reduce(|| f32::MAX, f32::min)
            .sqrt() as f64;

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
