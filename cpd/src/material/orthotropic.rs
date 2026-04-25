use super::BulkProps;
use derive_getters::Getters;
use nalgebra::Matrix3;
use typed_builder::TypedBuilder;

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, TypedBuilder, Getters)]
pub struct Props {
    bulk_props: BulkProps,
    elasticity_modulus_x: f32,
    elasticity_modulus_y: f32,
    elasticity_modulus_z: f32,
    poissons_ratio_xy: f32,
    poissons_ratio_yx: f32,
    poissons_ratio_yz: f32,
    poissons_ratio_zy: f32,
    poissons_ratio_zx: f32,
    poissons_ratio_xz: f32,
    shear_modulus_xy: f32,
    shear_modulus_yz: f32,
    shear_modulus_zx: f32,
}

impl Props {
    pub(crate) fn eval_stress(&self, strain: &Matrix3<f32>) -> Matrix3<f32> {
        let s = nalgebra::matrix![
            1.0 / self.elasticity_modulus_x, -self.poissons_ratio_yx / self.elasticity_modulus_y, -self.poissons_ratio_zx / self.elasticity_modulus_z, 0.0, 0.0, 0.0;
            -self.poissons_ratio_xy / self.elasticity_modulus_x, 1.0 / self.elasticity_modulus_y, -self.poissons_ratio_zy / self.elasticity_modulus_z, 0.0, 0.0, 0.0;
            -self.poissons_ratio_xz / self.elasticity_modulus_x, -self.poissons_ratio_yz / self.elasticity_modulus_y, 1.0 / self.elasticity_modulus_z, 0.0, 0.0, 0.0;
            0.0, 0.0, 0.0, 1.0 / self.shear_modulus_yz, 0.0, 0.0;
            0.0, 0.0, 0.0, 0.0, 1.0 / self.shear_modulus_zx, 0.0;
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / self.shear_modulus_xy;
        ];
        let d = s.try_inverse().expect("Invalid orthotropic properties");
        super::stress_vector_to_matrix(d * super::strain_matrix_to_vector(strain))
    }
}
