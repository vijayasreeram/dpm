mod dialog;

use super::{
    bottom_panel, error_dialog, gnomon, plot_utils, unicode_symbols,
    ContextWrapper,
};
use crate::model::{
    mesh_generator::{MeshGenerator, State},
    project::data::{Data, WithBoundaryConditions, WithMesh, WithShape},
    state_channel::{self, Receiver, STReceiver, Sender},
};
use cgal::triangulation;
use egui::{CentralPanel, Color32, Frame, Ui};
use egui_plot::{Line, PlotUi, Points, Polygon};
use mesh::{Constraint, Mesh};
use nalgebra::Vector3;
use rayon::prelude::*;
use std::iter;

#[derive(Debug)]
pub struct Page {
    mesh_generator: MeshGenerator<ContextWrapper>,
    dialog_state: Option<dialog::State>,
    input_error: Option<String>,
    show_wireframe_only: bool,
    hide_mesh: bool,
    show_constraints: bool,
    show_interior_points: bool,
    state_receiver: STReceiver<State>,
    error_receiver: Receiver<String, Option<String>>,
    rotation_x: f32,
    rotation_y: f32,
    slice_z: f32,
    slice_enabled: bool,
    needs_reset: bool,
    auto_rotate: bool,
    run_simulation_clicked: bool,
}

#[derive(Debug)]
pub enum MenuResponse {
    Noop(Page),
    EditBoundaryConditions(Data<WithBoundaryConditions>),
    EditShape(Data<WithShape>),
}

#[derive(Debug)]
pub enum Response {
    Noop(Page),
    RunSimulation(Data<WithMesh>),
}

impl From<Data<WithBoundaryConditions>> for Page {
    fn from(project_data: Data<WithBoundaryConditions>) -> Self {
        Self::with_mesh_generator(|state_sender, error_sender| {
            MeshGenerator::new(project_data, state_sender, error_sender)
        })
    }
}

impl From<Data<WithMesh>> for Page {
    fn from(project_data: Data<WithMesh>) -> Self {
        Self::with_mesh_generator(|state_sender, error_sender| {
            MeshGenerator::new_with_mesh(project_data, state_sender, error_sender)
                .expect("State channel is active")
        })
    }
}

impl Page {
    fn with_mesh_generator(
        mesh_generator: impl FnOnce(Sender<State>, Sender<String>) -> MeshGenerator<ContextWrapper>,
    ) -> Self {
        let (state_sender, state_receiver) = state_channel::same_type_with_default(5);
        let (error_sender, error_receiver) = state_channel::with_default(1);
        Self {
            mesh_generator: mesh_generator(state_sender, error_sender),
            dialog_state: None,
            input_error: None,
            show_wireframe_only: true,
            hide_mesh: false,
            show_constraints: true,
            show_interior_points: true,
            state_receiver,
            error_receiver,
            rotation_x: -0.5,
            rotation_y: 0.5,
            slice_z: 0.0,
            slice_enabled: false,
            needs_reset: true,
            auto_rotate: false,
            run_simulation_clicked: false,
        }
    }

    #[must_use]
    pub fn add_menu_items(self, ui: &mut Ui) -> MenuResponse {
        puffin::profile_function!();
        #[derive(Debug, Default)]
        struct Response {
            edit_bc: bool,
            edit_shape: bool,
        }
        let opt = ui
            .menu_button("Edit", |ui| {
                let mut response = Response::default();
                if ui.button("Edit conditions").clicked() {
                    response.edit_bc = true;
                    ui.close_menu();
                }
                if ui.button("Edit shape").clicked() {
                    response.edit_shape = true;
                    ui.close_menu();
                }
                response
            })
            .inner;
        let Some(response) = opt else {
            return MenuResponse::Noop(self);
        };
        if response.edit_bc {
            MenuResponse::EditBoundaryConditions(self.mesh_generator.project_data_with_bc())
        } else if response.edit_shape {
            MenuResponse::EditShape(
                self.mesh_generator
                    .project_data_with_bc()
                    .without_boundary_conditions()
                    .0,
            )
        } else {
            MenuResponse::Noop(self)
        }
    }

    #[must_use]
    pub fn add_contents(mut self, ui: &mut Ui) -> Response {
        puffin::profile_function!();
        self.mesh_generator.set_refresh_token(ui.ctx());
        self.state_receiver
            .update()
            .expect("Sender should not be dropped");
        self.error_receiver
            .update()
            .expect("Sender should not be dropped");

        bottom_panel::show("meshing_bottom_panel", ui, |ui| self.add_bottom_panel(ui));

        self.add_physics_preview_sidebar(ui);

        CentralPanel::default()
            .frame(Frame::default())
            .show_inside(ui, |ui| {
                let is_mesh = matches!(self.state_receiver.data, State::Mesh(_));
                
                let state_id = ui.id().with("last_is_mesh");
                let last_is_mesh = ui.data_mut(|d| d.get_temp::<bool>(state_id).unwrap_or(false));
                ui.data_mut(|d| d.insert_temp(state_id, is_mesh));
                
                let mut auto = !is_mesh || (is_mesh && !last_is_mesh) || self.needs_reset;
                if auto {
                    self.needs_reset = false;
                }
                
                let plot_response = plot_utils::plot_without_clutter("meshing_preview_plot")
                    .auto_bounds(egui::Vec2b::new(auto, auto))
                    .show(ui, |ui| {
                        if ui.response().dragged_by(egui::PointerButton::Secondary) {
                            let delta = ui.response().drag_delta();
                            self.rotation_y += delta.x * 0.01;
                            self.rotation_x += delta.y * 0.01;
                        }
                        if self.auto_rotate {
                            self.rotation_y += 0.01;
                            ui.ctx().request_repaint();
                        }
                        self.plot_contents_optimized(ui);
                        if !auto {
                            gnomon::draw_gnomon(ui, &mut self.rotation_x, &mut self.rotation_y);
                        }
                    });
                if plot_response.response.clicked() && is_mesh {
                    // self.selected_point = ...
                }
            });

        if let Some(err) = self.error_receiver.data.as_ref() {
            if error_dialog::show(err, ui.ctx()).closed() {
                self.error_receiver.data = None;
            }
        }

        let data = Self::input_dialog_and_error_ui(
            ui,
            &mut self.dialog_state,
            &mut self.input_error,
        );
        if let Some(data) = data {
            self.mesh_generator.generate(data.num_points, data.size_bound_override, data.thickness).expect("Worker thread is active");
        }

        let should_run = matches!(self.state_receiver.data, State::Mesh(_))
            && (self.run_simulation_clicked || ui.input(|i| i.key_pressed(egui::Key::Enter)));

        let response = if should_run {
            let mesh = if let State::Mesh(mesh) = &self.state_receiver.data {
                mesh.clone()
            } else {
                unreachable!()
            };
            Response::RunSimulation(self.mesh_generator.project_data_with_bc().with_mesh(mesh))
        } else {
            Response::Noop(self)
        };

        response
    }

    fn plot_contents_optimized(&self, ui: &mut PlotUi) {
        puffin::profile_function!();
        let state = self.state_receiver.data.clone();
        match state {
            State::Idle | State::GeneratingMesh(_) => {
                let geometry = self.mesh_generator.polygon_data().plot_geometry();
                plot_utils::plot_cached_geometry(ui, geometry, plot_utils::default_transform);
            }
            State::Mesh(mesh) => {
                let projector = plot_utils::Projector::new(self.rotation_x, self.rotation_y);
                self.plot_mesh_optimized(ui, &mesh, &projector);
            }
        }
    }

    fn plot_mesh_optimized(&self, ui: &mut PlotUi, mesh: &Mesh, projector: &plot_utils::Projector) {
        puffin::profile_function!();
        let data = mesh.triangulation_data();
        
        // Parallel projection of all mesh vertices
        let projected_vertices: Vec<[f64; 2]> = data.vertices()
            .par_iter()
            .map(|v| projector.project([v.point().x, v.point().y, v.point().z]))
            .collect();

        if !self.hide_mesh {
            let stroke_color = super::on_primary_color(ui.ctx());
            if self.show_wireframe_only {
                data.edges().iter().for_each(|pair| {
                    ui.line(Line::new(vec![projected_vertices[pair.0], projected_vertices[pair.1]])
                        .color(stroke_color).width(0.5));
                });
            } else {
                data.faces().iter().for_each(|face| {
                    if self.slice_enabled {
                        let center_z = face.0.iter().map(|i| data.vertices()[*i].point().z).sum::<f32>() / 4.0;
                        if center_z < self.slice_z { return; }
                    }
                    let points: Vec<[f64; 2]> = face.0.iter().map(|&i| projected_vertices[i]).collect();
                    ui.polygon(Polygon::new(points)
                        .stroke(egui::Stroke::new(0.5, stroke_color))
                        .fill_color(Color32::from_rgba_unmultiplied(100, 100, 255, 50)));
                });
            }
            return;
        }

        if self.show_interior_points {
            let interior: Vec<[f64; 2]> = data.vertices().iter().enumerate()
                .filter(|(i, _)| mesh.point_id_map().contains_key(i))
                .map(|(i, _)| projected_vertices[i])
                .collect();
            ui.points(Points::new(interior).radius(1.0).color(super::on_primary_color(ui.ctx())));
        }

        if self.show_constraints {
            // Draw constraint lines
            mesh.constraints().iter().for_each(|(_, constraint)| {
                match constraint {
                    Constraint::Line(arr) => {
                        let p1 = projector.project([arr[0].x as f32, arr[0].y as f32, arr[0].z as f32]);
                        let p2 = projector.project([arr[1].x as f32, arr[1].y as f32, arr[1].z as f32]);
                        ui.line(Line::new(vec![p1, p2]).color(Color32::GREEN).width(1.0));
                    }
                    Constraint::PolyLine(points) => {
                        let projected: Vec<[f64; 2]> = points.iter().map(|p| projector.project([p[0].x as f32, p[0].y as f32, p[0].z as f32])).collect();
                        ui.line(Line::new(projected).color(Color32::GREEN).width(1.0));
                    }
                }
            });
        }
    }

    fn add_bottom_panel(&mut self, ui: &mut Ui) {
        puffin::profile_function!();
        let state = self.state_receiver.data.clone();

        ui.add_space(5.0);
        egui::Frame::group(ui.style())
            .fill(ui.visuals().faint_bg_color)
            .rounding(8.0)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    match &state {
                        State::Idle => {
                            ui.label("Waiting for configuration...");
                            if ui.button(format!("{} Generate mesh", unicode_symbols::REFRESH)).clicked() {
                                self.dialog_state = Some(dialog::State::default());
                            }
                        }
                        State::GeneratingMesh(progress) => {
                            ui.label(format!("Generating mesh: {progress:?}..."));
                        }
                        State::Mesh(_) => {
                            self.add_regen_button_and_viewmode_toggles(ui);
                            let resp = ui.add(
                                egui::Button::new("Next: Physics & Simulation ➡")
                                    .fill(ui.visuals().selection.bg_fill)
                            ).on_hover_text("Proceed to configure physics properties and run the simulation");
                            if resp.clicked() {
                                self.run_simulation_clicked = true;
                            }
                        }
                    }
                });
            });

        if let State::Mesh(mesh) = state {
            Self::mesh_info(ui, mesh.triangulation_data());
        }
    }

    fn add_regen_button_and_viewmode_toggles(&mut self, ui: &mut Ui) {
        let response = ui
            .button(format!("{} Regenerate mesh", unicode_symbols::REFRESH))
            .on_hover_text("Click to regenerate mesh");
        if response.clicked() {
            self.dialog_state = Some(dialog::State::default());
        }
        if ui.button(format!("{} Reset view", unicode_symbols::REFRESH)).clicked() {
            self.rotation_x = -0.5;
            self.rotation_y = 0.5;
            self.needs_reset = true;
        }
        if self.hide_mesh {
            ui.checkbox(&mut self.show_constraints, "Show constraints");
            ui.checkbox(&mut self.show_interior_points, "Show interior points");
        } else {
            ui.checkbox(&mut self.show_wireframe_only, "Show wireframe only");
            ui.checkbox(&mut self.slice_enabled, "Enable Z-Slice");
            if self.slice_enabled {
                ui.add(egui::Slider::new(&mut self.slice_z, -10.0..=10.0).text("Z"));
            }
        }
        ui.checkbox(&mut self.auto_rotate, "Auto-Rotate 360°");
        ui.checkbox(&mut self.hide_mesh, "Hide mesh");
    }

    fn mesh_info(ui: &mut Ui, triangulation_data: &triangulation::Data) {
        ui.horizontal(|ui| {
            ui.label(format!("Elements: {}", triangulation_data.faces().len()));
            ui.label(format!("Points: {}", triangulation_data.vertices().len()));
        });
    }

    #[must_use]
    fn input_dialog_and_error_ui(
        ui: &mut Ui,
        dialog_state: &mut Option<dialog::State>,
        input_error: &mut Option<String>,
    ) -> Option<dialog::Data> {
        if let Some(err) = input_error.as_ref() {
            if error_dialog::show(err, ui.ctx()).closed() {
                *input_error = None;
            }
            return None;
        }

        let mut state = dialog_state.take()?;
        use dialog::Response;
        match dialog::show(&mut state, ui.ctx()) {
            Response::Noop => {
                *dialog_state = Some(state);
                None
            }
            Response::DataResult(result) => match result {
                Ok(data) => Some(data),
                Err(err) => {
                    *dialog_state = Some(state);
                    *input_error = err.into();
                    None
                }
            },
            Response::Cancel => None,
        }
    }
    fn add_physics_preview_sidebar(&self, ui: &mut Ui) {
        egui::SidePanel::left("meshing_physics_preview")
            .resizable(true)
            .default_width(200.0)
            .show_inside(ui, |ui| {
                ui.vertical(|ui| {
                    ui.add_space(5.0);
                    ui.strong("Physics & Material");
                    ui.separator();
                    ui.label("Current state: Mesh Generation.");
                    ui.add_space(10.0);
                    ui.label("ℹ Material properties (Steel, Concrete, etc.) are configured in the next 'Simulation' step.");
                    ui.add_space(10.0);
                    ui.label("The object will then be simulated using those physical properties.");
                });
            });
    }
}

mod serde_impl {
    use super::*;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Debug, Serialize, Deserialize)]
    enum WrappedProjectData {
        WithBoundaryConditions(Data<WithBoundaryConditions>),
        WithMesh(Data<WithMesh>),
    }

    impl Serialize for Page {
        fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: Serializer,
        {
            let project_data = self.mesh_generator.project_data().clone();
            let project_data = match &self.state_receiver.data {
                State::Mesh(mesh) => {
                    WrappedProjectData::WithMesh(project_data.with_mesh(mesh.clone()))
                }
                _ => WrappedProjectData::WithBoundaryConditions(project_data),
            };
            project_data.serialize(serializer)
        }
    }

    impl<'de> Deserialize<'de> for Page {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            WrappedProjectData::deserialize(deserializer).map(|wpd| match wpd {
                WrappedProjectData::WithBoundaryConditions(project_data) => {
                    Page::from(project_data)
                }
                WrappedProjectData::WithMesh(project_data) => Page::from(project_data),
            })
        }
    }
}
