mod config_dialog;
mod plot_dialog;

#[derive(Debug, Clone, Copy)]
struct AnalyticsPoint {
    time: f64,
    total_strain_energy: f64,
    max_stress: f64,
}


use super::{bottom_panel, error_dialog, gnomon, plot_utils, unicode_symbols, ContextWrapper};
use crate::model::{
    engine::{Config, Engine, Frame, Senders, State},
    project::data::{Data, WithBoundaryConditions, WithCpdExportData, WithMesh, WithShape},
    state_channel::{self, Receiver, STReceiver},
};
use cgal::BoundaryId;
use cpd::{BoundaryAverage, ExportData, TimeStampedValue};
use ecolor::Hsva;
use egui::{
    Button, CentralPanel, CollapsingHeader, Color32, Key, Modifiers, ProgressBar, SidePanel,
    Stroke, Ui, Vec2, Vec2b, WidgetText,
};
use egui_plot::{AxisHints, Line, Plot, PlotPoint, PlotUi, Points, Polygon};
use nalgebra::{Matrix3, Vector3};
use nalgebra_ext::matrix3::Component;
use rayon::prelude::*;
use std::hash::Hash;
use strum::IntoEnumIterator;
use typed_builder::TypedBuilder;

const ORANGE: Color32 = Color32::from_rgb(0xFF, 0xA5, 0x00);

#[derive(Debug, TypedBuilder)]
struct Receivers {
    config_receiver: Receiver<Box<Config>, Option<Box<Config>>>,
    state_receiver: STReceiver<State>,
    frame_receiver: Receiver<Frame, Option<Frame>>,
    error_receiver: Receiver<String, Option<String>>,
}

#[derive(Debug)]
pub struct Page {
    engine: Engine<ContextWrapper>,
    config_dialog_state: Option<config_dialog::State>,
    configure_error: Option<String>,
    show_stress_gradients: bool,
    stress_tensor_component: Component,
    receivers: Receivers,
    selected_element_index: Option<usize>,
    selected_vertex_index: Option<usize>,
    plot_dialog_state: Option<plot_dialog::State>,
    selected_boundary_id: Option<BoundaryId>,
    rotation_x: f32,
    rotation_y: f32,
    slice_z: f32,
    slice_enabled: bool,
    analytics_history: Vec<AnalyticsPoint>,
    show_analytics: bool,
    show_broken_elements: bool,
    show_force_vectors: bool,
    auto_rotate: bool,
    // Animation state: used for smooth transitions and dynamic accents
    sidebar_anim: f32,
    analytics_anim: f32,
}

#[derive(Debug)]
pub enum MenuResponse {
    Noop(Page),
    EditMesh(Data<WithMesh>),
    EditBoundaryConditions(Data<WithBoundaryConditions>),
    EditShape(Data<WithShape>),
}

#[derive(Debug)]
pub enum Response {
    Noop(Page),
}

fn senders_and_receivers() -> (Senders, Receivers) {
    let (config_sender, config_receiver) = state_channel::with_default(1);
    let (state_sender, state_receiver) = state_channel::same_type_with_default(1);
    let (frame_sender, frame_receiver) = state_channel::with_default(1);
    let (error_sender, error_receiver) = state_channel::with_default(1);
    let senders = Senders::builder()
        .config_sender(config_sender)
        .state_sender(state_sender)
        .frame_sender(frame_sender)
        .error_sender(error_sender)
        .build();
    let receivers = Receivers::builder()
        .config_receiver(config_receiver)
        .state_receiver(state_receiver)
        .frame_receiver(frame_receiver)
        .error_receiver(error_receiver)
        .build();
    (senders, receivers)
}

impl From<Data<WithMesh>> for Page {
    fn from(project_data: Data<WithMesh>) -> Self {
        let (senders, receivers) = senders_and_receivers();
        Self::with_engine(Engine::new(project_data, senders), receivers)
    }
}

impl TryFrom<Data<WithCpdExportData>> for Page {
    type Error = String;

    fn try_from(project_data: Data<WithCpdExportData>) -> Result<Self, Self::Error> {
        let (senders, receivers) = senders_and_receivers();
        Engine::new_with_cpd_data(project_data, senders)
            .map(|engine| Self::with_engine(engine, receivers))
    }
}

#[derive(Debug, Default, Clone, Copy)]
enum FramePlotHoverResponse {
    #[default]
    Noop,
    ElementIndex(usize),
    VertexIndex(usize),
}


#[derive(Debug, Default, Clone, Copy)]
enum FramePreviewResponse {
    #[default]
    Noop,
    ElementSelected(usize),
    VertexSelected(usize),
}

use super::plot_utils::Projector;

impl Page {
    fn with_engine(engine: Engine<ContextWrapper>, receivers: Receivers) -> Self {
        Self {
            engine,
            config_dialog_state: None,
            configure_error: None,
            show_stress_gradients: true,
            stress_tensor_component: Component::XX,
            receivers,
            selected_element_index: None,
            selected_vertex_index: None,
            plot_dialog_state: None,
            selected_boundary_id: None,
            rotation_x: -0.5,
            rotation_y: 0.5,
            slice_z: 0.0,
            slice_enabled: false,
            analytics_history: Vec::new(),
            show_analytics: true,
            show_broken_elements: true,
            show_force_vectors: false,
            auto_rotate: false,
            sidebar_anim: 1.0,
            analytics_anim: 1.0,
        }
    }

    fn add_edit_menu(self, ui: &mut Ui) -> MenuResponse {
        puffin::profile_function!();
        #[derive(Debug, Default)]
        struct Response {
            edit_mesh: bool,
            edit_bc: bool,
            edit_shape: bool,
        }
        let opt = ui
            .menu_button("Edit", |ui| {
                let mut response = Response::default();
                if ui.button("Edit mesh").clicked() {
                    response.edit_mesh = true;
                    ui.close_menu();
                }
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
        if response.edit_mesh {
            MenuResponse::EditMesh(self.engine.take_project_data())
        } else if response.edit_bc {
            MenuResponse::EditBoundaryConditions(self.engine.take_project_data().without_mesh().0)
        } else if response.edit_shape {
            MenuResponse::EditShape(
                self.engine
                    .take_project_data()
                    .without_mesh()
                    .0
                    .without_boundary_conditions()
                    .0,
            )
        } else {
            MenuResponse::Noop(self)
        }
    }

    fn add_plot_menu(&mut self, ui: &mut Ui) {
        puffin::profile_function!();
        ui.menu_button("Plot", |ui| {
            let discard_plot =
                self.selected_element_index.is_some() && ui.button("Discard stress plot").clicked();
            if discard_plot {
                ui.close_menu();
                self.stop_recording_stress_data();
            }

            let discard_plot = self.selected_vertex_index.is_some()
                && ui.button("Discard displacement plot").clicked();
            if discard_plot {
                ui.close_menu();
                self.stop_recording_vertex_position();
            }

            let response = ui.button("Boundary average").on_hover_text(
                "Plot average displacement or force on a boundary. \n\
            Click to open a dialog from where you can choose the boundary.",
            );
            if response.clicked() {
                ui.close_menu();
                self.plot_dialog_state = Some(plot_dialog::State::new(
                    self.engine.plot_items().clone(),
                    self.engine.polygon_data().clone(),
                ));
            }

            let discard_plot = self.selected_boundary_id.is_some()
                && ui.button("Discard boundary average plot").clicked();
            if discard_plot {
                ui.close_menu();
                self.selected_boundary_id = None;
                self.engine.stop_recording_boundary_data();
            }
        });
    }

    #[must_use]
    pub fn add_menu_items(self, ui: &mut Ui) -> MenuResponse {
        puffin::profile_function!();
        let response = self.add_edit_menu(ui);
        let MenuResponse::Noop(mut page) = response else {
            return response;
        };
        page.add_plot_menu(ui);
        MenuResponse::Noop(page)
    }

    fn color_for_component(component: Component) -> Color32 {
        match component {
            Component::XX => Color32::RED,
            Component::XY => ORANGE,
            Component::XZ => Color32::LIGHT_BLUE,
            Component::YX => Color32::YELLOW,
            Component::YY => Color32::LIGHT_GREEN,
            Component::YZ => Color32::BROWN,
            Component::ZX => Color32::BLUE,
            Component::ZY => Color32::KHAKI,
            Component::ZZ => Color32::GREEN,
        }
    }

    fn instructions(ui: &mut Ui, state: &State) {
        puffin::profile_function!();
        egui::CollapsingHeader::new("ℹ️ Simulation Guide")
            .default_open(false)
            .show(ui, |ui| {
                ui.add_space(4.0);
                if state == &State::Unconfigured {
                    ui.label(egui::RichText::new("⚠️ System Unconfigured").color(Color32::from_rgb(251, 191, 36)).strong());
                    ui.label("Please configure the physics engine in the sidebar to begin.");
                    ui.add_space(8.0);
                }

                ui.scope(|ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;
                    
                    ui.label(egui::RichText::new("🖱 Interaction").strong());
                    ui.horizontal(|ui| {
                        ui.label("•");
                        ui.label("Left-click an element to track its stress history.");
                    });
                    ui.horizontal(|ui| {
                        ui.label("•");
                        ui.label("Right-click a node to track its displacement.");
                    });
                    ui.horizontal(|ui| {
                        ui.label("•");
                        ui.label("Right-click + Drag to rotate the 3D view.");
                    });
                    
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new("📊 Analytics").strong());
                    ui.label("Use the 'Plot' menu to track boundary averages and manage active plots.");
                    
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new("⚙️ Performance").strong());
                    ui.label("Disable 'Stress Gradients' in the sidebar for faster real-time processing.");
                });
                ui.add_space(8.0);
            });
    }

    #[must_use]
    pub fn add_contents(mut self, ui: &mut Ui) -> Response {
        puffin::profile_function!();
        self.engine.set_refresh_token(ui.ctx());
        ui.heading("Simulation");

        macro_rules! update_receivers {
            ( $( $receiver:ident ),*) => {
                $(
                    self.receivers
            .$receiver
            .update()
            .expect("Sender should not be dropped");
                )*
            };
        }
        update_receivers!(
            frame_receiver,
            state_receiver,
            config_receiver,
            error_receiver
        );

        if let Some(frame) = self.receivers.frame_receiver.data.as_ref() {
            let data = frame.data();
            let config = self.receivers.config_receiver.data.as_ref();
            if let Some(config) = config {
                let dt = *config.cpd_config().time_delta();
                let time = *frame.iterations() as f64 * dt.as_secs_f64();
                
                // Only add if time is newer
                if self.analytics_history.last().map(|p| p.time < time).unwrap_or(true) {
                    let total_strain_energy: f32 = data.elements().iter().map(|e| e.strain_energy()).sum();
                    let max_stress = *data.max_stress().index(self.stress_tensor_component);
                    
                    self.analytics_history.push(AnalyticsPoint {
                        time,
                        total_strain_energy: total_strain_energy as f64,
                        max_stress: max_stress as f64,
                    });
                    
                    // Keep last 1000 points for performance
                    if self.analytics_history.len() > 1000 {
                        self.analytics_history.remove(0);
                    }
                }
            }
        }

        Self::instructions(ui, &self.receivers.state_receiver.data);

        self.add_physics_sidebar(ui);

        bottom_panel::show("simulation_bottom_panel", ui, |ui| self.add_controls(ui));

        macro_rules! frame {
            () => {
                self.receivers.frame_receiver.data.as_ref()
            };
        }

        let element_opt = self
            .selected_element_index
            .and_then(|index| frame!().map(|frame| &frame.data().elements()[index]))
            .and_then(|element| element.stress_time_series().as_series());

        if let Some(series) = element_opt {
            SidePanel::left("simulation_left_plot_panel")
                .show_inside(ui, |ui| self.show_time_series_stress_plot(ui, series));
        }

        macro_rules! right_plot_panel {
            ( $add_contents:expr ) => {
                SidePanel::right("simulation_right_plot_panel").show_inside(ui, $add_contents);
            };
        }
        let node_opt = self
            .selected_vertex_index
            .and_then(|index| frame!().map(|frame| &frame.data().nodes()[index]))
            .and_then(|node| node.position_time_series().as_series());
        let boundary_avg_opt =
            frame!().and_then(|frame| frame.data().boundary_average_data().as_ref());
        match (node_opt, boundary_avg_opt) {
            (None, None) => {}
            (None, Some(data)) => {
                right_plot_panel!(|ui| {
                    self.show_time_series_boundary_average_data_plot(ui, data);
                });
            }
            (Some(series), None) => {
                right_plot_panel!(|ui| { self.show_time_series_displacement_plot(ui, series) });
            }
            (Some(series), Some(data)) => {
                right_plot_panel!(|ui| {
                    let size = ui.available_size();
                    let avg_plot_size = Vec2::new(size.x, size.y * 2.0 / 3.0);
                    ui.allocate_ui(avg_plot_size, |ui| {
                        self.show_time_series_boundary_average_data_plot(ui, data)
                    });
                    ui.separator();
                    self.show_time_series_displacement_plot(ui, series);
                });
            }
        }

        if self.show_analytics && !self.analytics_history.is_empty() {
            // Smooth slide-in: animate the panel width from 0→300 over 0.35s
            let panel_anim = ui.ctx().animate_bool_with_time(
                egui::Id::new("analytics_panel_anim"),
                true,
                0.35,
            );
            let panel_width = egui::lerp(0.0..=300.0, panel_anim);

            let glass_fill = if ui.visuals().dark_mode {
                egui::Color32::from_rgba_unmultiplied(16, 16, 24, 210)
            } else {
                egui::Color32::from_rgba_unmultiplied(248, 250, 255, 220)
            };

            SidePanel::right("simulation_analytics_panel")
                .resizable(true)
                .default_width(panel_width)
                .min_width(panel_width.min(300.0))
                .frame(egui::Frame::none()
                    .fill(glass_fill)
                    .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(99, 102, 241, 30)))
                    .inner_margin(8.0))
                .show_inside(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.add_space(8.0);
                        super::premium::premium_card(ui, "📊 Real-Time Analytics", |ui| {
                        
                        
                        ui.label(egui::RichText::new("Total Strain Energy (J)").small().strong());
                        Plot::new("energy_plot")
                            .height(140.0)
                            .allow_drag(false)
                            .allow_zoom(false)
                            .allow_scroll(false)
                            .show_axes([false, true])
                            .show(ui, |plot_ui| {
                                let points: Vec<[f64; 2]> = self.analytics_history.iter()
                                    .map(|p| [p.time, p.total_strain_energy])
                                    .collect();
                                plot_ui.line(Line::new(points).color(Color32::from_rgb(129, 140, 248)).width(2.0));
                            });
                        
                        ui.add_space(12.0);
                        
                        ui.label(egui::RichText::new(format!("Peak Stress ({})", self.stress_tensor_component)).small().strong());
                        Plot::new("max_stress_plot")
                            .height(140.0)
                            .allow_drag(false)
                            .allow_zoom(false)
                            .allow_scroll(false)
                            .show_axes([false, true])
                            .show(ui, |plot_ui| {
                                let points: Vec<[f64; 2]> = self.analytics_history.iter()
                                    .map(|p| [p.time, p.max_stress])
                                    .collect();
                                plot_ui.line(Line::new(points).color(Color32::from_rgb(248, 113, 113)).width(2.0));
                            });
                        });

                        ui.add_space(12.0);

                        super::premium::premium_card(ui, "📈 Metrics Summary", |ui| {
                            ui.add_space(4.0);

                            if let Some(latest) = self.analytics_history.last() {
                                ui.horizontal(|ui| {
                                    ui.label("Elapsed Time:");
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.strong(format!("{:.4} s", latest.time));
                                    });
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Energy Density:");
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.strong(format!("{:.3e} J", latest.total_strain_energy));
                                    });
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Peak Stress (σ):");
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.strong(Self::format_stress(latest.max_stress as f32));
                                    });
                                });
                            }

                            ui.add_space(10.0);
                            ui.separator();
                            ui.add_space(8.0);

                            ui.horizontal(|ui| {
                                if ui.button("⬇ Export CSV").clicked() {
                                    if let Some(path) = rfd::FileDialog::new()
                                        .set_file_name("simulation_data.csv")
                                        .add_filter("CSV", &["csv"])
                                        .save_file()
                                    {
                                        let mut csv = String::from("time,strain_energy,max_stress\n");
                                        for pt in &self.analytics_history {
                                            csv.push_str(&format!("{:.6},{:.6},{:.6}\n",
                                                pt.time, pt.total_strain_energy, pt.max_stress));
                                        }
                                        let _ = std::fs::write(&path, csv);
                                    }
                                }
                                if ui.button("🗑 Clear").clicked() {
                                    self.analytics_history.clear();
                                }
                            });
                        });
                        ui.add_space(20.0);
                    });
                });
        }

        match self.show_preview(ui) {
            FramePreviewResponse::Noop => {}
            FramePreviewResponse::ElementSelected(handle) => self.record_stress_data(handle),
            FramePreviewResponse::VertexSelected(index) => self.record_vertex_position(index),
        }

        if let Some(err) = &self.receivers.error_receiver.data {
            if error_dialog::show(err, ui.ctx()).closed() {
                self.receivers.error_receiver.data = None;
            }
        }

        let config = Self::input_dialog_and_error_ui(
            ui,
            &mut self.config_dialog_state,
            &mut self.configure_error,
        );
        if let Some(config) = config {
            self.engine.configure(config);
        }

        if let Some(state) = &mut self.plot_dialog_state {
            use plot_dialog::Response;
            match plot_dialog::show(ui.ctx(), state) {
                Response::Noop => {}
                Response::Cancel => {
                    self.plot_dialog_state = None;
                }
                Response::BoundaryId(id) => {
                    self.plot_dialog_state = None;
                    if self.selected_boundary_id != Some(id) {
                        self.selected_boundary_id = Some(id);
                        self.engine.record_boundary_data(id);
                    }
                }
            }
        }

        Response::Noop(self)
    }

    fn add_physics_sidebar(&mut self, ui: &mut Ui) {
        puffin::profile_function!();
        use crate::model::engine::State;

        // Smooth slide-in on first render
        let sidebar_anim = ui.ctx().animate_bool_with_time(
            egui::Id::new("physics_sidebar_anim"), true, 0.3
        );
        let sidebar_width = egui::lerp(0.0..=280.0, sidebar_anim);

        let glass_fill = if ui.visuals().dark_mode {
            egui::Color32::from_rgba_unmultiplied(14, 14, 22, 215)
        } else {
            egui::Color32::from_rgba_unmultiplied(250, 252, 255, 220)
        };

        SidePanel::left("simulation_physics_panel")
            .resizable(true)
            .default_width(sidebar_width)
            .min_width(sidebar_width.min(280.0))
            .frame(egui::Frame::none()
                .fill(glass_fill)
                .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(99, 102, 241, 25)))
                .inner_margin(8.0))
            .show_inside(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(8.0);
                    
                    // --- Physics & Material Card ---
                    super::premium::premium_card(ui, "🧬 Physics & Material", |ui| {
                        let _state = self.receivers.state_receiver.data;
                        let config = self.receivers.config_receiver.data.as_ref();

                        if let Some(config) = config {
                            let mp = config.cpd_config().material_props();
                            let bp = mp.bulk_props();

                            ui.horizontal(|ui| {
                                ui.label("Density:");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.strong(format!("{} kg/m³", bp.density()));
                                });
                            });
                            ui.horizontal(|ui| {
                                ui.label("Damping:");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.strong(format!("{:.4}", bp.damping()));
                                });
                            });

                            ui.separator();

                            match mp {
                                cpd::MaterialProps::Isotropic(p) => {
                                    ui.label(egui::RichText::new("Isotropic Model").italics().small());
                                    ui.horizontal(|ui| {
                                        ui.label("Modulus (E):");
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.strong(format!("{:.2e} Pa", p.elasticity_modulus()));
                                        });
                                    });
                                    ui.horizontal(|ui| {
                                        ui.label("Poisson (ν):");
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            ui.strong(format!("{:.2}", p.poissons_ratio()));
                                        });
                                    });
                                }
                                cpd::MaterialProps::Orthotropic(p) => {
                                    ui.label(egui::RichText::new("Orthotropic Model").italics().small());
                                    ui.label(format!("Ex: {:.2e}", p.elasticity_modulus_x()));
                                    ui.label(format!("Ey: {:.2e}", p.elasticity_modulus_y()));
                                }
                            }
                            
                            ui.add_space(12.0);
                            if ui.button(format!("{} Edit Material Properties", unicode_symbols::GEAR)).clicked() {
                                let mesh = self.engine.project_data().state().mesh.clone();
                                self.config_dialog_state.replace(config_dialog::State::new(config, mesh));
                            }
                        } else {
                            ui.vertical_centered(|ui| {
                                ui.add_space(10.0);
                                ui.colored_label(ORANGE, "Engine not configured");
                                if ui.button("🚀 Initialize Solver").clicked() {
                                    let mesh = self.engine.project_data().state().mesh.clone();
                                    self.config_dialog_state.replace(config_dialog::State::default(mesh));
                                }
                                ui.add_space(10.0);
                            });
                        }
                    });

                    ui.add_space(12.0);

                    // --- Simulation Config Card ---
                    if let Some(config) = self.receivers.config_receiver.data.as_ref() {
                        super::premium::premium_card(ui, "⏱ Simulation Control", |ui| {
                            ui.horizontal(|ui| {
                                ui.label("Total Duration:");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.strong(format!("{:.2} s", config.cpd_config().duration().as_secs_f32()));
                                });
                            });
                            ui.horizontal(|ui| {
                                ui.label("Time Step (Δt):");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.strong(format!("{:.1e} s", config.cpd_config().time_delta().as_secs_f64()));
                                });
                            });
                            ui.horizontal(|ui| {
                                ui.label("Refresh Sync:");
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(format!("{} steps", config.refresh_period()));
                                });
                            });
                        });
                        ui.add_space(12.0);
                    }

                    // --- Visualization Settings ---
                    super::premium::premium_card(ui, "👁 Visualization", |ui| {
                        ui.checkbox(&mut self.show_analytics, "Real-time Analytics HUD");
                        ui.checkbox(&mut self.auto_rotate, "Continuous Auto-Rotation");
                        ui.checkbox(&mut self.slice_enabled, "Enable Slicing Plane");
                        if self.slice_enabled {
                            ui.indent("slice_indent", |ui| {
                                ui.add(egui::Slider::new(&mut self.slice_z, -10.0..=10.0).text("Z-Offset"));
                            });
                        }
                        
                        ui.separator();
                        
                        ui.checkbox(&mut self.show_stress_gradients, "Color Stress Gradients");
                        ui.checkbox(&mut self.show_broken_elements, "Highlight Fracture Zones");
                        ui.checkbox(&mut self.show_force_vectors, "Visualize Force Vectors");
                        
                        if self.show_stress_gradients {
                            ui.add_space(8.0);
                            ui.label(egui::RichText::new("Stress Component").small().strong());
                            egui::Grid::new("stress_comp_grid").spacing([8.0, 4.0]).show(ui, |ui| {
                                let mut count = 0;
                                for component in nalgebra_ext::matrix3::Component::iter() {
                                    ui.radio_value(
                                        &mut self.stress_tensor_component,
                                        component,
                                        egui::RichText::new(component.to_string()).small(),
                                    );
                                    count += 1;
                                    if count % 3 == 0 { ui.end_row(); }
                                }
                            });
                        }
                    });
                        
                    ui.add_space(12.0);
                    
                    // --- View & Navigation ---
                    super::premium::premium_card(ui, "🎮 Viewport", |ui| {
                        ui.vertical_centered_justified(|ui| {
                            if ui.button("⟳ Reset Camera View").clicked() {
                                self.rotation_x = -0.5;
                                self.rotation_y = 0.5;
                            }
                        });
                        ui.add_space(4.0);
                        ui.vertical(|ui| {
                            ui.small("🖱 Rotate: Right-click + Drag");
                            ui.small("🔍 Zoom: Ctrl + Scroll");
                            ui.small("✋ Pan: Left-click + Drag");
                        });
                    });

                    ui.add_space(20.0);
                });
            });
    }

    fn record_stress_data(&mut self, index: usize) {
        puffin::profile_function!();
        if self.selected_element_index == Some(index) {
            return;
        }
        self.stop_recording_stress_data();
        self.engine.record_stress_data_of_element(index);
        self.selected_element_index = Some(index);
    }

    fn stop_recording_stress_data(&mut self) {
        puffin::profile_function!();
        if let Some(handle) = self.selected_element_index.take() {
            self.engine.stop_recording_stress_data(handle);
        }
    }

    fn record_vertex_position(&mut self, index: usize) {
        puffin::profile_function!();
        if self.selected_vertex_index == Some(index) {
            return;
        }
        self.stop_recording_vertex_position();
        self.engine.record_vertex_position(index);
        self.selected_vertex_index = Some(index);
    }

    fn stop_recording_vertex_position(&mut self) {
        puffin::profile_function!();
        if let Some(index) = self.selected_vertex_index.take() {
            self.engine.stop_recording_vertex_position(index);
        }
    }

    fn add_controls(&mut self, ui: &mut Ui) {
        puffin::profile_function!();
        use crate::model::engine::State;
        let state = self.receivers.state_receiver.data;

        if state == State::Unconfigured {
            ui.horizontal(|ui| {
                super::premium::status_dot(ui, false);
                ui.label(egui::RichText::new("Configure physics to begin simulation").italics().weak());
            });
            return;
        }

        // Smooth transition: animate the control bar background tint on state change
        let is_running = state == State::Running;
        let run_anim = ui.ctx().animate_bool_with_time(
            egui::Id::new("sim_run_anim"), is_running, 0.4
        );
        // Paint a subtle animated accent glow behind the control bar
        let bar_rect = ui.max_rect();
        let glow_alpha = (run_anim * 18.0) as u8;
        ui.painter().rect_filled(
            bar_rect,
            0.0,
            egui::Color32::from_rgba_unmultiplied(99, 102, 241, glow_alpha),
        );

        ui.horizontal(|ui| {
            // --- Left: Status dot + Simulation Stats ---
            ui.horizontal(|ui| {
                super::premium::status_dot(ui, is_running);
                ui.add_space(4.0);

                let state_label = match state {
                    State::Running => egui::RichText::new("RUNNING").size(10.5)
                        .color(egui::Color32::from_rgb(74, 222, 128)).strong(),
                    State::Paused  => egui::RichText::new("PAUSED").size(10.5)
                        .color(egui::Color32::from_rgb(251, 191, 36)).strong(),
                    _              => egui::RichText::new("READY").size(10.5).weak(),
                };
                ui.label(state_label);

                ui.add_space(16.0);

                if let Some(frame) = self.receivers.frame_receiver.data.as_ref() {
                    let data = frame.data();
                    ui.label(egui::RichText::new(format!("{} {}", unicode_symbols::BULLET, data.nodes().len())).small().weak());
                    ui.label(egui::RichText::new("nodes").small().weak());
                    ui.add_space(8.0);
                    ui.label(egui::RichText::new(format!("🔺 {}", data.elements().len())).small().weak());
                    ui.label(egui::RichText::new("elements").small().weak());
                    let broken = data.elements().iter().filter(|e| *e.is_broken()).count();
                    if broken > 0 {
                        ui.add_space(8.0);
                        ui.colored_label(egui::Color32::from_rgb(248, 113, 113), format!("💔 {broken} broken"));
                    }
                }
            });

            // --- Center: Playback HUD ---
            let available_width = ui.available_width();
            ui.allocate_ui_at_rect(egui::Rect::from_center_size(
                ui.cursor().center() + egui::vec2(available_width / 2.0 - 60.0, 0.0),
                egui::vec2(120.0, 32.0),
            ), |ui| {
                ui.horizontal(|ui| {
                    let frame = self.receivers.frame_receiver.data.as_ref();
                    let progress = frame.map(|f| *f.progress()).unwrap_or_default();
                    if progress > 0.0 {
                        if ui.button(egui::RichText::new(unicode_symbols::REFRESH).size(16.0))
                            .on_hover_text("Reset simulation").clicked() {
                            self.engine.rewind();
                        }
                    }
                    self.playback_toggle(ui, state);
                });
            });

            // --- Right: Animated Progress + Runtime ---
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let frame = self.receivers.frame_receiver.data.as_ref();

                if let Some(runtime) = frame.and_then(|f| *f.runtime()) {
                    ui.label(egui::RichText::new(format!("{runtime:#?}")).small().weak());
                    ui.label(egui::RichText::new("runtime:").small().weak());
                }
                ui.add_space(12.0);

                if let Some(f) = frame {
                    if let Some(total) = f.total_iterations() {
                        let progress = *f.progress();

                        // Smooth color lerp: blue when idle → indigo-violet when running
                        let r = egui::lerp(79.0..=99.0, run_anim) as u8;
                        let g = egui::lerp(70.0..=60.0, run_anim) as u8;
                        let b = egui::lerp(229.0..=241.0, run_anim) as u8;
                        let bar_color = egui::Color32::from_rgb(r, g, b);

                        ui.add(egui::ProgressBar::new(progress)
                            .show_percentage()
                            .desired_width(120.0)
                            .rounding(egui::Rounding::same(4.0))
                            .fill(bar_color)
                        );
                        ui.label(egui::RichText::new(format!("{}/{}", f.iterations(), total)).small().weak());
                    }
                }
            });
        });
    }

    fn playback_toggle(&mut self, ui: &mut Ui, state: State) {
        puffin::profile_function!();
        let symbol = if state == State::Running {
            unicode_symbols::PAUSE
        } else if state == State::Paused {
            unicode_symbols::PLAY
        } else {
            return;
        };
        shortcut!(PLAYBACK, Modifiers::NONE, Key::Space);
        
        let button = Button::new(egui::RichText::new(symbol).size(20.0))
            .shortcut_text(ui.ctx().format_shortcut(&PLAYBACK_SHORTCUT))
            .rounding(egui::Rounding::same(6.0))
            .stroke(ui.visuals().widgets.inactive.bg_stroke);
            
        let response = ui.add(button)
            .on_hover_text(if state == State::Running {
                "Pause simulation (Space)"
            } else {
                "Resume simulation (Space)"
            });
            
        let toggle_playback = response.clicked() || super::consume_shortcut(ui, &PLAYBACK_SHORTCUT);
        if !toggle_playback {
            return;
        }
        if state == State::Running {
            self.engine.pause();
        } else {
            self.engine.play();
        }
    }

    fn plot_series_for_vector(
        series: &[TimeStampedValue<Vector3<f32>>],
        index: usize,
    ) -> Vec<[f64; 2]> {
        puffin::profile_function!();
        series
            .par_iter()
            .map(|value| [*value.time_stamp() as f64, value.value()[index] as f64])
            .collect()
    }

    fn default_open_collapsing_plot<T, I, S>(
        heading: T,
        ui: &mut Ui,
        plot_id: I,
        plot_cursor_group_id: &'static str,
        plot_y_label: &'static str,
        plot_series: S,
        plot_color: Color32,
    ) where
        T: Into<WidgetText>,
        I: Hash,
        S: Fn() -> Vec<[f64; 2]>,
    {
        CollapsingHeader::new(heading)
            .default_open(true)
            .show(ui, |ui| {
                Plot::new(plot_id)
                    .link_cursor(plot_cursor_group_id, true, true)
                    .custom_x_axes(vec![AxisHints::new_x().label("Duration")])
                    .custom_y_axes(vec![AxisHints::new_y().label(plot_y_label)])
                    .show(ui, |ui| {
                        ui.line(Line::new(plot_series()).color(plot_color));
                    })
            });
    }

    fn show_time_series_displacement_plot(
        &self,
        ui: &mut Ui,
        series: &[TimeStampedValue<Vector3<f32>>],
    ) {
        puffin::profile_function!();
        ui.label("Displacement plot");
        macro_rules! id_source {
            ( $comp:literal ) => {
                const_format::formatcp!("simulation_displacement_{}_plot", $comp)
            };
        }
        macro_rules! plot {
            ( $desired_size:expr, $comp:literal, $index:expr, $color:expr ) => {
                ui.allocate_ui($desired_size, |ui| {
                    Self::default_open_collapsing_plot(
                        $comp,
                        ui,
                        id_source!($comp),
                        "simulation_displacement_plot_group",
                        "Displacement",
                        || Self::plot_series_for_vector(series, $index),
                        $color,
                    )
                });
            };
        }
        let size = ui.available_size();
        let desired_size = Vec2::new(size.x, size.y / 3.0 - ui.spacing().item_spacing.y);
        plot!(desired_size, "Dx", 0, Color32::RED);
        plot!(desired_size, "Dy", 1, Color32::YELLOW);
        plot!(desired_size, "Dz", 2, Color32::GREEN);
    }

    fn plot_series_for_stress_component(
        series: &[TimeStampedValue<Matrix3<f32>>],
        component: Component,
    ) -> Vec<[f64; 2]> {
        puffin::profile_function!();
        series
            .par_iter()
            .map(|value| {
                [
                    *value.time_stamp() as f64,
                    *value.value().index(component) as f64,
                ]
            })
            .collect()
    }

    fn show_time_series_stress_plot(&self, ui: &mut Ui, series: &[TimeStampedValue<Matrix3<f32>>]) {
        puffin::profile_function!();
        ui.label("Stress plot");
        let size = ui.available_size();
        let desired_size = Vec2::new(size.x, size.y / 4.0 - ui.spacing().item_spacing.y);
        Component::iter().for_each(|component| {
            ui.allocate_ui(desired_size, |ui| {
                Self::default_open_collapsing_plot(
                    format!("E{component}"),
                    ui,
                    format!("simulation_stress_{component}_plot"),
                    "simulation_stress_plot_group",
                    "Stress",
                    || Self::plot_series_for_stress_component(series, component),
                    Self::color_for_component(component),
                )
            });
        });
    }

    fn show_time_series_boundary_average_data_plot(&self, ui: &mut Ui, data: &BoundaryAverage) {
        puffin::profile_function!();
        ui.label("Boundary average plot");
        let size = ui.available_size();
        macro_rules! id_source {
            ( $comp:literal ) => {
                const_format::formatcp!("simulation_boundary_average_{}_plot", $comp)
            };
        }
        macro_rules! vector_series {
            ( $series:expr, $index:expr ) => {
                || {
                    $series
                        .par_iter()
                        .map(|tsv| [*tsv.time_stamp() as f64, tsv.value()[$index] as f64])
                        .collect()
                }
            };
            ($series:expr, $kind:ident, $index:expr) => {
                || {
                    $series
                        .par_iter()
                        .map(|tsv| [*tsv.time_stamp() as f64, tsv.value().$kind()[$index] as f64])
                        .collect()
                }
            };
        }
        macro_rules! vector_plot {
            ($desired_size:expr, $vector_name:literal, $comp:literal, $series:expr, $color:expr) => {
                ui.allocate_ui($desired_size, |ui| {
                    Self::default_open_collapsing_plot(
                        $comp,
                        ui,
                        id_source!($comp),
                        "simulation_boundary_average_plot_group",
                        $vector_name,
                        $series,
                        $color,
                    );
                });
            };
        }
        match data {
            BoundaryAverage::Force(series) => {
                let desired_size = Vec2::new(size.x, size.y / 3.0 - ui.spacing().item_spacing.y);
                vector_plot!(
                    desired_size,
                    "Force",
                    "Fx",
                    vector_series!(series, 0),
                    Color32::RED
                );
                vector_plot!(
                    desired_size,
                    "Force",
                    "Fy",
                    vector_series!(series, 1),
                    Color32::YELLOW
                );
                vector_plot!(
                    desired_size,
                    "Force",
                    "Fz",
                    vector_series!(series, 2),
                    Color32::GREEN
                );
            }
            BoundaryAverage::Displacement(series) => {
                let desired_size = Vec2::new(size.x, size.y / 3.0 - ui.spacing().item_spacing.y);
                vector_plot!(
                    desired_size,
                    "Displacement",
                    "Dx",
                    vector_series!(series, 0),
                    Color32::RED
                );
                vector_plot!(
                    desired_size,
                    "Displacement",
                    "Dy",
                    vector_series!(series, 1),
                    Color32::YELLOW
                );
                vector_plot!(
                    desired_size,
                    "Displacement",
                    "Dz",
                    vector_series!(series, 2),
                    Color32::GREEN
                );
            }
            BoundaryAverage::ForceAndDisplacement(series) => {
                let desired_size = Vec2::new(size.x, size.y / 6.0 - ui.spacing().item_spacing.y);
                vector_plot!(
                    desired_size,
                    "Force",
                    "Fx",
                    vector_series!(series, force, 0),
                    Color32::RED
                );
                vector_plot!(
                    desired_size,
                    "Force",
                    "Fy",
                    vector_series!(series, force, 1),
                    ORANGE
                );
                vector_plot!(
                    desired_size,
                    "Force",
                    "Fz",
                    vector_series!(series, force, 2),
                    Color32::KHAKI
                );
                vector_plot!(
                    desired_size,
                    "Displacement",
                    "Dx",
                    vector_series!(series, displacement, 0),
                    Color32::YELLOW
                );
                vector_plot!(
                    desired_size,
                    "Displacement",
                    "Dy",
                    vector_series!(series, displacement, 1),
                    Color32::LIGHT_GREEN
                );
                vector_plot!(
                    desired_size,
                    "Displacement",
                    "Dz",
                    vector_series!(series, displacement, 2),
                    Color32::GREEN
                );
            }
        }
    }

    fn show_preview(&mut self, ui: &mut Ui) -> FramePreviewResponse {
        puffin::profile_function!();
        CentralPanel::default()
            .frame(egui::Frame::default())
            .show_inside(ui, |ui| self.preview_contents(ui))
            .inner
    }




    fn preview_contents(&mut self, ui: &mut Ui) -> FramePreviewResponse {
        puffin::profile_function!();
        let auto_bounds = self.receivers.frame_receiver.data.is_none();
        let plot_config = || {
            plot_utils::plot_without_clutter("simulation_preview_plot")
                .data_aspect(1.0)
                .auto_bounds(Vec2b::new(auto_bounds, auto_bounds))
                .show_axes(false)
                .allow_double_click_reset(false)
        };

        let frame = self.receivers.frame_receiver.data.clone();
        let Some(frame) = frame else {
            plot_config().show(ui, |ui| {
                let geometry = self.engine.polygon_data().plot_geometry();
                plot_utils::plot_cached_geometry(ui, geometry, plot_utils::default_transform);
            });
            return FramePreviewResponse::Noop;
        };

        let data = frame.data();
        let projector = Projector::new(self.rotation_x, self.rotation_y);
        
        // Optimization: Parallel projection of all nodes once per frame
        let projected_nodes: Vec<[f64; 2]> = data.nodes().par_iter().map(|node| {
            let p = node.position();
            projector.project([p.x, p.y, p.z])
        }).collect();

        let plot_response = plot_config().show(ui, |ui| {
            if ui.response().dragged_by(egui::PointerButton::Secondary) {
                let delta = ui.response().drag_delta();
                self.rotation_y += delta.x * 0.01;
                self.rotation_x += delta.y * 0.01;
            }

            if self.auto_rotate {
                self.rotation_y += 0.01;
                ui.ctx().request_repaint();
            }

            let result = self.plot_frame_optimized(ui, data, &projected_nodes, &projector);
            gnomon::draw_gnomon(ui, &mut self.rotation_x, &mut self.rotation_y);
            result
        });
        
        let response = plot_response.response;
        let response = match plot_response.inner {
            FramePlotHoverResponse::Noop => response,
            FramePlotHoverResponse::ElementIndex(index) => response.on_hover_ui_at_pointer(|ui| {
                let element = &frame.data().elements()[index];
                ui.label(Self::format_stress(
                    *element.stress().index(self.stress_tensor_component),
                ));
                ui.label(format!("Strain energy: {:.2}", element.strain_energy()));
                ui.label("Click to plot stress");
            }),
            FramePlotHoverResponse::VertexIndex(index) => response.on_hover_ui_at_pointer(|ui| {
                let node = &frame.data().nodes()[index];
                ui.label(format!(
                    "Position: {:.2}i + {:.2}j + {:.2}k",
                    node.position().x,
                    node.position().y,
                    node.position().z
                ));
                ui.label("Click to plot displacement");
            }),
        };

        if !response.clicked() {
            return FramePreviewResponse::Noop;
        };

        match plot_response.inner {
            FramePlotHoverResponse::Noop => FramePreviewResponse::Noop,
            FramePlotHoverResponse::ElementIndex(handle) => {
                FramePreviewResponse::ElementSelected(handle)
            }
            FramePlotHoverResponse::VertexIndex(index) => {
                FramePreviewResponse::VertexSelected(index)
            }
        }
    }


    fn p_is_inside_abc(a: &[f32; 2], b: &[f32; 2], c: &[f32; 2], p: [f32; 2]) -> bool {
        puffin::profile_function!();
        let d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        let ba = ((b[1] - c[1]) * (p[0] - c[0]) + (c[0] - b[0]) * (p[1] - c[1])) / d;
        let bb = ((c[1] - a[1]) * (p[0] - c[0]) + (a[0] - c[0]) * (p[1] - c[1])) / d;
        let bc = 1.0 - ba - bb;
        ba >= 0.0 && bb >= 0.0 && bc >= 0.0
    }

    fn format_stress(stress: f32) -> String {
        puffin::profile_function!();
        let stress_abs = stress.abs();
        let sign = if stress_abs == 0.0 || stress.is_sign_positive() {
            char::default()
        } else {
            '-'
        };
        let stress = stress_abs;
        macro_rules! fmt {
            ( $stress:expr, $unit:expr ) => {
                format!("Stress: {sign}{:.2} {}", $stress, $unit)
            };
        }
        if stress >= 9e8 {
            fmt!(stress / 1e9, "GPa")
        } else if stress >= 9e5 {
            fmt!(stress / 1e6, "MPa")
        } else if stress >= 9e2 {
            fmt!(stress / 1e3, "kPa")
        } else {
            fmt!(stress, "Pa")
        }
    }


    fn plot_frame_optimized(
        &self, 
        ui: &mut PlotUi, 
        data: &ExportData, 
        projected_nodes: &[[f64; 2]],
        projector: &Projector
    ) -> FramePlotHoverResponse {
        puffin::profile_function!();
        let result = if self.show_stress_gradients {
            self.plot_stress_gradients_optimized(ui, data, projected_nodes)
        } else {
            ui.points(
                Points::new(projected_nodes.to_vec())
                    .radius(1.0)
                    .color(super::on_primary_color(ui.ctx())),
            );
            FramePlotHoverResponse::Noop
        };
        
        if self.show_force_vectors {
            self.plot_force_vectors_optimized(ui, data, projected_nodes, projector);
        }
        if self.show_stress_gradients {
            self.plot_colorbar(ui, data);
        }
        result
    }

    fn plot_stress_gradients_optimized(
        &self, 
        ui: &mut PlotUi, 
        data: &ExportData,
        projected_nodes: &[[f64; 2]]
    ) -> FramePlotHoverResponse {
        puffin::profile_function!();
        let min_stress = *data.min_stress().index(self.stress_tensor_component);
        let max_stress = *data.max_stress().index(self.stress_tensor_component);
        let stress_range = max_stress - min_stress;

        let mut hover_result = FramePlotHoverResponse::Noop;
        let pointer_coords = ui.pointer_coordinate();

        for (index, element) in data.elements().iter().enumerate() {
            let is_broken = *element.is_broken();
            if is_broken && !self.show_broken_elements {
                continue;
            }

            let indices = element.indices();
            
            if self.slice_enabled {
                let z_avg = (data.node_position(indices[0])[2] + 
                             data.node_position(indices[1])[2] + 
                             data.node_position(indices[2])[2] + 
                             data.node_position(indices[3])[2]) / 4.0;
                if z_avg < self.slice_z {
                    continue;
                }
            }

            let p0 = projected_nodes[indices[0]];
            let p1 = projected_nodes[indices[1]];
            let p2 = projected_nodes[indices[2]];
            let p3 = projected_nodes[indices[3]];

            let color = if is_broken {
                // Broken elements: animated pulsing red
                let t = ui.ctx().input(|i| i.time) as f32;
                let pulse = (t * 3.0).sin() * 0.5 + 0.5;
                let alpha = (80.0 + pulse * 60.0) as u8;
                egui::Color32::from_rgba_unmultiplied(220, 30, 30, alpha)
            } else {
                let stress = *element.stress().index(self.stress_tensor_component);
                let t = if stress_range == 0.0 { 1.0 } else { (max_stress - stress) / stress_range };

                // Base hue from stress (blue=low, red=high)
                let base_hsv = Hsva {
                    h: egui::lerp(0.0..=(2.0 / 3.0), t),
                    s: 0.9,
                    v: 1.0,
                    a: 1.0,
                };
                let base: egui::Color32 = base_hsv.into();

                // Depth-based ambient occlusion: compute average z of element in world space
                let z0 = data.node_position(indices[0])[2];
                let z1 = data.node_position(indices[1])[2];
                let z2 = data.node_position(indices[2])[2];
                let z3 = data.node_position(indices[3])[2];
                let avg_z = (z0 + z1 + z2 + z3) / 4.0;

                // Rotate z by current view angle to get view-space depth
                let (_sy, cy) = self.rotation_y.sin_cos();
                let view_z = avg_z * cy; // simplified depth in view space

                let depth_factor = ((view_z * 0.5 + 0.5) as f32).clamp(0.55, 1.0);

                let brightness = depth_factor; // we skip face lighting since we cull backfaces

                let [r, g, b, a] = base.to_array();
                egui::Color32::from_rgba_unmultiplied(
                    (r as f32 * brightness) as u8,
                    (g as f32 * brightness) as u8,
                    (b as f32 * brightness) as u8,
                    a,
                )
            };

            let faces = [
                [p0, p1, p2],
                [p0, p2, p3],
                [p0, p3, p1],
                [p1, p3, p2],
            ];

            let stroke = Stroke::new(if is_broken { 0.5 } else { 0.35 }, 
                                     if is_broken { Color32::DARK_RED } else { super::on_primary_color(ui.ctx()) });

            for face in faces {
                let edge1_x = face[1][0] - face[0][0];
                let edge1_y = face[1][1] - face[0][1];
                let edge2_x = face[2][0] - face[0][0];
                let edge2_y = face[2][1] - face[0][1];
                let normal_z = edge1_x * edge2_y - edge1_y * edge2_x;

                // Draw only the faces with positive projected area.
                // Because a tetrahedron is a closed surface, exactly 1 or 2 faces 
                // will have positive area, forming the exact convex 2D silhouette.
                if normal_z > 0.0 {
                    ui.polygon(
                        Polygon::new(face.to_vec())
                            .stroke(stroke)
                            .fill_color(color),
                    );
                }
            }

            if let Some(coords) = pointer_coords {
                if matches!(hover_result, FramePlotHoverResponse::Noop) {
                    let p = [coords.x as f32, coords.y as f32];
                    let pf0 = [p0[0] as f32, p0[1] as f32];
                    let pf1 = [p1[0] as f32, p1[1] as f32];
                    let pf2 = [p2[0] as f32, p2[1] as f32];
                    let pf3 = [p3[0] as f32, p3[1] as f32];

                    if Self::p_is_inside_abc(&pf0, &pf1, &pf2, p) ||
                       Self::p_is_inside_abc(&pf0, &pf1, &pf3, p) ||
                       Self::p_is_inside_abc(&pf0, &pf2, &pf3, p) ||
                       Self::p_is_inside_abc(&pf1, &pf2, &pf3, p) {
                        hover_result = FramePlotHoverResponse::ElementIndex(index);
                    }
                }
            }
        }
        hover_result
    }

    fn plot_force_vectors_optimized(
        &self, 
        ui: &mut PlotUi, 
        data: &ExportData,
        projected_nodes: &[[f64; 2]],
        projector: &Projector
    ) {
        puffin::profile_function!();
        let max_force: f32 = data.nodes()
            .iter()
            .map(|n| n.force().norm())
            .fold(0.0_f32, f32::max);
        if max_force < 1e-6 { return; }
        let scale = 0.3 / max_force;

        for (i, node) in data.nodes().iter().enumerate() {
            let f = node.force();
            if f.norm_squared() < 1e-8 { continue; }

            let p = node.position();
            let tip = [p.x + f.x * scale, p.y + f.y * scale, p.z + f.z * scale];
            let from = projected_nodes[i];
            let to = projector.project(tip);
            
            ui.line(Line::new(vec![from, to]).color(ORANGE).width(0.8));
        }
    }


    /// Draw a stress colorbar in the top-right corner of the plot
    fn plot_colorbar(&self, ui: &mut PlotUi, data: &ExportData) {
        puffin::profile_function!();
        let min_stress = *data.min_stress().index(self.stress_tensor_component);
        let max_stress = *data.max_stress().index(self.stress_tensor_component);

        // Draw 20 stacked colored rectangles to form a gradient bar
        let steps = 20usize;
        let bounds = ui.plot_bounds();
        let bar_x_min = bounds.max()[0] - (bounds.max()[0] - bounds.min()[0]) * 0.06;
        let bar_x_max = bounds.max()[0] - (bounds.max()[0] - bounds.min()[0]) * 0.02;
        let bar_y_min = bounds.min()[1] + (bounds.max()[1] - bounds.min()[1]) * 0.05;
        let bar_y_max = bounds.max()[1] - (bounds.max()[1] - bounds.min()[1]) * 0.05;
        let step_h = (bar_y_max - bar_y_min) / steps as f64;

        for i in 0..steps {
            let t = i as f64 / (steps - 1) as f64;
            // t=0 → red (high stress), t=1 → blue (low stress)
            let color = Hsva { h: egui::lerp(0.0..=(2.0_f32 / 3.0), t as f32), s: 1.0, v: 1.0, a: 0.9 };
            let y_bot = bar_y_min + step_h * i as f64;
            let y_top = y_bot + step_h;
            ui.polygon(
                Polygon::new(vec![
                    [bar_x_min, y_bot], [bar_x_max, y_bot],
                    [bar_x_max, y_top], [bar_x_min, y_top],
                ])
                .fill_color(color)
                .stroke(Stroke::NONE),
            );
        }

        // Labels at top (max) and bottom (min)
        let fmt = |v: f32| Self::format_stress(v);
        ui.text(egui_plot::Text::new(
            PlotPoint::new(bar_x_min, bar_y_max),
            egui::RichText::new(fmt(max_stress)).size(9.0).strong(),
        ));
        ui.text(egui_plot::Text::new(
            PlotPoint::new(bar_x_min, bar_y_min),
            egui::RichText::new(fmt(min_stress)).size(9.0).strong(),
        ));
    }

    #[must_use]
    fn input_dialog_and_error_ui(
        ui: &mut Ui,
        dialog_state: &mut Option<config_dialog::State>,
        configure_error: &mut Option<String>,
    ) -> Option<Box<Config>> {
        if let Some(err) = configure_error {
            if error_dialog::show(err, ui.ctx()).closed() {
                *configure_error = None;
            }
            return None;
        }

        let mut state = dialog_state.take()?;
        use config_dialog::Response;
        match config_dialog::show(&mut state, ui.ctx()) {
            Response::Noop => {
                *dialog_state = Some(state);
                None
            }
            Response::ConfigResult(result) => match result {
                Ok(config) => Some(config),
                Err(err) => {
                    *dialog_state = Some(state);
                    *configure_error = err.into();
                    None
                }
            },
            Response::Cancel => None,
        }
    }
}

mod serde_impl {
    use super::*;
    use serde::{de, Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Debug, Serialize, Deserialize)]
    enum WrappedProjectData {
        WithCpdData(Box<Data<WithCpdExportData>>),
        WithMesh(Data<WithMesh>),
    }

    impl Serialize for Page {
        fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
        where
            S: Serializer,
        {
            let project_data = self.engine.project_data().clone();
            let project_data = match &self.receivers.frame_receiver.data {
                Some(frame) => WrappedProjectData::WithCpdData(Box::new(
                    project_data.with_export_data(frame.data().clone()),
                )),
                None => WrappedProjectData::WithMesh(project_data),
            };
            project_data.serialize(serializer)
        }
    }

    impl<'de> Deserialize<'de> for Page {
        fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
        where
            D: Deserializer<'de>,
        {
            WrappedProjectData::deserialize(deserializer).and_then(|wpd| {
                match wpd {
                    WrappedProjectData::WithCpdData(project_data) => Page::try_from(*project_data),
                    WrappedProjectData::WithMesh(project_data) => Ok(Page::from(project_data)),
                }
                .map_err(de::Error::custom)
            })
        }
    }
}
