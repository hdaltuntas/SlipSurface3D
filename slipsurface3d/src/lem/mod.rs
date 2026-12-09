pub mod column_grid;
pub mod columns;
pub mod common;
pub mod rigorous;
pub mod simplified;

pub use column_grid::{ColumnDiscretizationError, ColumnGrid, ColumnOptions, GAMMA_W};
pub use columns::{clip_to_weak_layers, discretize_columns};
pub use common::{LEMResult3D, M_ALPHA_MIN_DEFAULT};

pub fn methods_3d() -> Vec<(&'static str, &'static str)> {
    vec![
        ("ordinary", "3D Ordinary (Fellenius)"),
        ("bishop", "3D Bishop Simplified"),
        ("janbu_simplified", "3D Janbu Simplified"),
        ("janbu_corrected", "3D Janbu Corrected"),
        ("spencer", "3D Spencer"),
        ("gle_mp", "3D GLE / Morgenstern-Price"),
        ("cheng_yip", "3D Cheng & Yip Asymmetric"),
    ]
}

pub fn method_label(key: &str) -> &'static str {
    methods_3d()
        .into_iter()
        .find(|(k, _)| *k == key)
        .map(|(_, l)| l)
        .unwrap_or("Unknown Method")
}

pub fn solve_surface_3d(
    cols: &ColumnGrid,
    method: &str,
    tolerance: f64,
    max_iter: usize,
    m_alpha_min: f64,
    interslice: &str,
) -> LEMResult3D {
    match method {
        "ordinary" => simplified::ordinary_3d(cols, tolerance, max_iter, m_alpha_min),
        "bishop" => simplified::bishop_3d(cols, tolerance, max_iter, m_alpha_min),
        "janbu_simplified" => {
            simplified::janbu_simplified_3d(cols, tolerance, max_iter, m_alpha_min)
        }
        "janbu_corrected" => simplified::janbu_corrected_3d(cols, tolerance, max_iter, m_alpha_min),
        "spencer" => rigorous::spencer_3d(cols, tolerance, max_iter, m_alpha_min),
        "gle_mp" => rigorous::gle_mp_3d(cols, tolerance, max_iter, m_alpha_min, interslice),
        "cheng_yip" => {
            let f = if rigorous::INTERCOLUMN_FUNCTIONS.contains(&interslice) {
                interslice
            } else {
                "constant"
            };
            rigorous::cheng_yip_3d(cols, tolerance, max_iter, m_alpha_min, f)
        }
        _ => LEMResult3D::nan(method, cols.azimuth_deg, "Unknown 3D LEM method"),
    }
}
