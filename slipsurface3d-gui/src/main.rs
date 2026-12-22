mod app;
mod history;
mod viewport;

use eframe::egui;

use slipsurface3d::analysis::{report_text_3d, run_analysis_3d};
use slipsurface3d::project_examples::{
    hungr_1987_hemisphere_project, zhang_1988_homog_ellipsoid_project,
};
use slipsurface3d::project_model::Project3D;

/// Short display label for a 3D LEM method key.
pub fn short_method(key: &str) -> &'static str {
    match key {
        "ordinary" => "Ordinary",
        "bishop" => "Bishop",
        "janbu_simplified" => "Janbu Simpl.",
        "janbu_corrected" => "Janbu Corr.",
        "spencer" => "Spencer",
        "gle_mp" => "GLE / M-P",
        "cheng_yip" => "Cheng & Yip",
        _ => "Method",
    }
}

fn run_check(project_path: Option<&str>) -> i32 {
    if let Some(path) = project_path {
        match Project3D::load(std::path::Path::new(path)) {
            Ok(project) => match run_analysis_3d(&project, None, None, None) {
                Ok(res) => {
                    println!("{}", report_text_3d(&project, &res));
                    return if res.primary_result().ok() { 0 } else { 1 };
                }
                Err(e) => {
                    eprintln!("Analysis failed: {e}");
                    return 1;
                }
            },
            Err(e) => {
                eprintln!("Open failed: {e}");
                return 1;
            }
        }
    }

    println!(
        "{} {} — Rust core verification (--check)",
        slipsurface3d::APP_NAME,
        slipsurface3d::VERSION
    );
    let mut ok = true;
    for (name, project) in [
        (
            "Hungr (1987) analytical hemisphere",
            hungr_1987_hemisphere_project(),
        ),
        (
            "Zhang (1988) homogeneous ellipsoid",
            zhang_1988_homog_ellipsoid_project(),
        ),
    ] {
        match run_analysis_3d(&project, None, None, None) {
            Ok(res) => {
                println!("\n--- {name} ---");
                println!("{}", report_text_3d(&project, &res));
                ok &= res.primary_result().ok();
            }
            Err(e) => {
                println!("\n--- {name} FAILED: {e} ---");
                ok = false;
            }
        }
    }
    if ok {
        0
    } else {
        1
    }
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--check") {
        let pos = args.iter().position(|a| a == "--check").unwrap();
        let project = args.get(pos + 1).map(|s| s.as_str());
        std::process::exit(run_check(project));
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{} {}", slipsurface3d::APP_NAME, slipsurface3d::VERSION);
        println!("Usage: slipsurface3d [project.slp3d.json]");
        println!("       slipsurface3d --check [project.slp3d.json]");
        return Ok(());
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([980.0, 620.0])
            .with_title("SlipSurfaceIQ-3D — Rust / egui"),
        ..Default::default()
    };
    eframe::run_native(
        "SlipSurfaceIQ-3D",
        options,
        Box::new(move |cc| {
            let mut app = app::App::new(cc);
            if let Some(path) = args.get(1) {
                if !path.starts_with('-') {
                    app.open_path(std::path::PathBuf::from(path));
                }
            }
            Ok(Box::new(app))
        }),
    )
}
