//! Built-in 3D benchmark and example projects.

use crate::geometry::surfaces::{EllipsoidSurface, SlipSurface, WedgePlane3D};
use crate::geometry::terrain::{simple_3d_slope, HorizonSurface};
use crate::loads::{PatchLoad3D, SupportType3D};
use crate::materials::MaterialSpec3D;
use crate::project_model::{
    AnalysisSettings3D, BoltSpec, Project3D, ProjectSummary3D, SurfaceConfig3D,
};

pub fn hungr_1987_hemisphere_project() -> Project3D {
    let slope_ratio: f64 = 0.5;
    let beta = slope_ratio.atan();
    let (x_min, x_max, y_min, y_max) = (0.0, 50.0, 0.0, 40.0);
    let radius = 15.0;
    let d_perp = 11.5;
    let xc = 25.0 - d_perp * beta.sin();
    let yc = 20.0;
    let zc = 12.5 + d_perp * beta.cos();
    let prof = vec![[x_min, slope_ratio * x_min], [x_max, slope_ratio * x_max]];
    let ground = HorizonSurface::from_extruded(prof, "Planar 2H:1V Slope");
    let mat = MaterialSpec3D {
        name: "Undrained Clay".into(),
        model: "UD".into(),
        gamma: 20.0,
        gamma_sat: 20.0,
        su: 30.0,
        use_water: false,
        color: "#57a8bd".into(),
        ..Default::default()
    };
    let surf = SlipSurface::sphere(xc, yc, zc, radius);
    Project3D {
        summary: ProjectSummary3D {
            title: "Hungr (1987) / Baligh & Azzouz (1975) Analytical Spherical Cap (phi=0)".into(),
            notes: "Exact closed-form 3D rotational FoS = 2.3161 (R=15 m, d=11.5 m, su=30 kPa, gamma=20 kN/m3).".into(),
            ..Default::default()
        },
        materials: vec![mat.clone()],
        x_min,
        x_max,
        y_min,
        y_max,
        z_min: -5.0,
        ground: Some(ground.clone()),
        layers: vec![(mat.name.clone(), ground)],
        analysis: AnalysisSettings3D {
            methods: vec!["ordinary".into(), "bishop".into(), "janbu_simplified".into(), "spencer".into()],
            nx: 64,
            ny: 64,
            sliding_mode: "right_to_left".into(),
            pore_mode: "none".into(),
            ..Default::default()
        },
        surface_config: SurfaceConfig3D {
            mode: "user".into(),
            surface_kind: "sphere".into(),
            primary_method: "bishop".into(),
            user_surface: Some(surf),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub fn zhang_1988_homog_ellipsoid_project() -> Project3D {
    let ft = 0.3048;
    let h = 40.0 * ft;
    let toe_x = 15.0;
    let model = simple_3d_slope(
        h,
        2.0,
        toe_x,
        15.0,
        20.0,
        12.0,
        140.0,
        "Homogeneous Clayey Silt",
        None,
        "Zhang 1988 Slope",
    );
    let mat = MaterialSpec3D {
        name: "Homogeneous Clayey Silt".into(),
        model: "MC".into(),
        gamma: 18.84,
        gamma_sat: 18.84,
        c: 28.73,
        phi: 20.0,
        use_water: false,
        color: "#e0b438".into(),
        ..Default::default()
    };
    let ell = SlipSurface::Ellipsoid(EllipsoidSurface::new(
        toe_x + 30.0 * ft,
        70.0,
        70.0 * ft,
        80.0 * ft,
        200.0 * ft,
        80.0 * ft,
        180.0,
    ));
    Project3D {
        summary: ProjectSummary3D {
            title: "Zhang (1988) / Hungr et al. (1989) Ex. 1 — Homogeneous 3D Ellipsoid".into(),
            notes: "12.19 m (40 ft) 2H:1V slope, c=28.73 kPa, phi=20 deg, gamma=18.84 kN/m3 (published 3D FoS = 2.122).".into(),
            ..Default::default()
        },
        materials: vec![mat.clone()],
        x_min: model.x_min,
        x_max: model.x_max,
        y_min: model.y_min,
        y_max: model.y_max,
        z_min: model.z_min,
        ground: Some(model.ground.clone()),
        layers: vec![(mat.name.clone(), model.ground)],
        analysis: AnalysisSettings3D {
            methods: vec!["bishop".into(), "janbu_simplified".into(), "janbu_corrected".into(), "spencer".into()],
            nx: 36,
            ny: 36,
            sliding_mode: "right_to_left".into(),
            pore_mode: "none".into(),
            ..Default::default()
        },
        surface_config: SurfaceConfig3D {
            mode: "user".into(),
            surface_kind: "ellipsoid".into(),
            primary_method: "bishop".into(),
            user_surface: Some(ell),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub fn zhang_1988_weak_seam_project() -> Project3D {
    use crate::geometry::surfaces::SlipSurface as S;
    let ft = 0.3048;
    let mut proj = zhang_1988_homog_ellipsoid_project();
    let weak = MaterialSpec3D {
        name: "Weak Clay Seam".into(),
        model: "MC".into(),
        gamma: 18.84,
        gamma_sat: 18.84,
        c: 0.0,
        phi: 10.0,
        use_water: false,
        color: "#d9534f".into(),
        ..Default::default()
    };
    proj.summary.title = "Zhang (1988) / Hungr et al. (1989) Ex. 2 — Ellipsoid + Weak Seam".into();
    proj.summary.notes = "12.19 m 2H:1V slope underlain by horizontal weak seam (c=0, phi=10 deg) at z=0.0 m (published 3D FoS = 1.553).".into();
    proj.materials.push(weak.clone());
    let seam_top = HorizonSurface::from_extruded(
        vec![[proj.x_min, 0.15], [proj.x_max, 0.15]],
        "Weak Seam Top",
    );
    proj.layers = vec![
        (proj.materials[0].name.clone(), proj.ground.clone().unwrap()),
        (weak.name.clone(), seam_top),
    ];
    let ell = EllipsoidSurface::new(
        15.0 + 30.0 * ft,
        70.0,
        70.0 * ft,
        80.0 * ft,
        200.0 * ft,
        80.0 * ft,
        180.0,
    );
    proj.surface_config.user_surface = Some(S::CompositeEllipsoidPlane {
        ellipsoid: ell,
        plane_x0: 24.144,
        plane_y0: 70.0,
        plane_z0: 0.0,
        dip_deg: 0.0,
        dip_dir_deg: 180.0,
    });
    proj
}

pub fn extruded_acads_1a_project() -> Project3D {
    let model = simple_3d_slope(
        10.0,
        2.0,
        15.0,
        15.0,
        20.0,
        10.0,
        40.0,
        "ACADS Soil",
        None,
        "ACADS 1a",
    );
    let mat = MaterialSpec3D {
        name: "ACADS Soil".into(),
        model: "MC".into(),
        gamma: 20.0,
        gamma_sat: 20.0,
        c: 3.0,
        phi: 19.6,
        use_water: false,
        color: "#4ea86f".into(),
        ..Default::default()
    };
    Project3D {
        summary: ProjectSummary3D {
            title: "ACADS 1(a) 3D Slope (Search Demo)".into(),
            notes: "Classic ACADS 1(a) slope (2D FoS = 1.00; 3D finite-width ellipsoid FoS ~ 1.06-1.12).".into(),
            ..Default::default()
        },
        materials: vec![mat.clone()],
        x_min: model.x_min,
        x_max: model.x_max,
        y_min: model.y_min,
        y_max: model.y_max,
        z_min: model.z_min,
        ground: Some(model.ground.clone()),
        layers: vec![(mat.name.clone(), model.ground)],
        analysis: AnalysisSettings3D {
            methods: vec!["bishop".into(), "janbu_simplified".into(), "spencer".into()],
            nx: 28,
            ny: 24,
            sliding_mode: "right_to_left".into(),
            pore_mode: "none".into(),
            ..Default::default()
        },
        surface_config: SurfaceConfig3D {
            mode: "search".into(),
            surface_kind: "ellipsoid".into(),
            effort: "normal".into(),
            primary_method: "bishop".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub fn reinforced_3d_valley_project() -> Project3D {
    let y_secs = vec![0.0, 20.0, 40.0];
    let p_edge = vec![[0.0, 0.0], [15.0, 0.0], [33.0, 12.0], [52.0, 12.0]];
    let p_mid = vec![[0.0, 0.0], [12.0, 0.0], [28.0, 12.0], [52.0, 12.0]];
    let ground =
        HorizonSurface::from_lofted(y_secs, vec![p_edge.clone(), p_mid, p_edge], "3D Cut Ground");
    let weather_top = HorizonSurface::from_extruded(
        vec![[0.0, -1.5], [20.0, 1.0], [52.0, 4.5]],
        "Dense Till Top",
    );
    let wt = HorizonSurface::from_extruded(
        vec![[0.0, 0.0], [14.0, 0.2], [32.0, 6.5], [52.0, 8.0]],
        "Water Table",
    );
    let m1 = MaterialSpec3D {
        name: "Upper Colluvium".into(),
        model: "MC".into(),
        gamma: 18.5,
        gamma_sat: 19.8,
        c: 8.0,
        phi: 26.0,
        color: "#e0b438".into(),
        ..Default::default()
    };
    let m2 = MaterialSpec3D {
        name: "Dense Glacial Till".into(),
        model: "MC".into(),
        gamma: 20.5,
        gamma_sat: 21.5,
        c: 18.0,
        phi: 34.0,
        color: "#6c82d6".into(),
        ..Default::default()
    };
    let st = SupportType3D {
        name: "Grouted Tieback 250 kN".into(),
        kind: "grouted_tieback".into(),
        tensile_kn: 250.0,
        plate_kn: 220.0,
        bond_strength_kn_m: 90.0,
        bond_length_m: 6.0,
        pile_shear_kn: 100.0,
        application: "active".into(),
        color: "#d9534f".into(),
    };
    let mut bolts = Vec::new();
    for (i, yb) in [12.0, 16.0, 20.0, 24.0, 28.0].iter().enumerate() {
        let xg = 20.0;
        let zg = ground.z_at(xg, *yb);
        let ang = 15.0f64.to_radians();
        let length = 14.0;
        bolts.push(BoltSpec {
            head: [xg, *yb, zg],
            tip: [xg + length * ang.cos(), *yb, zg - length * ang.sin()],
            kind: st.name.clone(),
            label: Some(format!("Tieback {}", i + 1)),
            from_stage: 0,
        });
    }
    let surcharge = PatchLoad3D {
        x1: 31.0,
        x2: 42.0,
        y1: 10.0,
        y2: 30.0,
        q1: 25.0,
        q2: Some(25.0),
        azimuth_deg: 0.0,
        plunge_deg: 90.0,
        name: "Highway Crest Surcharge (25 kPa)".into(),
        from_stage: 0,
    };
    Project3D {
        summary: ProjectSummary3D {
            title: "3D Lofted Highway Cut with Tiebacks & Groundwater".into(),
            notes: "Concave 3D cut slope with two soil horizons, water table, 25 kPa patch surcharge, and 5 grouted tiebacks.".into(),
            ..Default::default()
        },
        materials: vec![m1.clone(), m2.clone()],
        x_min: 0.0,
        x_max: 52.0,
        y_min: 0.0,
        y_max: 40.0,
        z_min: -10.0,
        ground: Some(ground.clone()),
        layers: vec![(m1.name, ground), (m2.name, weather_top)],
        water_table: Some(wt),
        patch_loads: vec![surcharge],
        support_types: vec![st],
        bolts,
        analysis: AnalysisSettings3D {
            methods: vec!["bishop".into(), "janbu_simplified".into(), "spencer".into()],
            nx: 26,
            ny: 22,
            sliding_mode: "right_to_left".into(),
            pore_mode: "water_table".into(),
            ..Default::default()
        },
        surface_config: SurfaceConfig3D {
            mode: "search".into(),
            surface_kind: "ellipsoid".into(),
            effort: "fast".into(),
            primary_method: "bishop".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub fn rock_wedge_3d_project() -> Project3D {
    let model = simple_3d_slope(
        20.0,
        0.5,
        10.0,
        10.0,
        35.0,
        10.0,
        50.0,
        "Jointed Granite",
        None,
        "Rock Wedge",
    );
    let mat = MaterialSpec3D {
        name: "Jointed Granite".into(),
        model: "MC".into(),
        gamma: 26.0,
        gamma_sat: 26.5,
        c: 0.0,
        phi: 38.0,
        use_water: false,
        color: "#9b7ec8".into(),
        ..Default::default()
    };
    let tan_psi = 30.0f64.to_radians().tan();
    let tan_beta = 35.0f64.to_radians().tan() / 30.0f64.to_radians().cos();
    let dip_deg = (tan_psi * tan_psi + tan_beta * tan_beta)
        .sqrt()
        .atan()
        .to_degrees();
    let dd1 = (-tan_beta).atan2(-tan_psi).to_degrees().rem_euclid(360.0);
    let dd2 = tan_beta.atan2(-tan_psi).to_degrees().rem_euclid(360.0);
    let wedge = SlipSurface::MultiPlaneWedge {
        planes: vec![
            WedgePlane3D {
                dip_deg,
                dip_dir_deg: dd1,
                x0: 10.0,
                y0: 25.0,
                z0: 0.0,
                name: "Joint A".into(),
            },
            WedgePlane3D {
                dip_deg,
                dip_dir_deg: dd2,
                x0: 10.0,
                y0: 25.0,
                z0: 0.0,
                name: "Joint B".into(),
            },
        ],
        bounds: [10.0, 50.0, 2.0, 48.0],
    };
    Project3D {
        summary: ProjectSummary3D {
            title: "Hoek & Bray (1981) 3D Rock Wedge Benchmark".into(),
            notes: "Symmetric 2-plane rock wedge (plunge=30 deg, half-wedge=55 deg, phi=38 deg; exact 3D FoS = 1.6520).".into(),
            ..Default::default()
        },
        materials: vec![mat.clone()],
        x_min: model.x_min,
        x_max: model.x_max,
        y_min: model.y_min,
        y_max: model.y_max,
        z_min: model.z_min,
        ground: Some(model.ground.clone()),
        layers: vec![(mat.name.clone(), model.ground)],
        analysis: AnalysisSettings3D {
            methods: vec!["janbu_simplified".into(), "spencer".into(), "gle_mp".into(), "cheng_yip".into()],
            nx: 32,
            ny: 32,
            sliding_mode: "auto".into(),
            pore_mode: "none".into(),
            ..Default::default()
        },
        surface_config: SurfaceConfig3D {
            mode: "user".into(),
            surface_kind: "wedge".into(),
            primary_method: "spencer".into(),
            user_surface: Some(wedge),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub fn example_projects() -> Vec<(&'static str, &'static str)> {
    vec![
        ("acads_1a_3d", "ACADS 1(a) Homogeneous 3D Slope (Search)"),
        (
            "hungr_1987_hemisphere",
            "Hungr (1987) Analytical Hemisphere (phi=0)",
        ),
        (
            "zhang_1988_homog",
            "Zhang (1988) Ex. 1 — Homogeneous 3D Ellipsoid",
        ),
        (
            "zhang_1988_weak_seam",
            "Zhang (1988) Ex. 2 — 3D Ellipsoid + Weak Seam",
        ),
        (
            "rock_wedge_3d",
            "Hoek & Bray (1981) 3D Rock Wedge Benchmark",
        ),
        (
            "reinforced_valley_3d",
            "3D Lofted Cut Slope with Tiebacks & Water",
        ),
    ]
}

pub fn load_example(key: &str) -> Result<Project3D, String> {
    match key {
        "acads_1a_3d" => Ok(extruded_acads_1a_project()),
        "hungr_1987_hemisphere" => Ok(hungr_1987_hemisphere_project()),
        "zhang_1988_homog" => Ok(zhang_1988_homog_ellipsoid_project()),
        "zhang_1988_weak_seam" => Ok(zhang_1988_weak_seam_project()),
        "rock_wedge_3d" => Ok(rock_wedge_3d_project()),
        "reinforced_valley_3d" => Ok(reinforced_3d_valley_project()),
        _ => Err(format!("Unknown example {key:?}.")),
    }
}
