// Copyright (C) 2026 CRV Science Network (https://crvscience.com)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://gnu.org>.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![deny(unsafe_code)]

use clap::{Parser, Subcommand};
use eframe::egui;
use helioprobe::astrodynamics_lab::{
    compute_dsn_link_power_audit, compute_gravity_assist, compute_mission_trade_thermal_audit,
    compute_multi_target_transfer_budget, compute_orbit_environment_audit, compute_porkchop_grid,
    DsnAntennaKind, ASSIST_CANDIDATE_IDS,
};
use helioprobe::catalog::bootstrap_catalog;
use helioprobe::gamification::SaveDatabase;
use helioprobe::gui::HelioProbeApp;
use helioprobe::icon::helioprobe_window_icon;
use helioprobe::l2_comets::compute_comet_ephemeris_sweep;
use helioprobe::public_data::{
    fetch_jpl_sbdb_small_body, fetch_nasa_exoplanet, fetch_simbad_deep_sky,
};
use helioprobe::surface_ops::compute_atmospheric_entry_audit;
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "helioprobe",
    version = "2.3.0",
    about = "Native Rust 3D Space Probe, Porkchop Gravity-Assist, Lander/Cryobot POV, Atmospheric Entry Probe & Public Astronomy Simulator"
)]
struct Cli {
    /// Path to SQLite WAL campaign database
    #[arg(long, default_value = "helioprobe_saves.db")]
    db: PathBuf,

    /// Render an offscreen 1600x1000 RGBA PNG screenshot without opening a GUI window
    #[arg(long)]
    headless_screenshot: Option<PathBuf>,

    /// Select preset view (1, 2, or 3) for --headless-screenshot
    #[arg(long, default_value_t = 1)]
    screenshot_view: u8,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Query and print a small body from the live NASA JPL Small-Body Database (SBDB) API
    SyncSbdb { query: String },
    /// Query and print a confirmed exoplanet from the NASA Exoplanet Archive TAP service
    SyncExoplanet { name: String },
    /// Query and print a nebula or deep-sky target from CDS SIMBAD TAP
    SyncSimbad { identifier: String },
    /// Compute optimal Porkchop launch window and Gravity-Assist Slingshot solutions for a catalog target ID
    Porkchop {
        #[arg(default_value = "saturn")]
        target_id: String,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Compare multi-target Hohmann and Sun-Earth L2 transfer delta-v & time-of-flight mission budgets
    Budget {
        /// Comma-separated catalog target IDs (defaults to Sun-Earth L2 + major planets/moons)
        #[arg(long)]
        targets: Option<String>,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Sweep perihelion-centered Keplerian ephemeris, H2O/CO2 gas outgassing Q(r), and solar-wind ion-tail aberration for a catalog comet
    CometEphemeris {
        #[arg(default_value = "halley_1p")]
        comet_id: String,
        /// Total sweep span centered on perihelion (days)
        #[arg(long, default_value_t = 240.0)]
        span_days: f64,
        /// Number of ephemeris steps
        #[arg(long, default_value_t = 25)]
        steps: usize,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Compute Allen-Eggers ballistic entry deceleration and Sutton-Graves stagnation aerothermal heating across atmospheric worlds
    EntryAudit {
        /// Optional target body ID (omit to audit all 14 atmospheric catalog worlds)
        target_id: Option<String>,
        /// Atmospheric interface flight-path angle in degrees (negative downward)
        #[arg(long, default_value_t = -12.0, allow_hyphen_values = true)]
        gamma_deg: f64,
        /// Entry vehicle ballistic coefficient m / (C_D * A) in kg/m^2
        #[arg(long, default_value_t = 120.0)]
        beta: f64,
        /// Aeroshell stagnation nose radius in meters
        #[arg(long, default_value_t = 0.75)]
        nose_radius_m: f64,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Compute Deep Space Network (DSN) X/Ka-band RF downlink rates, OWLT, and Solar vs. MMRTG power margins
    LinkBudget {
        /// Optional target body ID (omit to audit all Solar System catalog targets)
        target_id: Option<String>,
        /// Spacecraft High-Gain Antenna (HGA) dish diameter in meters
        #[arg(long, default_value_t = 3.0)]
        dish_m: f64,
        /// RF transmitter output power in watts
        #[arg(long, default_value_t = 25.0)]
        tx_watts: f64,
        /// NASA DSN ground-station aperture (`70m` or `34m`)
        #[arg(long, default_value = "70m")]
        dsn_antenna: String,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Compare Hohmann vs. Bi-Elliptic vs. Edelbaum low-thrust delta-v, Oberth capture savings, and Stefan-Boltzmann radiative thermal equilibrium
    MissionTrade {
        /// Optional target body ID (omit to audit all Solar System catalog targets)
        target_id: Option<String>,
        /// Spacecraft solar absorptivity alpha_s (`0.05..=1.0`, default `0.30` MLI/OSR)
        #[arg(long, default_value_t = 0.30)]
        alpha_s: f64,
        /// Spacecraft thermal IR emissivity epsilon_ir (`0.05..=1.0`, default `0.80`)
        #[arg(long, default_value_t = 0.80)]
        epsilon_ir: f64,
        /// Bi-elliptic intermediate apoapsis multiplier relative to max(r_1, r_2)
        #[arg(long, default_value_t = 3.0)]
        bielliptic_mult: f64,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Compute circular science-orbit Brouwer-Kozai J2 precession, Sun-Synchronous feasibility, cylindrical eclipse duty cycle, Hill stability, and shielded TID radiation dose
    OrbitEnv {
        /// Optional target body ID (omit to audit all planetary/lunar Solar System targets)
        target_id: Option<String>,
        /// Circular orbit altitude as a fraction of body radius (`0.05..=5.0`, default `0.35`)
        #[arg(long, default_value_t = 0.35)]
        alt_radii: f64,
        /// Orbit inclination in degrees (`0.0..=180.0`, default `90.0` polar mapping)
        #[arg(long, default_value_t = 90.0)]
        inc_deg: f64,
        /// Equivalent aluminum shielding thickness in mm (`0.5..=40.0`, default `2.54` = 100 mils)
        #[arg(long, default_value_t = 2.54)]
        shield_mm: f64,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// List saved campaigns stored in the local SQLite WAL database
    Slots,
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn attach_parent_console_if_cli_args() {
    if std::env::args_os().len() > 1 {
        unsafe {
            let _ = windows_sys::Win32::System::Console::AttachConsole(u32::MAX);
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(windows)]
    attach_parent_console_if_cli_args();

    let cli = Cli::parse();

    if let Some(cmd) = cli.command {
        match cmd {
            Commands::SyncSbdb { query } => {
                let body = fetch_jpl_sbdb_small_body(&query)?;
                println!("{}", serde_json::to_string_pretty(&body)?);
            }
            Commands::SyncExoplanet { name } => {
                let body = fetch_nasa_exoplanet(&name)?;
                println!("{}", serde_json::to_string_pretty(&body)?);
                }
            Commands::SyncSimbad { identifier } => {
                let body = fetch_simbad_deep_sky(&identifier)?;
                println!("{}", serde_json::to_string_pretty(&body)?);
            }
            Commands::Porkchop {
                target_id,
                format,
                output,
            } => {
                let catalog = bootstrap_catalog();
                let target = catalog
                    .iter()
                    .find(|b| b.id == target_id.to_lowercase())
                    .ok_or_else(|| format!("Unknown catalog target_id '{target_id}'"))?;
                let grid = compute_porkchop_grid(target, &catalog, 9814.5, 28, 20);
                let fmt_lc = format.trim().to_ascii_lowercase();
                if fmt_lc == "json" || fmt_lc == "csv" {
                    let rendered = if fmt_lc == "json" {
                        grid.to_json_pretty(&target.id)?
                    } else {
                        grid.to_csv(&target.id)
                    };
                    if let Some(ref out_path) = output {
                        if let Some(parent) = out_path.parent() {
                            if !parent.as_os_str().is_empty() {
                                std::fs::create_dir_all(parent)?;
                            }
                        }
                        std::fs::write(out_path, &rendered)?;
                        println!(
                            "Wrote Porkchop grid ({}) for {} to {}",
                            fmt_lc,
                            target.id,
                            out_path.display()
                        );
                    } else {
                        println!("{rendered}");
                    }
                } else {
                    println!(
                        "Target: {} ({}) | Synodic Period: {:.1} d | Phase Error: {:+.1} deg",
                        target.name, target.designation, grid.synodic_period_days, grid.phase_error_deg
                    );
                    println!(
                        "Optimal Porkchop Basin: Departure +{:.1} d | Flight {:.1} d | Min dV {:.2} km/s",
                        grid.best_dep_offset_days, grid.best_tof_days, grid.min_dv_km_s
                    );
                    for aid in ASSIST_CANDIDATE_IDS {
                        if let Some(ab) = catalog.iter().find(|b| b.id == aid) {
                            if let Some(sol) = compute_gravity_assist(ab, target, &catalog) {
                                println!(
                                    "  Slingshot via {:7}: Assisted dV {:.2} km/s (Saved {:.2} km/s, {:.1}/{:.1} deg bend @ {:.0} km, v_inf {:.2} km/s, T_p {:.3})",
                                    sol.assist_name,
                                    sol.assisted_dv_km_s,
                                    sol.dv_saved_km_s,
                                    sol.turn_angle_deg,
                                    sol.max_turn_angle_deg,
                                    sol.periapsis_alt_km,
                                    sol.v_inf_flyby_km_s,
                                    sol.tisserand_parameter
                                );
                            }
                        }
                    }
                }
            }
            Commands::Budget {
                targets,
                format,
                output,
            } => {
                let catalog = bootstrap_catalog();
                let owned_ids: Vec<String> = targets
                    .as_deref()
                    .map(|raw| {
                        raw.split(',')
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .collect()
                    })
                    .unwrap_or_default();
                let id_refs: Vec<&str> = owned_ids.iter().map(String::as_str).collect();
                let report = compute_multi_target_transfer_budget(&id_refs, &catalog);
                let rendered = match format.trim().to_ascii_lowercase().as_str() {
                    "json" => report.to_json_pretty()?,
                    "csv" => report.to_csv(),
                    _ => report.format_table(),
                };
                if let Some(ref out_path) = output {
                    if let Some(parent) = out_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    std::fs::write(out_path, &rendered)?;
                    println!(
                        "Wrote HelioProbe mission budget ({}) to {}",
                        format,
                        out_path.display()
                    );
                } else {
                    println!("{rendered}");
                }
            }
            Commands::CometEphemeris {
                comet_id,
                span_days,
                steps,
                format,
                output,
            } => {
                let catalog = bootstrap_catalog();
                let key = comet_id.trim().to_ascii_lowercase();
                let comet = catalog
                    .iter()
                    .find(|b| b.id == key)
                    .ok_or_else(|| format!("Unknown catalog comet_id '{comet_id}'"))?;
                let sweep = compute_comet_ephemeris_sweep(comet, 9814.5, 0.0, span_days, steps);
                let rendered = match format.trim().to_ascii_lowercase().as_str() {
                    "json" => sweep.to_json_pretty()?,
                    "csv" => sweep.to_csv(),
                    _ => sweep.format_table(),
                };
                if let Some(ref out_path) = output {
                    if let Some(parent) = out_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    std::fs::write(out_path, &rendered)?;
                    println!(
                        "Wrote Comet Ephemeris ({}) for {} to {}",
                        format, comet.id, out_path.display()
                    );
                } else {
                    println!("{rendered}");
                }
            }
            Commands::EntryAudit {
                target_id,
                gamma_deg,
                beta,
                nose_radius_m,
                format,
                output,
            } => {
                let catalog = bootstrap_catalog();
                let audit = compute_atmospheric_entry_audit(
                    &catalog,
                    target_id.as_deref(),
                    gamma_deg,
                    beta,
                    nose_radius_m,
                );
                if audit.profiles.is_empty() {
                    return Err(format!(
                        "No atmospheric target matched {:?}",
                        target_id.unwrap_or_else(|| "all".into())
                    )
                    .into());
                }
                let rendered = match format.trim().to_ascii_lowercase().as_str() {
                    "json" => audit.to_json_pretty()?,
                    "csv" => audit.to_csv(),
                    _ => {
                        let mut out = format!(
                            "HelioProbe Atmospheric Entry Aerothermal Corridor Audit (gamma={:.1} deg, beta={:.0} kg/m^2, Rn={:.2} m)\n{:<14} {:>7} {:>8} {:>9} {:>11} {:>9} {:>7}  {}\n",
                            audit.flight_path_angle_deg,
                            audit.ballistic_coeff_kg_m2,
                            audit.nose_radius_m,
                            "Target",
                            "v_e",
                            "Peak_g",
                            "Alt_km",
                            "q_W/cm2",
                            "Q_kJ/cm2",
                            "TPS%",
                            "Corridor Regime"
                        );
                        for p in &audit.profiles {
                            out.push_str(&format!(
                                "{:<14} {:>7.2} {:>8.1} {:>9.1} {:>11.1} {:>9.2} {:>6.1}%  {}\n",
                                p.body_id,
                                p.entry_velocity_km_s,
                                p.peak_decel_g,
                                p.peak_decel_altitude_km,
                                p.peak_convective_flux_w_cm2,
                                p.integrated_heat_load_kj_cm2,
                                p.tps_mass_fraction_pct,
                                p.corridor_regime
                            ));
                        }
                        out
                    }
                };
                if let Some(ref out_path) = output {
                    if let Some(parent) = out_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    std::fs::write(out_path, &rendered)?;
                    println!(
                        "Wrote Atmospheric Entry Aerothermal Audit ({}) to {}",
                        format,
                        out_path.display()
                    );
                } else {
                    println!("{rendered}");
                }
            }
            Commands::LinkBudget {
                target_id,
                dish_m,
                tx_watts,
                dsn_antenna,
                format,
                output,
            } => {
                let catalog = bootstrap_catalog();
                let antenna = DsnAntennaKind::from_str_lossy(&dsn_antenna);
                let audit = compute_dsn_link_power_audit(
                    &catalog,
                    target_id.as_deref(),
                    dish_m,
                    tx_watts,
                    antenna,
                );
                if audit.rows.is_empty() {
                    return Err(format!(
                        "No Solar System target matched {:?}",
                        target_id.unwrap_or_else(|| "all".into())
                    )
                    .into());
                }
                let rendered = match format.trim().to_ascii_lowercase().as_str() {
                    "json" => audit.to_json_pretty()?,
                    "csv" => audit.to_csv(),
                    _ => audit.format_table(),
                };
                if let Some(ref out_path) = output {
                    if let Some(parent) = out_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    std::fs::write(out_path, &rendered)?;
                    println!(
                        "Wrote DSN Link Budget & Power Audit ({}) to {}",
                        format,
                        out_path.display()
                    );
                } else {
                    println!("{rendered}");
                }
            }
            Commands::MissionTrade {
                target_id,
                alpha_s,
                epsilon_ir,
                bielliptic_mult,
                format,
                output,
            } => {
                let catalog = bootstrap_catalog();
                let audit = compute_mission_trade_thermal_audit(
                    &catalog,
                    target_id.as_deref(),
                    alpha_s,
                    epsilon_ir,
                    bielliptic_mult,
                );
                if audit.rows.is_empty() {
                    return Err(format!(
                        "No Solar System target matched {:?}",
                        target_id.unwrap_or_else(|| "all".into())
                    )
                    .into());
                }
                let rendered = match format.trim().to_ascii_lowercase().as_str() {
                    "json" => audit.to_json_pretty()?,
                    "csv" => audit.to_csv(),
                    _ => audit.format_table(),
                };
                if let Some(ref out_path) = output {
                    if let Some(parent) = out_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    std::fs::write(out_path, &rendered)?;
                    println!(
                        "Wrote Mission Trade & Radiative Thermal Audit ({}) to {}",
                        format,
                        out_path.display()
                    );
                } else {
                    println!("{rendered}");
                }
            }
            Commands::OrbitEnv {
                target_id,
                alt_radii,
                inc_deg,
                shield_mm,
                format,
                output,
            } => {
                let catalog = bootstrap_catalog();
                let audit = compute_orbit_environment_audit(
                    &catalog,
                    target_id.as_deref(),
                    alt_radii,
                    inc_deg,
                    shield_mm,
                );
                if audit.rows.is_empty() {
                    return Err(format!(
                        "No planetary/lunar Solar System target matched {:?}",
                        target_id.unwrap_or_else(|| "all".into())
                    )
                    .into());
                }
                let rendered = match format.trim().to_ascii_lowercase().as_str() {
                    "json" => audit.to_json_pretty()?,
                    "csv" => audit.to_csv(),
                    _ => audit.format_table(),
                };
                if let Some(ref out_path) = output {
                    if let Some(parent) = out_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    std::fs::write(out_path, &rendered)?;
                    println!(
                        "Wrote Planetary Orbit J2, Eclipse & Radiation Audit ({}) to {}",
                        format,
                        out_path.display()
                    );
                } else {
                    println!("{rendered}");
                }
            }
            Commands::Slots => {
                let db = SaveDatabase::open(&cli.db)?;
                let slots = db.list_slots()?;
                if slots.is_empty() {
                    println!("No saved campaigns in {}", cli.db.display());
                } else {
                    for s in slots {
                        println!(
                            "Slot {}: {} | {} SP | {}",
                            s.slot_id, s.campaign_name, s.science_points, s.updated_utc
                        );
                    }
                }
            }
        }
        return Ok(());
    }

    if let Some(ref out_path) = cli.headless_screenshot {
        helioprobe::gui::render_headless_screenshot(&cli.db, out_path, cli.screenshot_view)?;
        return Ok(());
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("HelioProbe v2.3.0 — 3D Space Probe, Sun-Earth L2 Telescopes, Dynamic Comets & Public Astronomy Simulator")
            .with_inner_size([1520.0, 920.0])
            .with_min_inner_size([1024.0, 680.0])
            .with_icon(std::sync::Arc::new(helioprobe_window_icon())),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    let db_path = cli.db.clone();
    eframe::run_native(
        "HelioProbe 3D",
        native_options,
        Box::new(move |cc| Ok(Box::new(HelioProbeApp::new(cc, db_path)))),
    )
    .map_err(|e| format!("eframe launch error: {e}").into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_budget_comparator_subcommand() {
        let parsed = Cli::try_parse_from([
            "helioprobe",
            "budget",
            "--targets",
            "sun_earth_l2,mars,jupiter",
            "--format",
            "csv",
            "--output",
            "exports/budget.csv",
        ])
        .expect("clap parses budget subcommand");
        match parsed.command {
            Some(Commands::Budget {
                targets,
                format,
                output,
            }) => {
                assert_eq!(targets.as_deref(), Some("sun_earth_l2,mars,jupiter"));
                assert_eq!(format, "csv");
                assert_eq!(output, Some(PathBuf::from("exports/budget.csv")));
            }
            other => panic!("Unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_porkchop_format_and_output_flags() {
        let parsed = Cli::try_parse_from([
            "helioprobe",
            "porkchop",
            "jupiter",
            "--format",
            "json",
            "--output",
            "exports/jupiter_porkchop.json",
        ])
        .expect("clap parses porkchop format flags");
        match parsed.command {
            Some(Commands::Porkchop {
                target_id,
                format,
                output,
            }) => {
                assert_eq!(target_id, "jupiter");
                assert_eq!(format, "json");
                assert_eq!(output, Some(PathBuf::from("exports/jupiter_porkchop.json")));
            }
            other => panic!("Unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_comet_ephemeris_subcommand() {
        let parsed = Cli::try_parse_from([
            "helioprobe",
            "comet-ephemeris",
            "halley_1p",
            "--span-days",
            "180",
            "--steps",
            "19",
            "--format",
            "csv",
            "--output",
            "exports/halley.csv",
        ])
        .expect("clap parses comet-ephemeris");
        match parsed.command {
            Some(Commands::CometEphemeris {
                comet_id,
                span_days,
                steps,
                format,
                output,
            }) => {
                assert_eq!(comet_id, "halley_1p");
                assert!((span_days - 180.0).abs() < 1e-6);
                assert_eq!(steps, 19);
                assert_eq!(format, "csv");
                assert_eq!(output, Some(PathBuf::from("exports/halley.csv")));
            }
            other => panic!("Unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_entry_audit_subcommand() {
        let parsed = Cli::try_parse_from([
            "helioprobe",
            "entry-audit",
            "titan",
            "--gamma-deg",
            "-15.0",
            "--beta",
            "140.0",
            "--nose-radius-m",
            "0.8",
            "--format",
            "json",
            "--output",
            "exports/titan_entry.json",
        ])
        .expect("clap parses entry-audit");
        match parsed.command {
            Some(Commands::EntryAudit {
                target_id,
                gamma_deg,
                beta,
                nose_radius_m,
                format,
                output,
            }) => {
                assert_eq!(target_id.as_deref(), Some("titan"));
                assert!((gamma_deg + 15.0).abs() < 1e-6);
                assert!((beta - 140.0).abs() < 1e-6);
                assert!((nose_radius_m - 0.8).abs() < 1e-6);
                assert_eq!(format, "json");
                assert_eq!(output, Some(PathBuf::from("exports/titan_entry.json")));
            }
            other => panic!("Unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_link_budget_subcommand() {
        let parsed = Cli::try_parse_from([
            "helioprobe",
            "link-budget",
            "europa",
            "--dish-m",
            "3.5",
            "--tx-watts",
            "30.0",
            "--dsn-antenna",
            "34m",
            "--format",
            "csv",
            "--output",
            "exports/europa_dsn.csv",
        ])
        .expect("clap parses link-budget");
        match parsed.command {
            Some(Commands::LinkBudget {
                target_id,
                dish_m,
                tx_watts,
                dsn_antenna,
                format,
                output,
            }) => {
                assert_eq!(target_id.as_deref(), Some("europa"));
                assert!((dish_m - 3.5).abs() < 1e-6);
                assert!((tx_watts - 30.0).abs() < 1e-6);
                assert_eq!(dsn_antenna, "34m");
                assert_eq!(format, "csv");
                assert_eq!(output, Some(PathBuf::from("exports/europa_dsn.csv")));
            }
            other => panic!("Unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_mission_trade_subcommand() {
        let parsed = Cli::try_parse_from([
            "helioprobe",
            "mission-trade",
            "pluto",
            "--alpha-s",
            "0.25",
            "--epsilon-ir",
            "0.85",
            "--bielliptic-mult",
            "8.0",
            "--format",
            "json",
            "--output",
            "exports/pluto_trade.json",
        ])
        .expect("clap parses mission-trade");
        match parsed.command {
            Some(Commands::MissionTrade {
                target_id,
                alpha_s,
                epsilon_ir,
                bielliptic_mult,
                format,
                output,
            }) => {
                assert_eq!(target_id.as_deref(), Some("pluto"));
                assert!((alpha_s - 0.25).abs() < 1e-6);
                assert!((epsilon_ir - 0.85).abs() < 1e-6);
                assert!((bielliptic_mult - 8.0).abs() < 1e-6);
                assert_eq!(format, "json");
                assert_eq!(output, Some(PathBuf::from("exports/pluto_trade.json")));
            }
            other => panic!("Unexpected command: {other:?}"),
        }
    }

    #[test]
    fn cli_parses_orbit_env_subcommand() {
        let parsed = Cli::try_parse_from([
            "helioprobe",
            "orbit-env",
            "europa",
            "--alt-radii",
            "0.25",
            "--inc-deg",
            "85.0",
            "--shield-mm",
            "5.0",
            "--format",
            "csv",
            "--output",
            "exports/europa_orbit_env.csv",
        ])
        .expect("clap parses orbit-env");
        match parsed.command {
            Some(Commands::OrbitEnv {
                target_id,
                alt_radii,
                inc_deg,
                shield_mm,
                format,
                output,
            }) => {
                assert_eq!(target_id.as_deref(), Some("europa"));
                assert!((alt_radii - 0.25).abs() < 1e-6);
                assert!((inc_deg - 85.0).abs() < 1e-6);
                assert!((shield_mm - 5.0).abs() < 1e-6);
                assert_eq!(format, "csv");
                assert_eq!(output, Some(PathBuf::from("exports/europa_orbit_env.csv")));
            }
            other => panic!("Unexpected command: {other:?}"),
        }
    }
}
