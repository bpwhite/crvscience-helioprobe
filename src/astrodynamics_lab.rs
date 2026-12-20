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

//! Gravity-Assist Slingshot & 3D Universal-Variable Lambert Porkchop Planner (`src/astrodynamics_lab.rs`):
//! - Computes planetary synodic periods, current vs optimal Hohmann phase angles, and next launch window offsets.
//! - Generates a genuine 3D universal-variable Lambert Porkchop `delta_v` and `C3` contour grid
//!   (`departure_offset_days` x `flight_days`) evaluating both short-way (`dm = +1`) and long-way (`dm = -1`) arcs.
//! - Evaluates patched-conic 2-leg Gravity-Assist Slingshot routes (`Earth -> Assist Body -> Target`) with
//!   true arrival `v_inf` matching, hyperbolic deflection limit `sin(delta/2) = 1 / (1 + r_p * v_inf^2 / mu)`,
//!   radial/orbital feasibility checks, and positive `delta_v` savings filtering.

use crate::catalog::{BodyCategory, CelestialBody};
use crate::l2_comets::compute_sun_earth_l2_dynamics;
use crate::physics::{
    compute_capture_orbit, compute_transfer_from_earth, kepler_position_au,
    kepler_state_ecliptic_km, stumpff_c_s, Vec3d, AU_KM, EARTH_RADIUS_KM, GM_EARTH_KM3_S2,
    GM_SUN_KM3_S2, LEO_ALTITUDE_KM,
};
use crate::probes::PropulsionBus;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

#[derive(Debug, Clone)]
pub struct PorkchopGrid {
    pub cols: usize,
    pub rows: usize,
    pub dep_offsets_days: Vec<f64>,
    pub tof_days: Vec<f64>,
    /// Row-major `[row * cols + col]` total mission `delta_v` in `km/s`.
    pub dv_km_s: Vec<f64>,
    /// Row-major `[row * cols + col]` departure hyperbolic characteristic energy `C3 = v_inf_dep^2` in `km^2/s^2`.
    pub c3_km2_s2: Vec<f64>,
    pub min_dv_km_s: f64,
    pub max_dv_km_s: f64,
    pub best_col: usize,
    pub best_row: usize,
    pub best_dep_offset_days: f64,
    pub best_tof_days: f64,
    pub best_c3_km2_s2: f64,
    pub synodic_period_days: f64,
    pub phase_error_deg: f64,
}

impl PorkchopGrid {
    /// Export the full `(departure_offset_days, tof_days)` Porkchop matrix to RFC 4180 CSV.
    pub fn to_csv(&self, target_id: &str) -> String {
        let mut out = String::from("target_id,row,col,dep_offset_days,tof_days,dv_km_s,c3_km2_s2,is_optimum\n");
        for (r_idx, &tof) in self.tof_days.iter().enumerate() {
            for (c_idx, &dep) in self.dep_offsets_days.iter().enumerate() {
                let idx = r_idx * self.cols + c_idx;
                let dv = self.dv_km_s.get(idx).copied().unwrap_or(0.0);
                let c3 = self.c3_km2_s2.get(idx).copied().unwrap_or(0.0);
                let is_opt = r_idx == self.best_row && c_idx == self.best_col;
                out.push_str(&format!(
                    "{},{},{},{:.2},{:.2},{:.4},{:.3},{}\n",
                    target_id, r_idx, c_idx, dep, tof, dv, c3, is_opt
                ));
            }
        }
        out
    }

    /// Export the Porkchop optimum and `(departure_offset, tof, dv, c3)` contour matrix to pretty JSON.
    pub fn to_json_pretty(&self, target_id: &str) -> Result<String, serde_json::Error> {
        #[derive(Serialize)]
        struct PorkchopCellJson {
            dep_offset_days: f64,
            tof_days: f64,
            dv_km_s: f64,
            c3_km2_s2: f64,
        }
        #[derive(Serialize)]
        struct PorkchopJson<'a> {
            target_id: &'a str,
            cols: usize,
            rows: usize,
            synodic_period_days: f64,
            phase_error_deg: f64,
            best_dep_offset_days: f64,
            best_tof_days: f64,
            min_dv_km_s: f64,
            max_dv_km_s: f64,
            best_c3_km2_s2: f64,
            cells: Vec<PorkchopCellJson>,
        }
        let mut cells = Vec::with_capacity(self.cols * self.rows);
        for (r_idx, &tof) in self.tof_days.iter().enumerate() {
            for (c_idx, &dep) in self.dep_offsets_days.iter().enumerate() {
                let idx = r_idx * self.cols + c_idx;
                cells.push(PorkchopCellJson {
                    dep_offset_days: dep,
                    tof_days: tof,
                    dv_km_s: self.dv_km_s.get(idx).copied().unwrap_or(0.0),
                    c3_km2_s2: self.c3_km2_s2.get(idx).copied().unwrap_or(0.0),
                });
            }
        }
        let payload = PorkchopJson {
            target_id,
            cols: self.cols,
            rows: self.rows,
            synodic_period_days: self.synodic_period_days,
            phase_error_deg: self.phase_error_deg,
            best_dep_offset_days: self.best_dep_offset_days,
            best_tof_days: self.best_tof_days,
            min_dv_km_s: self.min_dv_km_s,
            max_dv_km_s: self.max_dv_km_s,
            best_c3_km2_s2: self.best_c3_km2_s2,
            cells,
        };
        serde_json::to_string_pretty(&payload)
    }
}

/// Tsiolkovsky rocket-equation propellant & payload mass-budget summary for a propulsion bus.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TsiolkovskyMassBudget {
    pub bus_label: String,
    pub specific_impulse_s: f64,
    pub exhaust_vel_km_s: f64,
    pub delta_v_km_s: f64,
    pub mass_ratio: f64,
    pub propellant_mass_fraction: f64,
    pub inert_tankage_fraction: f64,
    pub payload_mass_fraction: f64,
    pub feasibility: String,
}

/// Standard Earth gravity `g_0` in `km/s^2`.
pub const STANDARD_GRAVITY_KM_S2: f64 = 9.80665e-3;

/// Computes exact single-stage Tsiolkovsky mass ratio `m0 / mf = exp(dV / (Isp * g0))`,
/// propellant mass fraction, structural inert penalty, and remaining payload fraction.
pub fn compute_tsiolkovsky_mass_budget(dv_km_s: f64, bus: PropulsionBus) -> TsiolkovskyMassBudget {
    let isp = bus.specific_impulse_s().max(1.0);
    let ve = isp * STANDARD_GRAVITY_KM_S2;
    let dv = dv_km_s.max(0.0);
    let exponent = (dv / ve).min(30.0);
    let mass_ratio = exponent.exp();
    let propellant_mass_fraction = (1.0 - (-exponent).exp()).clamp(0.0, 1.0);
    let eps = bus.structural_inert_fraction().clamp(0.0, 0.9);
    let inert_tankage_fraction = (eps / (1.0 - eps)) * propellant_mass_fraction;
    let payload_mass_fraction = (1.0 - propellant_mass_fraction - inert_tankage_fraction).max(0.0);
    let feasibility = if payload_mass_fraction > 0.08 {
        "Single-Stage Nominal".to_string()
    } else if payload_mass_fraction > 0.0 {
        "Marginal Single-Stage".to_string()
    } else {
        "Multi-Stage / High-Isp Required".to_string()
    };

    TsiolkovskyMassBudget {
        bus_label: bus.label().to_string(),
        specific_impulse_s: isp,
        exhaust_vel_km_s: ve,
        delta_v_km_s: dv,
        mass_ratio,
        propellant_mass_fraction,
        inert_tankage_fraction,
        payload_mass_fraction,
        feasibility,
    }
}

fn effective_heliocentric_body<'a>(
    target: &'a CelestialBody,
    catalog: &'a [CelestialBody],
) -> &'a CelestialBody {
    if target.category == BodyCategory::Moon {
        if let Some(pid) = target.parent_id.as_deref() {
            if let Some(parent) = catalog.iter().find(|b| b.id == pid) {
                return parent;
            }
        }
    }
    target
}

/// Solves the 3D single-revolution universal-variable Lambert boundary-value problem
/// connecting `r1` to `r2` in `dt_sec` under gravitational parameter `mu`.
/// `dm = 1.0` solves the short-way (`0 < dnu < pi`) branch; `dm = -1.0` solves the long-way (`pi < dnu < 2*pi`) branch.
pub fn solve_lambert_branch(
    r1: Vec3d,
    r2: Vec3d,
    dt_sec: f64,
    mu: f64,
    dm: f64,
) -> Option<(Vec3d, Vec3d)> {
    if dt_sec <= 1.0 || mu <= 0.0 {
        return None;
    }
    let r1_mag = r1.length();
    let r2_mag = r2.length();
    if r1_mag < 1.0 || r2_mag < 1.0 {
        return None;
    }
    let cos_dnu = (r1.dot(r2) / (r1_mag * r2_mag)).clamp(-1.0, 1.0);
    let a_coeff = dm * (r1_mag * r2_mag * (1.0 + cos_dnu)).sqrt();
    if a_coeff.abs() < 10.0 {
        return None;
    }

    let sqrt_mu = mu.sqrt();
    let eval = |z: f64| -> Option<(f64, f64, f64, f64)> {
        let (c, s) = stumpff_c_s(z);
        if c <= 1e-12 {
            return None;
        }
        let y = r1_mag + r2_mag + a_coeff * (z * s - 1.0) / c.sqrt();
        if y <= 1e-6 || !y.is_finite() {
            return None;
        }
        let chi = (y / c).sqrt();
        let t = (chi * chi * chi * s + a_coeff * y.sqrt()) / sqrt_mu;
        if !t.is_finite() {
            return None;
        }
        Some((y, t, c, s))
    };

    let z_max = 4.0 * PI * PI - 1e-4;
    let mut hi = z_max;
    if let Some((_, t_hi, _, _)) = eval(hi) {
        if t_hi < dt_sec {
            return None;
        }
    } else {
        // Pull hi slightly back until C(hi) and y(hi) are valid
        let mut found_hi = false;
        for step in 1..=20 {
            let cand = z_max - (step as f64) * 0.05;
            if let Some((_, t_c, _, _)) = eval(cand) {
                if t_c >= dt_sec {
                    hi = cand;
                    found_hi = true;
                    break;
                }
            }
        }
        if !found_hi {
            return None;
        }
    }

    // Find lower bracket `lo` where y(lo) > 0 and t(lo) <= dt_sec
    let mut lo = 0.0_f64;
    let mut found_lo = false;
    let mut last_invalid = -400.0_f64;
    let probe_zs = [
        0.0, -0.25, -1.0, -4.0, -12.0, -32.0, -80.0, -180.0, -400.0, -1200.0, -4000.0, -15000.0,
    ];
    for &z_try in &probe_zs {
        if let Some((_, t_try, _, _)) = eval(z_try) {
            if t_try <= dt_sec {
                lo = z_try;
                found_lo = true;
                break;
            } else {
                hi = hi.min(z_try);
            }
        } else if a_coeff > 0.0 {
            // y(z) crossed <= 0 below this z_try; valid domain starts between z_try and hi
            last_invalid = z_try;
            break;
        } else {
            break;
        }
    }

    if !found_lo {
        // Bisect inside [last_invalid, hi] to locate the lower edge of the valid y > 0 / t <= dt_sec domain
        let mut a = last_invalid;
        let mut b = hi;
        for _ in 0..56 {
            let m = 0.5 * (a + b);
            match eval(m) {
                None => a = m,
                Some((_, t_m, _, _)) => {
                    if t_m <= dt_sec {
                        lo = m;
                        found_lo = true;
                        break;
                    } else {
                        b = m;
                        hi = hi.min(m);
                    }
                }
            }
        }
        if !found_lo {
            return None;
        }
    }

    let mut z = 0.5 * (lo + hi);
    if z < lo || z > hi || eval(z).is_none() {
        z = 0.5 * (lo + hi);
    }

    let conv_tol = (dt_sec * 1e-11).clamp(1e-6, 1e-4);
    let mut prev_err_abs = f64::INFINITY;
    let mut stall_count = 0u32;

    for _ in 0..64 {
        let Some((y, t, c, s)) = eval(z) else {
            lo = z;
            z = 0.5 * (lo + hi);
            continue;
        };
        let err = t - dt_sec;
        if err < 0.0 {
            lo = lo.max(z);
        } else {
            hi = hi.min(z);
        }
        if err.abs() <= conv_tol || (hi - lo).abs() <= 1e-13 * hi.abs().max(1.0) {
            break;
        }
        if err.abs() >= prev_err_abs * 0.95 {
            stall_count += 1;
        } else {
            stall_count = 0;
        }
        prev_err_abs = err.abs();

        // Bate-Mueller-White Eq. (5.3-13) analytical dt/dz including + 0.75 * S^2 / C
        let dt_dz = if z.abs() > 1e-6 {
            let chi = (y / c).sqrt();
            (chi * chi * chi * ((c - 1.5 * s / c) / (2.0 * z) + 0.75 * s * s / c)
                + (a_coeff / 8.0) * (3.0 * s * y.sqrt() / c + a_coeff * (c / y).sqrt()))
                / sqrt_mu
        } else {
            (2.0_f64.sqrt() / 40.0 * y.powf(1.5)
                + (a_coeff / 8.0) * (y.sqrt() + a_coeff * (0.5 / y).sqrt()))
                / sqrt_mu
        };
        let cand = if stall_count < 2 && dt_dz.is_finite() && dt_dz > 1e-12 {
            z - err / dt_dz
        } else {
            stall_count = 0;
            0.5 * (lo + hi)
        };
        z = if cand > lo && cand < hi && eval(cand).is_some() {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }

    // Safeguarded bisection fallback if Newton did not reach conv_tol
    if let Some((_, t_check, _, _)) = eval(z) {
        if (t_check - dt_sec).abs() > conv_tol {
            for _ in 0..64 {
                let m = 0.5 * (lo + hi);
                let Some((_, t_m, _, _)) = eval(m) else {
                    lo = m;
                    continue;
                };
                z = m;
                let err = t_m - dt_sec;
                if err < 0.0 {
                    lo = m;
                } else {
                    hi = m;
                }
                if err.abs() <= conv_tol || (hi - lo).abs() <= 1e-14 * hi.abs().max(1.0) {
                    break;
                }
            }
        }
    }

    let (y_final, t_final, _, _) = eval(z)?;
    let accept_tol = (dt_sec * 1e-4).clamp(1e-3, 1.0);
    if y_final <= 1e-6 || !t_final.is_finite() || (t_final - dt_sec).abs() > accept_tol {
        return None;
    }
    let f = 1.0 - y_final / r1_mag;
    let g = a_coeff * (y_final / mu).sqrt();
    if g.abs() < 1e-6 {
        return None;
    }
    let g_dot = 1.0 - y_final / r2_mag;
    let v1 = r2.sub(r1.scale(f)).scale(1.0 / g);
    let v2 = r2.scale(g_dot).sub(r1).scale(1.0 / g);
    if !v1.length().is_finite() || !v2.length().is_finite() {
        return None;
    }
    Some((v1, v2))
}

pub fn target_capture_dv(target: &CelestialBody, v_inf_arr_km_s: f64) -> f64 {
    compute_capture_orbit(target, v_inf_arr_km_s).capture_dv_km_s
}

/// Computes a `cols x rows` 3D universal-variable Lambert Porkchop `delta_v` & `C3` contour matrix
/// from Earth to any Solar System body (or parent planet for moons) starting from `current_j2000_days`.
pub fn compute_porkchop_grid(
    target: &CelestialBody,
    catalog: &[CelestialBody],
    current_j2000_days: f64,
    cols: usize,
    rows: usize,
) -> PorkchopGrid {
    compute_porkchop_grid_with_offsets(
        target,
        catalog,
        current_j2000_days,
        &BTreeMap::new(),
        cols,
        rows,
    )
}

pub fn compute_porkchop_grid_with_offsets(
    target: &CelestialBody,
    catalog: &[CelestialBody],
    current_j2000_days: f64,
    comet_offsets: &BTreeMap<String, f64>,
    cols: usize,
    rows: usize,
) -> PorkchopGrid {
    let cols = cols.max(8);
    let rows = rows.max(8);
    let eff = effective_heliocentric_body(target, catalog);
    let earth = catalog.iter().find(|b| b.id == "earth").unwrap_or(eff);
    let eff_offset = if eff.category == BodyCategory::Comet {
        comet_offsets.get(&eff.id).copied().unwrap_or(0.0)
    } else {
        0.0
    };

    if eff.distance_ly > 0.0 || eff.id == "earth" || eff.id == "sun" || eff.category == BodyCategory::LagrangePoint {
        let base = compute_transfer_from_earth(target, catalog, 0.20);
        let dep_offsets_days: Vec<f64> = (0..cols).map(|c| c as f64 * 15.0).collect();
        let tof_days: Vec<f64> = (0..rows)
            .map(|r| base.physical_flight_days * (0.65 + 0.7 * (r as f64 / (rows - 1) as f64)))
            .collect();
        let mut dv_km_s = vec![0.0; cols * rows];
        let mut c3_km2_s2 = vec![base.c3_km2_s2; cols * rows];
        let mut min_dv = f64::MAX;
        let mut max_dv = 0.0_f64;
        let mut best_c = 0;
        let mut best_r = rows / 2;
        for r in 0..rows {
            for c in 0..cols {
                let ratio = tof_days[r] / base.physical_flight_days.max(0.1);
                let val = base.total_delta_v_km_s
                    * (0.85 + 0.22 * (ratio - 1.0).powi(2) + 0.03 * ((c as f64 * 0.4).sin()).abs());
                dv_km_s[r * cols + c] = val;
                c3_km2_s2[r * cols + c] = base.c3_km2_s2 * (0.85 + 0.22 * (ratio - 1.0).powi(2));
                if val < min_dv {
                    min_dv = val;
                    best_c = c;
                    best_r = r;
                }
                max_dv = max_dv.max(val);
            }
        }
        return PorkchopGrid {
            cols,
            rows,
            best_dep_offset_days: dep_offsets_days[best_c],
            best_tof_days: tof_days[best_r],
            best_c3_km2_s2: c3_km2_s2[best_r * cols + best_c],
            dep_offsets_days,
            tof_days,
            dv_km_s,
            c3_km2_s2,
            min_dv_km_s: min_dv,
            max_dv_km_s: max_dv,
            best_col: best_c,
            best_row: best_r,
            synodic_period_days: 365.25,
            phase_error_deg: 0.0,
        };
    }

    let t_earth = 365.256;
    let t_targ = eff.orbital_period_days.max(30.0);
    let synodic = (1.0 / ((1.0 / t_earth) - (1.0 / t_targ)).abs()).clamp(90.0, 900.0);
    let a1 = 1.0_f64;
    let a2 = eff.semi_major_axis_au.max(0.2);
    let t_hohmann_days =
        PI * (((0.5 * (a1 + a2) * AU_KM).powi(3)) / GM_SUN_KM3_S2).sqrt() / 86_400.0;

    // Optimal Hohmann phase angle (radians) at departure
    let opt_phase = (PI * (1.0 - ((a1 + a2) / (2.0 * a2)).powf(1.5))).rem_euclid(TAU);
    let p_e_now = kepler_position_au(
        earth.semi_major_axis_au,
        earth.eccentricity,
        earth.inclination_deg,
        earth.lon_ascending_node_deg,
        earth.arg_periapsis_deg,
        earth.mean_anomaly_j2000_deg,
        earth.orbital_period_days,
        current_j2000_days,
    );
    let p_t_now = kepler_position_au(
        eff.semi_major_axis_au,
        eff.eccentricity,
        eff.inclination_deg,
        eff.lon_ascending_node_deg,
        eff.arg_periapsis_deg,
        eff.mean_anomaly_j2000_deg + eff_offset,
        eff.orbital_period_days,
        current_j2000_days,
    );
    let lon_e_now = p_e_now.z.atan2(p_e_now.x);
    let lon_t_now = p_t_now.z.atan2(p_t_now.x);
    let cur_phase = (lon_t_now - lon_e_now).rem_euclid(TAU);
    let mut phase_err = (cur_phase - opt_phase).to_degrees();
    while phase_err > 180.0 {
        phase_err -= 360.0;
    }
    while phase_err < -180.0 {
        phase_err += 360.0;
    }

    let span_dep = (synodic * 1.15).clamp(160.0, 820.0);
    let dep_offsets_days: Vec<f64> = (0..cols)
        .map(|c| span_dep * (c as f64 / (cols - 1) as f64))
        .collect();
    let tof_days: Vec<f64> = (0..rows)
        .map(|r| t_hohmann_days * (0.48 + 1.15 * (r as f64 / (rows - 1) as f64)))
        .collect();

    let r_leo = EARTH_RADIUS_KM + LEO_ALTITUDE_KM;
    let v_leo = (GM_EARTH_KM3_S2 / r_leo).sqrt();
    let base_hoh = compute_transfer_from_earth(target, catalog, 0.05);

    let mut dv_km_s = vec![0.0; cols * rows];
    let mut c3_km2_s2 = vec![0.0; cols * rows];
    let mut min_dv = f64::MAX;
    let mut max_dv = 0.0_f64;
    let mut best_c = 0;
    let mut best_r = 0;

    for (r_idx, &tof) in tof_days.iter().enumerate() {
        let dt_sec = tof * 86_400.0;
        for (c_idx, &dep_off) in dep_offsets_days.iter().enumerate() {
            let t_dep = current_j2000_days + dep_off;
            let t_arr = t_dep + tof;

            let (r_e, v_e) = kepler_state_ecliptic_km(earth, t_dep, 0.0);
            let (r_t, v_t) = kepler_state_ecliptic_km(eff, t_arr, eff_offset);

            let mut best_cell: Option<(f64, f64)> = None;
            for dm in [1.0_f64, -1.0_f64] {
                if let Some((v1, v2)) = solve_lambert_branch(r_e, r_t, dt_sec, GM_SUN_KM3_S2, dm) {
                    let v_inf_dep = v1.sub(v_e).length();
                    let c3 = v_inf_dep * v_inf_dep;
                    let v_perigee = (c3 + 2.0 * GM_EARTH_KM3_S2 / r_leo).sqrt();
                    let dv_dep = (v_perigee - v_leo).abs();

                    let v_inf_arr = v2.sub(v_t).length();
                    let dv_arr = target_capture_dv(eff, v_inf_arr);
                    let total_dv = dv_dep + dv_arr;

                    if total_dv.is_finite()
                        && best_cell.map_or(true, |(prev_dv, _)| total_dv < prev_dv)
                    {
                        best_cell = Some((total_dv, c3));
                    }
                }
            }

            let (total_dv, c3) = best_cell.unwrap_or((base_hoh.total_delta_v_km_s * 3.0, 120.0));
            let capped_dv = total_dv.min(base_hoh.total_delta_v_km_s * 4.5 + 18.0);
            dv_km_s[r_idx * cols + c_idx] = capped_dv;
            c3_km2_s2[r_idx * cols + c_idx] = c3;
            if capped_dv < min_dv {
                min_dv = capped_dv;
                best_c = c_idx;
                best_r = r_idx;
            }
            max_dv = max_dv.max(capped_dv);
        }
    }

    PorkchopGrid {
        cols,
        rows,
        best_dep_offset_days: dep_offsets_days[best_c],
        best_tof_days: tof_days[best_r],
        best_c3_km2_s2: c3_km2_s2[best_r * cols + best_c],
        dep_offsets_days,
        tof_days,
        dv_km_s,
        c3_km2_s2,
        min_dv_km_s: min_dv,
        max_dv_km_s: max_dv,
        best_col: best_c,
        best_row: best_r,
        synodic_period_days: synodic,
        phase_error_deg: phase_err,
    }
}

#[derive(Debug, Clone)]
pub struct GravityAssistSolution {
    pub assist_id: String,
    pub assist_name: String,
    pub direct_dv_km_s: f64,
    pub assisted_dv_km_s: f64,
    pub dv_saved_km_s: f64,
    pub turn_angle_deg: f64,
    pub periapsis_alt_km: f64,
    pub total_flight_days: f64,
    pub v_inf_flyby_km_s: f64,
    pub max_turn_angle_deg: f64,
    pub tisserand_parameter: f64,
}

pub const ASSIST_CANDIDATE_IDS: [&str; 4] = ["venus", "mars", "jupiter", "saturn"];

fn leo_escape_dv_from_v_inf(v_inf_km_s: f64) -> f64 {
    let r_leo = EARTH_RADIUS_KM + LEO_ALTITUDE_KM;
    let v_leo = (GM_EARTH_KM3_S2 / r_leo).sqrt();
    let v_perigee = (v_inf_km_s * v_inf_km_s + 2.0 * GM_EARTH_KM3_S2 / r_leo).sqrt();
    (v_perigee - v_leo).abs()
}

/// Evaluates a genuine patched-conic 2-leg Gravity-Assist Slingshot (`Earth -> Assist -> Target`),
/// enforcing radial reachability, `v_inf` matching, hyperbolic bending limits, and positive `delta_v` savings.
pub fn compute_gravity_assist(
    assist: &CelestialBody,
    target: &CelestialBody,
    catalog: &[CelestialBody],
) -> Option<GravityAssistSolution> {
    let eff_target = effective_heliocentric_body(target, catalog);
    if assist.id == eff_target.id
        || assist.id == "earth"
        || target.id == "earth"
        || eff_target.id == "moon"
        || eff_target.category == BodyCategory::LagrangePoint
        || eff_target.distance_ly > 0.0
    {
        return None;
    }

    let r_e = AU_KM;
    let a_a_au = assist.semi_major_axis_au;
    let a_t_au = if eff_target.id == "sun" {
        0.08
    } else {
        eff_target.semi_major_axis_au.max(0.08)
    };
    let q_max_t_au = a_t_au * (1.0 + eff_target.eccentricity.clamp(0.0, 0.99));

    // Radial feasibility gates:
    // - Outward assists (Mars/Jupiter/Saturn) cannot assist targets inside Earth or strictly inside assist orbit
    //   unless the target's apohelion reaches the assist orbit.
    // - Inward assist (Venus) can assist inner targets (a_t < a_a) or high-e comets, not outer-giant transfers via single flyby.
    if a_a_au > 1.0 {
        if a_t_au < 0.95 || (a_t_au < a_a_au * 0.95 && q_max_t_au < a_a_au * 0.95) {
            return None;
        }
    } else if a_t_au > 1.25 {
        return None;
    }

    let r_a = a_a_au * AU_KM;
    let r_t = a_t_au * AU_KM;
    let v_e = (GM_SUN_KM3_S2 / r_e).sqrt();
    let v_a = (GM_SUN_KM3_S2 / r_a).sqrt();
    let v_t = (GM_SUN_KM3_S2 / r_t).sqrt();

    // Evaluate direct physical cost including 3D inclination plane change on the same footing as assisted
    let a_dir = 0.5 * (r_e + r_t);
    let v_dir_e = (GM_SUN_KM3_S2 * (2.0 / r_e - 1.0 / a_dir)).sqrt();
    let v_dir_t = (GM_SUN_KM3_S2 * (2.0 / r_t - 1.0 / a_dir)).sqrt();
    let dv_dep_dir = leo_escape_dv_from_v_inf((v_dir_e - v_e).abs());
    let dv_arr_dir = target_capture_dv(eff_target, (v_t - v_dir_t).abs());
    let inc_diff_rad = eff_target.inclination_deg.abs().to_radians();
    let v_mid_dir = (GM_SUN_KM3_S2 / a_dir).sqrt();
    let dv_plane_dir = 2.0 * v_mid_dir * (inc_diff_rad * 0.5).sin();
    let direct_phys_dv = dv_dep_dir + dv_arr_dir + dv_plane_dir;

    let peri_alt = if assist.radius_km > 20_000.0 {
        45_000.0
    } else {
        650.0
    };
    let r_p = assist.radius_km + peri_alt;
    let mu_assist = assist.gm_km3_s2().max(1_000.0);
    let outward = r_t > r_a;

    // Require minimum tangential speed at r_a to reach r_t (inward or outward)
    let a2_min = 0.5 * (r_a + r_t);
    let v_req_a = (GM_SUN_KM3_S2 * (2.0 / r_a - 1.0 / a2_min)).sqrt();

    let mut best_sol: Option<(f64, f64, f64, f64, f64, f64)> = None; // (assisted_phys_dv, turn_deg, flight_days, v_inf_in, delta_max_deg, tisserand)

    for step in 0..=32 {
        let alpha = (step as f64) * 0.015;
        let (r_p1, r_a1) = if r_a > r_e {
            (r_e, r_a * (1.0 + alpha))
        } else {
            ((r_a * (1.0 - alpha)).max(0.18 * AU_KM), r_e)
        };
        let a1 = 0.5 * (r_p1 + r_a1);
        let eps1 = -GM_SUN_KM3_S2 / (2.0 * a1);
        let h1 = (2.0 * GM_SUN_KM3_S2 * r_p1 * r_a1 / (r_p1 + r_a1)).sqrt();

        let v_1e_sq = (2.0 * (eps1 + GM_SUN_KM3_S2 / r_e)).max(0.0);
        let v_t1e = h1 / r_e;
        let v_r1e = (v_1e_sq - v_t1e * v_t1e).max(0.0).sqrt();
        let v_inf_dep = ((v_t1e - v_e).powi(2) + v_r1e * v_r1e).sqrt();
        let dv_dep_1 = leo_escape_dv_from_v_inf(v_inf_dep);

        let v_1a_sq = (2.0 * (eps1 + GM_SUN_KM3_S2 / r_a)).max(0.0);
        let v_t1a = h1 / r_a;
        let v_r1a = (v_1a_sq - v_t1a * v_t1a).max(0.0).sqrt();
        let v_in_t = v_t1a - v_a;
        let v_inf_in = (v_r1a * v_r1a + v_in_t * v_in_t).sqrt();
        if v_inf_in < 0.05 {
            continue;
        }

        // Maximum hyperbolic deflection angle at safe periapsis r_p
        let sin_half_max = 1.0 / (1.0 + (r_p * v_inf_in * v_inf_in) / mu_assist);
        let delta_max_rad = 2.0 * sin_half_max.clamp(0.0, 0.9999).asin();

        // Angle of v_in relative to +v_a (0 = purely prograde +v_a, pi = purely retrograde -v_a)
        let ang_in = v_r1a.atan2(v_in_t).abs();
        let ang_lo = (ang_in - delta_max_rad).max(0.0);
        let ang_hi = (ang_in + delta_max_rad).min(PI);

        // Scan achievable post-flyby deflection angles inside [ang_lo, ang_hi] for unpowered/trim trajectories
        let samples = 24usize;
        for si in 0..=samples {
            let frac = si as f64 / samples as f64;
            let ang_out = ang_lo + (ang_hi - ang_lo) * frac;
            let turn_rad = (ang_out - ang_in).abs();
            let turn_deg = turn_rad.to_degrees();
            if turn_deg < 4.0 {
                continue;
            }

            let v_out_r = v_inf_in * ang_out.sin();
            let v_out_t = v_a + v_inf_in * ang_out.cos();
            let v_out_mag = (v_out_r * v_out_r + v_out_t * v_out_t).sqrt();

            // Require unpowered post-flyby orbit to reach (or within 0.35 km/s Oberth trim of) Leg 2 energy
            let (v_helio_2, h2, dv_flyby) = if outward {
                if v_out_mag >= v_req_a {
                    (v_out_mag, r_a * v_out_t, 0.0)
                } else if v_req_a - v_out_mag <= 0.35 {
                    let v_inf_need = (v_req_a - v_a).max(0.0);
                    let v_p_out = (v_inf_need * v_inf_need + 2.0 * mu_assist / r_p).sqrt();
                    let v_p_in = (v_inf_in * v_inf_in + 2.0 * mu_assist / r_p).sqrt();
                    (v_req_a, r_a * v_req_a, (v_p_out - v_p_in).abs())
                } else {
                    continue;
                }
            } else if v_out_mag <= v_req_a {
                (v_out_mag, r_a * v_out_t, 0.0)
            } else if v_out_mag - v_req_a <= 0.35 {
                let v_inf_need = (v_a - v_req_a).abs();
                let v_p_out = (v_inf_need * v_inf_need + 2.0 * mu_assist / r_p).sqrt();
                let v_p_in = (v_inf_in * v_inf_in + 2.0 * mu_assist / r_p).sqrt();
                (v_req_a, r_a * v_req_a, (v_p_out - v_p_in).abs())
            } else {
                continue;
            };

            let eps2 = 0.5 * v_helio_2 * v_helio_2 - GM_SUN_KM3_S2 / r_a;
            let a2 = if eps2.abs() > 1e-6 {
                -GM_SUN_KM3_S2 / (2.0 * eps2)
            } else {
                10.0 * r_t
            };
            let v_2t_sq = 2.0 * (eps2 + GM_SUN_KM3_S2 / r_t);
            if v_2t_sq < 0.0 {
                continue;
            }
            let v_t2t = h2 / r_t;
            let v_r2t = (v_2t_sq - v_t2t * v_t2t).max(0.0).sqrt();
            let v_inf_arr = ((v_t2t - v_t).powi(2) + v_r2t * v_r2t).sqrt();
            let dv_arr_2 = target_capture_dv(eff_target, v_inf_arr);

            // Residual plane change not absorbed by 3D B-plane flyby cranking
            let flyby_inc_crank = (delta_max_rad * 0.5).min(inc_diff_rad);
            let rem_inc = (inc_diff_rad - flyby_inc_crank).max(0.0);
            let dv_plane_2 = 2.0 * v_t * (rem_inc * 0.5).sin();

            let assisted_phys_dv = dv_dep_1 + dv_flyby + dv_arr_2 + dv_plane_2;
            let t_leg1_days = PI * (a1.powi(3) / GM_SUN_KM3_S2).sqrt() / 86_400.0;
            let a2_pos = a2.abs().max(0.5 * (r_a + r_t));
            let t_leg2_days = PI * (a2_pos.powi(3) / GM_SUN_KM3_S2).sqrt() / 86_400.0;
            let total_days = t_leg1_days + t_leg2_days;

            if best_sol.map_or(true, |(best_dv, _, _, _, _, _)| assisted_phys_dv < best_dv) {
                // Tisserand invariant relative to assist body for the post-flyby transfer leg:
                // T_p = a_assist / a_2 + 2 * sqrt((a_2 / a_assist) * (1 - e_2^2)) * cos(i_rel)
                let p2 = (h2 * h2) / GM_SUN_KM3_S2;
                let ratio_a = (r_a / a2_pos).clamp(0.05, 20.0);
                let cos_i_rel = rem_inc.cos();
                let tisserand = ratio_a + 2.0 * (p2 / r_a).max(0.0).sqrt() * cos_i_rel;
                best_sol = Some((
                    assisted_phys_dv,
                    turn_deg,
                    total_days,
                    v_inf_in,
                    delta_max_rad.to_degrees(),
                    tisserand,
                ));
            }
        }
    }

    let (assisted_phys_dv, turn_deg, flight_days, v_inf_flyby, max_turn_deg, tisserand) =
        best_sol?;
    let dv_saved = direct_phys_dv - assisted_phys_dv;
    if dv_saved <= 0.25 {
        return None;
    }

    Some(GravityAssistSolution {
        assist_id: assist.id.clone(),
        assist_name: assist.name.clone(),
        direct_dv_km_s: direct_phys_dv,
        assisted_dv_km_s: assisted_phys_dv,
        dv_saved_km_s: dv_saved,
        turn_angle_deg: turn_deg,
        periapsis_alt_km: peri_alt,
        total_flight_days: flight_days,
        v_inf_flyby_km_s: v_inf_flyby,
        max_turn_angle_deg: max_turn_deg,
        tisserand_parameter: tisserand,
    })
}

pub const DEFAULT_MISSION_BUDGET_TARGETS: &[&str] = &[
    "sun_earth_l2",
    "venus",
    "mars",
    "ceres",
    "jupiter",
    "europa",
    "saturn",
    "titan",
    "uranus",
    "neptune",
];

/// Comparative mission delta-v, C3, time-of-flight, and gravity-assist savings entry
/// for a single Solar System or Sun–Earth L2 destination.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionBudgetTargetRow {
    pub target_id: String,
    pub target_name: String,
    pub category: String,
    pub regime: String,
    pub semi_major_axis_au: f64,
    pub transfer_dv_km_s: f64,
    pub c3_km2_s2: f64,
    pub time_of_flight_days: f64,
    pub capture_orbit_vel_km_s: f64,
    pub best_assist_body: Option<String>,
    pub assisted_dv_km_s: Option<f64>,
    pub dv_saved_km_s: f64,
    pub assisted_flight_days: Option<f64>,
    #[serde(default)]
    pub propellant_frac_chemical: f64,
    #[serde(default)]
    pub propellant_frac_ion: f64,
    #[serde(default)]
    pub propellant_frac_rtg: f64,
}

/// Multi-target Hohmann / Sun–Earth L2 transfer delta-v & time-of-flight mission budget comparator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionTransferBudgetReport {
    pub l2_distance_km: f64,
    pub l2_halo_period_xy_days: f64,
    pub l2_halo_period_z_days: f64,
    pub rows: Vec<MissionBudgetTargetRow>,
}

/// Computes a multi-target Hohmann + Sun–Earth L2 halo transfer delta-v & time-of-flight
/// mission budget table across `target_ids` (defaulting to `DEFAULT_MISSION_BUDGET_TARGETS` if empty).
pub fn compute_multi_target_transfer_budget(
    target_ids: &[&str],
    catalog: &[CelestialBody],
) -> MissionTransferBudgetReport {
    let ids: &[&str] = if target_ids.is_empty() {
        DEFAULT_MISSION_BUDGET_TARGETS
    } else {
        target_ids
    };
    let l2_dyn = compute_sun_earth_l2_dynamics();

    let mut rows = Vec::new();
    for &id in ids {
        let key = id.trim().to_ascii_lowercase();
        let Some(target) = catalog.iter().find(|b| b.id == key) else {
            continue;
        };
        let sol = compute_transfer_from_earth(target, catalog, 0.05);
        let regime = if target.category == BodyCategory::LagrangePoint {
            "Sun-Earth L2 Halo"
        } else if target.distance_ly > 0.0 {
            "Relativistic Interstellar"
        } else {
            "Heliocentric Hohmann"
        };

        let mut best_assist: Option<GravityAssistSolution> = None;
        for aid in ASSIST_CANDIDATE_IDS {
            if let Some(ab) = catalog.iter().find(|b| b.id == aid) {
                if let Some(ga) = compute_gravity_assist(ab, target, catalog) {
                    if best_assist
                        .as_ref()
                        .map_or(true, |prev| ga.dv_saved_km_s > prev.dv_saved_km_s)
                    {
                        best_assist = Some(ga);
                    }
                }
            }
        }

        let (best_assist_body, assisted_dv_km_s, dv_saved_km_s, assisted_flight_days) =
            match best_assist {
                Some(ga) => (
                    Some(ga.assist_name),
                    Some(ga.assisted_dv_km_s),
                    ga.dv_saved_km_s,
                    Some(ga.total_flight_days),
                ),
                None => (None, None, 0.0, None),
            };

        let eff_dv = assisted_dv_km_s.unwrap_or(sol.total_delta_v_km_s);
        let prop_chem = compute_tsiolkovsky_mass_budget(eff_dv, PropulsionBus::ChemicalCentaur)
            .propellant_mass_fraction;
        let prop_ion = compute_tsiolkovsky_mass_budget(eff_dv, PropulsionBus::SolarElectricIon)
            .propellant_mass_fraction;
        let prop_rtg = compute_tsiolkovsky_mass_budget(eff_dv, PropulsionBus::RtgNuclearElectric)
            .propellant_mass_fraction;

        rows.push(MissionBudgetTargetRow {
            target_id: target.id.clone(),
            target_name: target.name.clone(),
            category: format!("{:?}", target.category),
            regime: regime.to_string(),
            semi_major_axis_au: target.semi_major_axis_au,
            transfer_dv_km_s: sol.total_delta_v_km_s,
            c3_km2_s2: sol.c3_km2_s2,
            time_of_flight_days: sol.physical_flight_days,
            capture_orbit_vel_km_s: sol.capture_orbit_vel_km_s,
            best_assist_body,
            assisted_dv_km_s,
            dv_saved_km_s,
            assisted_flight_days,
            propellant_frac_chemical: prop_chem,
            propellant_frac_ion: prop_ion,
            propellant_frac_rtg: prop_rtg,
        });
    }

    MissionTransferBudgetReport {
        l2_distance_km: l2_dyn.l2_distance_km,
        l2_halo_period_xy_days: l2_dyn.period_xy_days,
        l2_halo_period_z_days: l2_dyn.period_z_days,
        rows,
    }
}

impl MissionTransferBudgetReport {
    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "target_id,target_name,category,regime,semi_major_axis_au,transfer_dv_km_s,c3_km2_s2,time_of_flight_days,capture_orbit_vel_km_s,best_assist_body,assisted_dv_km_s,dv_saved_km_s,assisted_flight_days,propellant_frac_chemical,propellant_frac_ion,propellant_frac_rtg\n",
        );
        for r in &self.rows {
            out.push_str(&format!(
                "{},\"{}\",{},\"{}\",{:.4},{:.3},{:.2},{:.1},{:.3},{},{},{:.3},{},{:.4},{:.4},{:.4}\n",
                r.target_id,
                r.target_name,
                r.category,
                r.regime,
                r.semi_major_axis_au,
                r.transfer_dv_km_s,
                r.c3_km2_s2,
                r.time_of_flight_days,
                r.capture_orbit_vel_km_s,
                r.best_assist_body.as_deref().unwrap_or("none"),
                r.assisted_dv_km_s
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "na".into()),
                r.dv_saved_km_s,
                r.assisted_flight_days
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "na".into()),
                r.propellant_frac_chemical,
                r.propellant_frac_ion,
                r.propellant_frac_rtg,
            ));
        }
        out
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn format_table(&self) -> String {
        let mut out = format!(
            "=== HelioProbe Multi-Target Hohmann & Sun-Earth L2 Mission Budget (L2={:.0} km, Halo T_xy={:.1} d) ===\n",
            self.l2_distance_km, self.l2_halo_period_xy_days
        );
        out.push_str(&format!(
            "{:<14} {:<19} {:>7} {:>9} {:>9} {:>10} {:>10}\n",
            "Target", "Regime", "a(AU)", "dV(km/s)", "C3", "TOF(d)", "AssistSave"
        ));
        for r in &self.rows {
            out.push_str(&format!(
                "{:<14} {:<19} {:>7.3} {:>9.2} {:>9.1} {:>10.1} {:>10}\n",
                r.target_id,
                r.regime,
                r.semi_major_axis_au,
                r.transfer_dv_km_s,
                r.c3_km2_s2,
                r.time_of_flight_days,
                if r.dv_saved_km_s > 0.0 {
                    format!(
                        "-{:.2} ({})",
                        r.dv_saved_km_s,
                        r.best_assist_body.as_deref().unwrap_or("?")
                    )
                } else {
                    "—".to_string()
                }
            ));
        }
        out
    }
}

/// NASA Deep Space Network (DSN) ground-station aperture profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DsnAntennaKind {
    Dsn70m,
    Dsn34mBwg,
}

impl DsnAntennaKind {
    pub fn from_str_lossy(raw: &str) -> Self {
        let lc = raw.trim().to_ascii_lowercase();
        if lc.contains("34") {
            Self::Dsn34mBwg
        } else {
            Self::Dsn70m
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Dsn70m => "DSN 70m DSS",
            Self::Dsn34mBwg => "DSN 34m BWG",
        }
    }

    /// Ground-station figure of merit G/T (dB/K) at X-band (8.42 GHz) and Ka-band (32.0 GHz).
    pub fn g_over_t_db_k(self) -> (f64, f64) {
        match self {
            Self::Dsn70m => (61.0, 65.5),
            Self::Dsn34mBwg => (54.2, 64.5),
        }
    }
}

/// Deep Space Network RF downlink (X-band & Ka-band) and solar/MMRTG power-margin row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DsnLinkBudgetRow {
    pub target_id: String,
    pub target_name: String,
    pub category: String,
    pub helio_r_au: f64,
    pub min_range_au: f64,
    pub max_range_au: f64,
    pub owlt_min_s: f64,
    pub owlt_max_s: f64,
    pub fspl_x_min_db: f64,
    pub fspl_ka_min_db: f64,
    pub cn0_x_min_db_hz: f64,
    pub cn0_ka_min_db_hz: f64,
    pub x_band_max_kbps: f64,
    pub x_band_min_kbps: f64,
    pub ka_band_max_kbps: f64,
    pub ka_band_min_kbps: f64,
    pub solar_flux_w_m2: f64,
    pub solar_array_power_w: f64,
    pub mmrtg_power_5yr_w: f64,
    pub power_recommendation: String,
}

/// Multi-target DSN RF Link Budget & Solar/RTG Power-Margin Audit report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DsnLinkPowerAudit {
    pub dish_diameter_m: f64,
    pub tx_power_w: f64,
    pub dsn_antenna: String,
    pub rows: Vec<DsnLinkBudgetRow>,
}

/// Per-target Hohmann vs. Bi-Elliptic vs. Edelbaum low-thrust trade-off, Oberth capture sensitivity,
/// and Stefan-Boltzmann spacecraft radiative thermal equilibrium audit row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionTradeThermalRow {
    pub target_id: String,
    pub target_name: String,
    pub category: String,
    pub helio_r_au: f64,
    pub inclination_deg: f64,
    pub dv_hohmann_km_s: f64,
    pub dv_bielliptic_km_s: f64,
    pub bielliptic_beats_hohmann: bool,
    pub dv_edelbaum_km_s: f64,
    pub oberth_cap_low_km_s: f64,
    pub oberth_cap_high_km_s: f64,
    pub oberth_dv_savings_km_s: f64,
    pub chem_payload_frac: f64,
    pub sep_payload_frac: f64,
    pub nep_payload_frac: f64,
    pub eq_sphere_temp_k: f64,
    pub subsolar_plate_temp_k: f64,
    pub thermal_regime: String,
    pub recommended_architecture: String,
}

/// Multi-target Orbital Transfer Trade-Off, Oberth Capture & Radiative Thermal Equilibrium Audit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissionTradeThermalAudit {
    pub solar_absorptivity: f64,
    pub ir_emissivity: f64,
    pub bielliptic_apoapsis_mult: f64,
    pub rows: Vec<MissionTradeThermalRow>,
}

/// Exact Stefan-Boltzmann spherical equilibrium temperature `T_eq` (K) for irradiance `S` (W/m^2),
/// solar absorptivity `alpha_s`, and thermal IR emissivity `epsilon_ir`.
pub fn stefan_boltzmann_sphere_temp_k(
    solar_flux_w_m2: f64,
    alpha_s: f64,
    epsilon_ir: f64,
) -> f64 {
    const SIGMA_SB: f64 = 5.670_374_419e-8;
    let num = solar_flux_w_m2.max(0.0) * alpha_s.clamp(0.01, 1.0);
    let den = 4.0 * epsilon_ir.clamp(0.01, 1.0) * SIGMA_SB;
    (num / den).powf(0.25)
}

/// Exact Edelbaum (1961) continuous low-thrust heliocentric spiral delta-v (km/s) between circular
/// heliocentric radii `r1_au` and `r2_au` with plane change `delta_i_deg`.
pub fn edelbaum_low_thrust_dv_km_s(r1_au: f64, r2_au: f64, delta_i_deg: f64) -> f64 {
    const MU_SUN_KM3_S2: f64 = 1.327_124_400_18e11;
    const AU_KM: f64 = 149_597_870.7;
    let v1 = (MU_SUN_KM3_S2 / (r1_au.max(0.05) * AU_KM)).sqrt();
    let v2 = (MU_SUN_KM3_S2 / (r2_au.max(0.05) * AU_KM)).sqrt();
    let di_rad = delta_i_deg.abs().min(180.0).to_radians();
    let cos_term = (0.5 * std::f64::consts::PI * di_rad).cos();
    (v1 * v1 + v2 * v2 - 2.0 * v1 * v2 * cos_term)
        .max(0.0)
        .sqrt()
}

/// Compute Hohmann vs. Bi-Elliptic vs. Edelbaum low-thrust delta-v trade-off, fixed-energy Oberth
/// periapsis capture savings, Tsiolkovsky payload fractions, and Stefan-Boltzmann radiative thermal
/// equilibrium temperatures across catalog targets.
pub fn compute_mission_trade_thermal_audit(
    catalog: &[CelestialBody],
    target_id: Option<&str>,
    solar_absorptivity: f64,
    ir_emissivity: f64,
    bielliptic_apoapsis_mult: f64,
) -> MissionTradeThermalAudit {
    const MU_SUN_KM3_S2: f64 = 1.327_124_400_18e11;
    const AU_KM: f64 = 149_597_870.7;
    const SOLAR_CONST_W_M2: f64 = 1361.0;

    let alpha_s = solar_absorptivity.clamp(0.05, 1.0);
    let eps_ir = ir_emissivity.clamp(0.05, 1.0);
    let bi_mult = bielliptic_apoapsis_mult.clamp(1.5, 25.0);
    let r1_km = 1.0 * AU_KM;
    let v1 = (MU_SUN_KM3_S2 / r1_km).sqrt();

    let filter_key = target_id.map(|s| s.trim().to_ascii_lowercase());
    let mut rows = Vec::new();
    for body in catalog {
        if let Some(ref key) = filter_key {
            if body.id != *key {
                continue;
            }
        } else if matches!(
            body.category,
            BodyCategory::Star | BodyCategory::Exoplanet | BodyCategory::Nebula
        ) || body.id == "earth"
        {
            continue;
        }
        if body.distance_ly > 0.0 {
            continue;
        }

        let (helio_r_au, inc_deg) = if body.id == "sun_earth_l2" {
            (1.010_03, 0.0)
        } else if let Some(ref pid) = body.parent_id {
            catalog
                .iter()
                .find(|b| b.id == *pid)
                .map(|p| (p.semi_major_axis_au.max(0.1), p.inclination_deg))
                .unwrap_or((1.0, 0.0))
        } else {
            (body.semi_major_axis_au.max(0.1), body.inclination_deg)
        };

        let r2_km = helio_r_au * AU_KM;
        let v2 = (MU_SUN_KM3_S2 / r2_km).sqrt();

        // Exact coplanar Hohmann transfer
        let a_h = 0.5 * (r1_km + r2_km);
        let dv_h1 = ((MU_SUN_KM3_S2 * (2.0 / r1_km - 1.0 / a_h)).max(0.0).sqrt() - v1).abs();
        let dv_h2 = (v2 - (MU_SUN_KM3_S2 * (2.0 / r2_km - 1.0 / a_h)).max(0.0).sqrt()).abs();
        let dv_hohmann = dv_h1 + dv_h2;

        // Exact Bi-Elliptic transfer via intermediate apoapsis r_b = bi_mult * max(r1, r2)
        let r_b = bi_mult * r1_km.max(r2_km);
        let a_b1 = 0.5 * (r1_km + r_b);
        let a_b2 = 0.5 * (r_b + r2_km);
        let dv_b1 = ((MU_SUN_KM3_S2 * (2.0 / r1_km - 1.0 / a_b1)).max(0.0).sqrt() - v1).abs();
        let v_rb1 = (MU_SUN_KM3_S2 * (2.0 / r_b - 1.0 / a_b1)).max(0.0).sqrt();
        let v_rb2 = (MU_SUN_KM3_S2 * (2.0 / r_b - 1.0 / a_b2)).max(0.0).sqrt();
        let dv_b2 = (v_rb2 - v_rb1).abs();
        let dv_b3 = (v2 - (MU_SUN_KM3_S2 * (2.0 / r2_km - 1.0 / a_b2)).max(0.0).sqrt()).abs();
        let dv_bielliptic = dv_b1 + dv_b2 + dv_b3;
        let bielliptic_beats_hohmann = dv_bielliptic + 1e-6 < dv_hohmann;

        // Exact Edelbaum (1961) continuous low-thrust spiral including orbital inclination
        let dv_edelbaum = edelbaum_low_thrust_dv_km_s(1.0, helio_r_au, inc_deg);

        // Fixed-energy Oberth Effect capture comparison (a_cap = 8 * R_body, r_p = 1.15 R vs 3.0 R)
        let gm = body.gm_km3_s2();
        let r_body = body.radius_km.max(10.0);
        let (oberth_cap_low, oberth_cap_high, oberth_savings) = if gm > 1.0 {
            let a_cap = 8.0 * r_body;
            let v_inf = dv_h2.max(0.5);
            let cap_at = |r_p: f64| -> f64 {
                let v_hyp = (v_inf * v_inf + 2.0 * gm / r_p).sqrt();
                let v_ell = (2.0 * gm / r_p - gm / a_cap).max(0.0).sqrt();
                (v_hyp - v_ell).max(0.0)
            };
            let low = cap_at(1.15 * r_body);
            let high = cap_at(3.00 * r_body);
            (low, high, (high - low).max(0.0))
        } else {
            (0.0, 0.0, 0.0)
        };

        let chem_budget =
            compute_tsiolkovsky_mass_budget(dv_hohmann.min(dv_bielliptic), PropulsionBus::ChemicalCentaur);
        let sep_budget =
            compute_tsiolkovsky_mass_budget(dv_edelbaum, PropulsionBus::SolarElectricIon);
        let nep_budget =
            compute_tsiolkovsky_mass_budget(dv_edelbaum, PropulsionBus::RtgNuclearElectric);

        // Radiative thermal equilibrium (Stefan-Boltzmann)
        let solar_flux = SOLAR_CONST_W_M2 / (helio_r_au * helio_r_au);
        let eq_sphere_temp_k = stefan_boltzmann_sphere_temp_k(solar_flux, alpha_s, eps_ir);
        let subsolar_plate_temp_k = eq_sphere_temp_k * 4.0_f64.powf(0.25);

        let thermal_regime = if eq_sphere_temp_k >= 310.0 {
            "Sunshield / Active Louver Cooling"
        } else if eq_sphere_temp_k >= 170.0 {
            "Nominal Passive MLI & Radiators"
        } else {
            "RHU / Cryogenic Heater Required"
        };

        let recommended_architecture = if helio_r_au >= 4.0 {
            if bielliptic_beats_hohmann {
                "Bi-Elliptic / NEP + MMRTG"
            } else {
                "Nuclear Electric (NEP) + Oberth Capture"
            }
        } else if sep_budget.payload_mass_fraction > chem_budget.payload_mass_fraction + 0.15 {
            "Solar Electric (SEP) Spiral"
        } else {
            "Chemical Hohmann + Oberth Capture"
        };

        rows.push(MissionTradeThermalRow {
            target_id: body.id.clone(),
            target_name: body.name.clone(),
            category: format!("{:?}", body.category),
            helio_r_au,
            inclination_deg: inc_deg,
            dv_hohmann_km_s: dv_hohmann,
            dv_bielliptic_km_s: dv_bielliptic,
            bielliptic_beats_hohmann,
            dv_edelbaum_km_s: dv_edelbaum,
            oberth_cap_low_km_s: oberth_cap_low,
            oberth_cap_high_km_s: oberth_cap_high,
            oberth_dv_savings_km_s: oberth_savings,
            chem_payload_frac: chem_budget.payload_mass_fraction,
            sep_payload_frac: sep_budget.payload_mass_fraction,
            nep_payload_frac: nep_budget.payload_mass_fraction,
            eq_sphere_temp_k,
            subsolar_plate_temp_k,
            thermal_regime: thermal_regime.to_string(),
            recommended_architecture: recommended_architecture.to_string(),
        });
    }

    MissionTradeThermalAudit {
        solar_absorptivity: alpha_s,
        ir_emissivity: eps_ir,
        bielliptic_apoapsis_mult: bi_mult,
        rows,
    }
}

impl MissionTradeThermalAudit {
    pub fn to_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize mission trade & thermal audit JSON: {e}"))
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "target_id,target_name,category,helio_r_au,inclination_deg,dv_hohmann_km_s,dv_bielliptic_km_s,bielliptic_beats_hohmann,dv_edelbaum_km_s,oberth_cap_low_km_s,oberth_cap_high_km_s,oberth_dv_savings_km_s,chem_payload_frac,sep_payload_frac,nep_payload_frac,eq_sphere_temp_k,subsolar_plate_temp_k,thermal_regime,recommended_architecture\n",
        );
        for r in &self.rows {
            out.push_str(&format!(
                "{},\"{}\",{},{:.4},{:.2},{:.3},{:.3},{},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{:.4},{:.2},{:.2},\"{}\",\"{}\"\n",
                r.target_id,
                r.target_name.replace('"', "\"\""),
                r.category,
                r.helio_r_au,
                r.inclination_deg,
                r.dv_hohmann_km_s,
                r.dv_bielliptic_km_s,
                r.bielliptic_beats_hohmann,
                r.dv_edelbaum_km_s,
                r.oberth_cap_low_km_s,
                r.oberth_cap_high_km_s,
                r.oberth_dv_savings_km_s,
                r.chem_payload_frac,
                r.sep_payload_frac,
                r.nep_payload_frac,
                r.eq_sphere_temp_k,
                r.subsolar_plate_temp_k,
                r.thermal_regime,
                r.recommended_architecture,
            ));
        }
        out
    }

    pub fn format_table(&self) -> String {
        let mut out = format!(
            "HelioProbe Mission Trade & Radiative Thermal Audit | alpha_s={:.2}, eps_ir={:.2}, r_b={:.1}x\n\
             {:<16} {:>6} {:>7} {:>7} {:>8} {:>7} {:>6} {:<28}\n\
             {}\n",
            self.solar_absorptivity,
            self.ir_emissivity,
            self.bielliptic_apoapsis_mult,
            "Target",
            "r(AU)",
            "Hoh_dV",
            "BiE_dV",
            "Edel_dV",
            "Oberth",
            "T_eq(K)",
            "Thermal / Architecture",
            "-".repeat(96)
        );
        for r in &self.rows {
            out.push_str(&format!(
                "{:<16} {:>6.2} {:>7.2} {:>7.2} {:>8.2} {:>7.2} {:>6.1} {:<28}\n",
                r.target_name.chars().take(16).collect::<String>(),
                r.helio_r_au,
                r.dv_hohmann_km_s,
                r.dv_bielliptic_km_s,
                r.dv_edelbaum_km_s,
                r.oberth_dv_savings_km_s,
                r.eq_sphere_temp_k,
                r.recommended_architecture.chars().take(28).collect::<String>(),
            ));
        }
        out
    }
}

/// Compute Friis free-space path loss in dB for distance `d_m` (meters) and frequency `freq_hz` (Hz).
pub fn friis_fspl_db(d_m: f64, freq_hz: f64) -> f64 {
    const C_M_S: f64 = 299_792_458.0;
    let d = d_m.max(1.0);
    let arg = (4.0 * std::f64::consts::PI * d * freq_hz.max(1.0)) / C_M_S;
    20.0 * arg.log10()
}

/// Compute Deep Space Network X-band (8.42 GHz) & Ka-band (32.0 GHz) RF downlink rates,
/// one-way light time (OWLT), and Solar vs. MMRTG power margins across catalog targets.
pub fn compute_dsn_link_power_audit(
    catalog: &[CelestialBody],
    target_id: Option<&str>,
    dish_diameter_m: f64,
    tx_power_w: f64,
    dsn_antenna: DsnAntennaKind,
) -> DsnLinkPowerAudit {
    const C_M_S: f64 = 299_792_458.0;
    const AU_KM: f64 = 149_597_870.7;
    const K_BOLTZ_DBW: f64 = -228.599_167;
    const X_FREQ_HZ: f64 = 8.42e9;
    const KA_FREQ_HZ: f64 = 32.0e9;
    const HGA_EFF: f64 = 0.60;
    const TX_LOSS_DB: f64 = 1.5;
    const X_ATM_LOSS_DB: f64 = 1.5;
    const KA_ATM_LOSS_DB: f64 = 3.5;
    const REQ_EB_N0_PLUS_MARGIN_DB: f64 = 5.5; // 2.5 dB CCSDS LDPC + 3.0 dB margin
    const SOLAR_CONST_W_M2: f64 = 1361.0;
    const SOLAR_WING_AREA_M2: f64 = 15.0;
    const SOLAR_CELL_EFF: f64 = 0.30;
    const MMRTG_BOL_W: f64 = 110.0;
    const PU238_HALF_LIFE_YR: f64 = 87.7;

    let dish = dish_diameter_m.clamp(0.3, 12.0);
    let tx_w = tx_power_w.clamp(1.0, 500.0);
    let tx_dbw = 10.0 * tx_w.log10();

    let hga_gain_dbi = |freq_hz: f64| -> f64 {
        let lambda = C_M_S / freq_hz;
        let g = HGA_EFF * (std::f64::consts::PI * dish / lambda).powi(2);
        10.0 * g.max(1.0).log10()
    };
    let eirp_x = tx_dbw + hga_gain_dbi(X_FREQ_HZ) - TX_LOSS_DB;
    let eirp_ka = tx_dbw + hga_gain_dbi(KA_FREQ_HZ) - TX_LOSS_DB;
    let (gt_x, gt_ka) = dsn_antenna.g_over_t_db_k();
    let mmrtg_5yr = MMRTG_BOL_W * 0.5_f64.powf(5.0 / PU238_HALF_LIFE_YR);

    let filter_key = target_id.map(|s| s.trim().to_ascii_lowercase());
    let mut rows = Vec::new();
    for body in catalog {
        if let Some(ref key) = filter_key {
            if body.id != *key {
                continue;
            }
        } else if matches!(
            body.category,
            BodyCategory::Star | BodyCategory::Exoplanet | BodyCategory::Nebula
        ) || body.id == "earth"
        {
            continue;
        }
        if body.distance_ly > 0.0 {
            continue;
        }

        let helio_r_au = if body.id == "sun_earth_l2" {
            1.010_03
        } else if let Some(ref pid) = body.parent_id {
            catalog
                .iter()
                .find(|b| b.id == *pid)
                .map(|p| p.semi_major_axis_au.max(0.1))
                .unwrap_or(1.0)
        } else {
            body.semi_major_axis_au.max(0.1)
        };

        let (min_range_au, max_range_au) = if body.id == "sun_earth_l2" {
            (0.010_03, 0.010_03)
        } else if body.id == "moon" {
            (384_400.0 / AU_KM, 405_500.0 / AU_KM)
        } else {
            ((helio_r_au - 1.0).abs().max(0.05), helio_r_au + 1.0)
        };

        let d_min_km = min_range_au * AU_KM;
        let d_max_km = max_range_au * AU_KM;
        let owlt_min_s = d_min_km / (C_M_S * 1e-3);
        let owlt_max_s = d_max_km / (C_M_S * 1e-3);

        let fspl_x_min = friis_fspl_db(d_min_km * 1000.0, X_FREQ_HZ);
        let fspl_x_max = friis_fspl_db(d_max_km * 1000.0, X_FREQ_HZ);
        let fspl_ka_min = friis_fspl_db(d_min_km * 1000.0, KA_FREQ_HZ);
        let fspl_ka_max = friis_fspl_db(d_max_km * 1000.0, KA_FREQ_HZ);

        let cn0_x_min = eirp_x - fspl_x_min + gt_x - K_BOLTZ_DBW - X_ATM_LOSS_DB;
        let cn0_x_max = eirp_x - fspl_x_max + gt_x - K_BOLTZ_DBW - X_ATM_LOSS_DB;
        let cn0_ka_min = eirp_ka - fspl_ka_min + gt_ka - K_BOLTZ_DBW - KA_ATM_LOSS_DB;
        let cn0_ka_max = eirp_ka - fspl_ka_max + gt_ka - K_BOLTZ_DBW - KA_ATM_LOSS_DB;

        let to_kbps = |cn0_db_hz: f64| -> f64 {
            let rate_bps = 10.0_f64.powf((cn0_db_hz - REQ_EB_N0_PLUS_MARGIN_DB) / 10.0);
            (rate_bps / 1000.0).max(0.0)
        };

        let solar_flux = SOLAR_CONST_W_M2 / (helio_r_au * helio_r_au);
        let solar_power = solar_flux * SOLAR_WING_AREA_M2 * SOLAR_CELL_EFF;
        let power_rec = if solar_power >= 350.0 {
            "Solar Array"
        } else if solar_power >= 120.0 {
            "Solar-LILT (Juno-class)"
        } else {
            "MMRTG / Pu-238 RTG"
        };

        rows.push(DsnLinkBudgetRow {
            target_id: body.id.clone(),
            target_name: body.name.clone(),
            category: format!("{:?}", body.category),
            helio_r_au,
            min_range_au,
            max_range_au,
            owlt_min_s,
            owlt_max_s,
            fspl_x_min_db: fspl_x_min,
            fspl_ka_min_db: fspl_ka_min,
            cn0_x_min_db_hz: cn0_x_min,
            cn0_ka_min_db_hz: cn0_ka_min,
            x_band_max_kbps: to_kbps(cn0_x_min),
            x_band_min_kbps: to_kbps(cn0_x_max),
            ka_band_max_kbps: to_kbps(cn0_ka_min),
            ka_band_min_kbps: to_kbps(cn0_ka_max),
            solar_flux_w_m2: solar_flux,
            solar_array_power_w: solar_power,
            mmrtg_power_5yr_w: mmrtg_5yr,
            power_recommendation: power_rec.to_string(),
        });
    }

    DsnLinkPowerAudit {
        dish_diameter_m: dish,
        tx_power_w: tx_w,
        dsn_antenna: dsn_antenna.label().to_string(),
        rows,
    }
}

impl DsnLinkPowerAudit {
    pub fn to_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize DSN link budget audit JSON: {e}"))
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "target_id,target_name,category,helio_r_au,min_range_au,max_range_au,owlt_min_s,owlt_max_s,fspl_x_min_db,fspl_ka_min_db,cn0_x_min_db_hz,cn0_ka_min_db_hz,x_band_max_kbps,x_band_min_kbps,ka_band_max_kbps,ka_band_min_kbps,solar_flux_w_m2,solar_array_power_w,mmrtg_power_5yr_w,power_recommendation\n",
        );
        for r in &self.rows {
            out.push_str(&format!(
                "{},\"{}\",{},{:.4},{:.5},{:.5},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.2},\"{}\"\n",
                r.target_id,
                r.target_name.replace('"', "\"\""),
                r.category,
                r.helio_r_au,
                r.min_range_au,
                r.max_range_au,
                r.owlt_min_s,
                r.owlt_max_s,
                r.fspl_x_min_db,
                r.fspl_ka_min_db,
                r.cn0_x_min_db_hz,
                r.cn0_ka_min_db_hz,
                r.x_band_max_kbps,
                r.x_band_min_kbps,
                r.ka_band_max_kbps,
                r.ka_band_min_kbps,
                r.solar_flux_w_m2,
                r.solar_array_power_w,
                r.mmrtg_power_5yr_w,
                r.power_recommendation,
            ));
        }
        out
    }

    pub fn format_table(&self) -> String {
        let mut out = format!(
            "HelioProbe DSN RF Link Budget & Solar/RTG Power Audit | HGA {:.1} m | Tx {:.1} W | {}\n\
             {:<18} {:>6} {:>9} {:>10} {:>10} {:>9} {:>8} {:<22}\n\
             {}\n",
            self.dish_diameter_m,
            self.tx_power_w,
            self.dsn_antenna,
            "Target",
            "r(AU)",
            "OWLT(min)",
            "X(kbps)",
            "Ka(kbps)",
            "S(W/m2)",
            "P_sol(W)",
            "Power Bus",
            "-".repeat(98)
        );
        for r in &self.rows {
            out.push_str(&format!(
                "{:<18} {:>6.2} {:>9.2} {:>10.1} {:>10.1} {:>9.1} {:>8.1} {:<22}\n",
                r.target_name.chars().take(18).collect::<String>(),
                r.helio_r_au,
                r.owlt_min_s / 60.0,
                r.x_band_max_kbps,
                r.ka_band_max_kbps,
                r.solar_flux_w_m2,
                r.solar_array_power_w,
                r.power_recommendation
            ));
        }
        out
    }
}

/// Planetary/lunar zonal oblateness harmonic `J_2` from NASA NSSDCA / JPL SSD gravity models.
pub fn body_j2_harmonic(body_id: &str) -> f64 {
    match body_id.trim().to_ascii_lowercase().as_str() {
        "earth" => 1.082_626_68e-3,
        "mars" => 1.960_45e-3,
        "jupiter" => 1.469_643e-2,
        "saturn" => 1.629_071e-2,
        "uranus" => 3.510_68e-3,
        "neptune" => 3.408_43e-3,
        "venus" => 4.458e-6,
        "mercury" => 5.03e-5,
        "moon" => 2.032_6e-4,
        "io" => 1.845_9e-3,
        "europa" => 4.355e-4,
        "ganymede" => 1.275e-4,
        "callisto" => 3.27e-5,
        "titan" => 3.309e-5,
        "enceladus" => 5.435e-3,
        "ceres" => 1.18e-2,
        "vesta" => 3.18e-2,
        _ => 0.0,
    }
}

/// Computes exact Brouwer-Kozai secular `J_2` nodal precession (`dOmega/dt`, deg/day)
/// and apsidal precession (`domega/dt`, deg/day) for a circular orbit of radius `r_km`
/// around a body of equatorial radius `radius_km`, gravitational parameter `gm_km3_s2`,
/// oblateness harmonic `j2`, and inclination `inc_deg`.
pub fn j2_secular_precession_deg_per_day(
    r_km: f64,
    radius_km: f64,
    gm_km3_s2: f64,
    j2: f64,
    inc_deg: f64,
) -> (f64, f64) {
    if r_km <= radius_km * 0.5 || gm_km3_s2 <= 0.0 || j2.abs() <= 1e-12 {
        return (0.0, 0.0);
    }
    let n_rad_s = (gm_km3_s2 / (r_km * r_km * r_km)).sqrt();
    let re_over_r_sq = (radius_km / r_km).powi(2);
    let factor_rad_s = n_rad_s * j2 * re_over_r_sq;
    let cos_i = inc_deg.to_radians().cos();
    let rad_s_to_deg_day = (180.0 / PI) * 86_400.0;
    let nodal_deg_day = -1.5 * factor_rad_s * cos_i * rad_s_to_deg_day;
    let apsidal_deg_day = 0.75 * factor_rad_s * (5.0 * cos_i * cos_i - 1.0) * rad_s_to_deg_day;
    (nodal_deg_day, apsidal_deg_day)
}

/// Solves for the exact Sun-Synchronous Orbit (SSO) inclination in degrees where
/// `dOmega/dt == +2*pi / T_helio`. Returns `None` if `J_2` is too weak to achieve SSO at `r_km`.
pub fn sun_synchronous_inclination_deg(
    r_km: f64,
    radius_km: f64,
    gm_km3_s2: f64,
    j2: f64,
    helio_period_days: f64,
) -> Option<f64> {
    if r_km <= radius_km || gm_km3_s2 <= 0.0 || j2 <= 1e-9 || helio_period_days <= 1.0 {
        return None;
    }
    let n_rad_s = (gm_km3_s2 / (r_km * r_km * r_km)).sqrt();
    let denom = 1.5 * n_rad_s * j2 * (radius_km / r_km).powi(2);
    if denom <= 1e-15 {
        return None;
    }
    let omega_sun_rad_s = TAU / (helio_period_days * 86_400.0);
    let cos_i = -omega_sun_rad_s / denom;
    if (-1.0..=1.0).contains(&cos_i) {
        Some(cos_i.acos().to_degrees())
    } else {
        None
    }
}

/// Exact worst-case (`beta = 0 deg`) cylindrical umbra eclipse fraction `arcsin(R_body / r_orbit) / pi`.
pub fn cylindrical_eclipse_fraction(radius_km: f64, orbit_radius_km: f64) -> f64 {
    if orbit_radius_km <= radius_km || radius_km <= 0.0 {
        return 0.5;
    }
    (radius_km / orbit_radius_km).clamp(0.0, 1.0).asin() / PI
}

/// Estimates annual Total Ionizing Dose (`krad(Si)/yr`) behind `shield_mm_al` spherical aluminum
/// shielding combining trapped magnetospheric belts, bremsstrahlung, SEP, and galactic cosmic rays.
pub fn estimate_orbit_tid_krad_per_yr(
    body_id: &str,
    helio_r_au: f64,
    orbit_radii: f64,
    shield_mm_al: f64,
) -> (f64, &'static str) {
    let t_mm = shield_mm_al.clamp(0.5, 40.0);
    let r_au = helio_r_au.max(0.25);
    let r_mult = orbit_radii.max(1.02);

    // Reference unshielded components calibrated to NASA/JPL 100-mil (2.54 mm) Al benchmarks
    let (trap_e0, brem0) = match body_id.trim().to_ascii_lowercase().as_str() {
        "io" => (6_200.0, 420.0),
        "jupiter" => {
            let belt_factor = (2.0 / r_mult).clamp(0.35, 1.6);
            (2_200.0 * belt_factor, 180.0 * belt_factor)
        }
        "europa" => (1_850.0, 145.0),
        "ganymede" => (310.0, 26.0),
        "callisto" => (26.0, 3.0),
        "earth" => {
            if r_mult <= 1.25 {
                (22.0, 1.8)
            } else if r_mult <= 3.8 {
                (520.0, 45.0)
            } else {
                (110.0, 12.0)
            }
        }
        "saturn" => (85.0 * (1.8 / r_mult).clamp(0.3, 1.4), 7.5),
        "enceladus" => (36.0, 3.2),
        "titan" => (6.0, 0.8),
        "uranus" => (95.0, 8.5),
        "neptune" => (58.0, 5.2),
        _ => (0.0, 0.0),
    };

    let sep0 = 18.0 / r_au.powf(1.35);
    let gcr0 = 4.2;

    // Exponential shielding attenuation: trapped electrons (lambda ~ 1.9 mm Al),
    // bremsstrahlung X-rays (lambda ~ 9.5 mm Al), SEP protons (lambda ~ 3.2 mm Al), GCR (lambda ~ 22 mm Al).
    let dose_trap = trap_e0 * (-t_mm / 1.9).exp();
    let dose_brem = brem0 * (-t_mm / 9.5).exp();
    let dose_sep = sep0 * (-t_mm / 3.2).exp();
    let dose_gcr = gcr0 * (-t_mm / 22.0).exp();
    let tid = (dose_trap + dose_brem + dose_sep + dose_gcr).max(0.1);

    let hardness = if tid < 15.0 {
        "Standard COTS / Rad-Tolerant (<15 krad/yr)"
    } else if tid < 100.0 {
        "Rad-Hard Avionics (15-100 krad/yr)"
    } else if tid < 300.0 {
        "Spot-Shielded Deep-Space (100-300 krad/yr)"
    } else {
        "Ti/Ta Vault-Shielded Juno/Clipper Class (>300 krad/yr)"
    };
    (tid, hardness)
}

/// Planetary science-orbit environment row: Keplerian period, Hill stability, Brouwer-Kozai J2
/// precession, Sun-Synchronous feasibility, worst-case cylindrical eclipse, and TID radiation dose.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrbitEnvironmentRow {
    pub target_id: String,
    pub target_name: String,
    pub category: String,
    pub radius_km: f64,
    pub orbit_altitude_km: f64,
    pub orbit_radius_km: f64,
    pub circular_vel_km_s: f64,
    pub orbit_period_min: f64,
    pub hill_radius_km: f64,
    pub orbit_hill_ratio: f64,
    pub hill_stable: bool,
    pub j2_harmonic: f64,
    pub nodal_precession_deg_day: f64,
    pub apsidal_precession_deg_day: f64,
    pub sso_inclination_deg: Option<f64>,
    pub max_eclipse_fraction: f64,
    pub max_eclipse_min: f64,
    pub battery_wh_per_100w: f64,
    pub tid_krad_per_yr: f64,
    pub radiation_class: String,
}

/// Structured planetary orbit perturbation, eclipse, and radiation environment audit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrbitEnvironmentAudit {
    pub altitude_radii: f64,
    pub inclination_deg: f64,
    pub shield_mm_al: f64,
    pub rows: Vec<OrbitEnvironmentRow>,
}

/// Computes circular science-orbit mechanics, Brouwer-Kozai `J_2` nodal/apsidal precession,
/// Sun-Synchronous Orbit (SSO) feasibility, cylindrical umbra eclipse duty cycle, Hill-sphere
/// stability, and shielded Total Ionizing Dose (`krad(Si)/yr`) across Solar System targets.
pub fn compute_orbit_environment_audit(
    catalog: &[CelestialBody],
    target_id: Option<&str>,
    altitude_radii: f64,
    inclination_deg: f64,
    shield_mm_al: f64,
) -> OrbitEnvironmentAudit {
    let alt_r = altitude_radii.clamp(0.05, 5.0);
    let inc = inclination_deg.clamp(0.0, 180.0);
    let shield = shield_mm_al.clamp(0.5, 40.0);
    let filter_key = target_id.map(|s| s.trim().to_ascii_lowercase());

    let mut rows = Vec::new();
    for body in catalog {
        if let Some(ref key) = filter_key {
            if body.id != *key {
                continue;
            }
        } else if matches!(
            body.category,
            BodyCategory::Star
                | BodyCategory::Exoplanet
                | BodyCategory::Nebula
                | BodyCategory::LagrangePoint
        ) {
            continue;
        }
        if body.distance_ly > 0.0 || body.radius_km <= 1.0 || body.mass_10e24_kg <= 0.0 {
            continue;
        }

        let gm = body.gm_km3_s2();
        let r_body = body.radius_km.max(1.0);
        let alt_km = r_body * alt_r;
        let r_orbit = r_body + alt_km;
        let v_circ = (gm / r_orbit).sqrt();
        let period_min = TAU * (r_orbit.powi(3) / gm).sqrt() / 60.0;

        let parent_body = body
            .parent_id
            .as_deref()
            .and_then(|pid| catalog.iter().find(|b| b.id == pid));
        let (helio_r_au, helio_period_days, hill_radius_km) = if let Some(parent) = parent_body {
            let a_moon_km = (body.semi_major_axis_au * AU_KM).max(r_orbit * 2.0);
            let mu_parent = parent.gm_km3_s2().max(1.0);
            let r_hill =
                a_moon_km * (1.0 - body.eccentricity.clamp(0.0, 0.95)) * (gm / (3.0 * mu_parent)).cbrt();
            (
                parent.semi_major_axis_au.max(0.2),
                parent.orbital_period_days.max(30.0),
                r_hill,
            )
        } else {
            let a_km = (body.semi_major_axis_au * AU_KM).max(AU_KM * 0.2);
            let r_hill =
                a_km * (1.0 - body.eccentricity.clamp(0.0, 0.95)) * (gm / (3.0 * GM_SUN_KM3_S2)).cbrt();
            let t_days = if body.orbital_period_days > 1.0 {
                body.orbital_period_days
            } else {
                365.25636 * body.semi_major_axis_au.max(0.2).powf(1.5)
            };
            (body.semi_major_axis_au.max(0.2), t_days, r_hill)
        };

        let orbit_hill_ratio = r_orbit / hill_radius_km.max(1.0);
        let hill_stable = orbit_hill_ratio < 0.50;

        let j2 = body_j2_harmonic(&body.id);
        let (nodal_deg_day, apsidal_deg_day) =
            j2_secular_precession_deg_per_day(r_orbit, r_body, gm, j2, inc);
        let sso_inclination_deg =
            sun_synchronous_inclination_deg(r_orbit, r_body, gm, j2, helio_period_days);

        let max_eclipse_fraction = cylindrical_eclipse_fraction(r_body, r_orbit);
        let max_eclipse_min = max_eclipse_fraction * period_min;
        // Battery capacity per 100 W bus load at 85% discharge efficiency and 40% depth-of-discharge
        let battery_wh_per_100w = 100.0 * (max_eclipse_min / 60.0) / (0.85 * 0.40);

        let (tid_krad_per_yr, rad_class) =
            estimate_orbit_tid_krad_per_yr(&body.id, helio_r_au, 1.0 + alt_r, shield);

        rows.push(OrbitEnvironmentRow {
            target_id: body.id.clone(),
            target_name: body.name.clone(),
            category: format!("{:?}", body.category),
            radius_km: r_body,
            orbit_altitude_km: alt_km,
            orbit_radius_km: r_orbit,
            circular_vel_km_s: v_circ,
            orbit_period_min: period_min,
            hill_radius_km,
            orbit_hill_ratio,
            hill_stable,
            j2_harmonic: j2,
            nodal_precession_deg_day: nodal_deg_day,
            apsidal_precession_deg_day: apsidal_deg_day,
            sso_inclination_deg,
            max_eclipse_fraction,
            max_eclipse_min,
            battery_wh_per_100w,
            tid_krad_per_yr,
            radiation_class: rad_class.to_string(),
        });
    }

    OrbitEnvironmentAudit {
        altitude_radii: alt_r,
        inclination_deg: inc,
        shield_mm_al: shield,
        rows,
    }
}

impl OrbitEnvironmentAudit {
    pub fn to_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize orbit environment audit JSON: {e}"))
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "target_id,target_name,category,radius_km,orbit_altitude_km,orbit_radius_km,circular_vel_km_s,orbit_period_min,hill_radius_km,orbit_hill_ratio,hill_stable,j2_harmonic,nodal_precession_deg_day,apsidal_precession_deg_day,sso_inclination_deg,max_eclipse_fraction,max_eclipse_min,battery_wh_per_100w,tid_krad_per_yr,radiation_class\n",
        );
        for r in &self.rows {
            let sso_str = r
                .sso_inclination_deg
                .map_or_else(String::new, |v| format!("{v:.3}"));
            out.push_str(&format!(
                "{},\"{}\",{},{:.2},{:.2},{:.2},{:.4},{:.2},{:.1},{:.6},{},{:.8},{:.5},{:.5},{},{:.5},{:.2},{:.2},{:.3},\"{}\"\n",
                r.target_id,
                r.target_name.replace('"', "\"\""),
                r.category,
                r.radius_km,
                r.orbit_altitude_km,
                r.orbit_radius_km,
                r.circular_vel_km_s,
                r.orbit_period_min,
                r.hill_radius_km,
                r.orbit_hill_ratio,
                r.hill_stable,
                r.j2_harmonic,
                r.nodal_precession_deg_day,
                r.apsidal_precession_deg_day,
                sso_str,
                r.max_eclipse_fraction,
                r.max_eclipse_min,
                r.battery_wh_per_100w,
                r.tid_krad_per_yr,
                r.radiation_class,
            ));
        }
        out
    }

    pub fn format_table(&self) -> String {
        let mut out = format!(
            "HelioProbe Planetary Orbit J2, SSO, Eclipse & Radiation Audit | alt={:.2} R | inc={:.1} deg | shield={:.2} mm Al\n\
             {:<16} {:>8} {:>7} {:>8} {:>7} {:>8} {:>9} {:<32}\n\
             {}\n",
            self.altitude_radii,
            self.inclination_deg,
            self.shield_mm_al,
            "Target",
            "T(min)",
            "v_c",
            "SSO(deg)",
            "Ecl(%)",
            "r/R_Hill",
            "TID/yr",
            "Radiation Class",
            "-".repeat(106)
        );
        for r in &self.rows {
            let sso = r
                .sso_inclination_deg
                .map_or_else(|| "     N/A".to_string(), |v| format!("{v:>8.2}"));
            out.push_str(&format!(
                "{:<16} {:>8.1} {:>7.2} {} {:>6.1}% {:>8.4} {:>9.1} {:<32}\n",
                r.target_name.chars().take(16).collect::<String>(),
                r.orbit_period_min,
                r.circular_vel_km_s,
                sso,
                r.max_eclipse_fraction * 100.0,
                r.orbit_hill_ratio,
                r.tid_krad_per_yr,
                r.radiation_class.chars().take(32).collect::<String>(),
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::bootstrap_catalog;

    #[test]
    fn multi_target_budget_includes_l2_and_planetary_hohmann_with_assist_savings() {
        let catalog = bootstrap_catalog();
        let report = compute_multi_target_transfer_budget(&[], &catalog);
        assert_eq!(report.rows.len(), DEFAULT_MISSION_BUDGET_TARGETS.len());
        assert!((report.l2_distance_km - 1_501_154.0).abs() < 15_000.0);

        let l2 = report
            .rows
            .iter()
            .find(|r| r.target_id == "sun_earth_l2")
            .expect("sun_earth_l2 row");
        assert_eq!(l2.regime, "Sun-Earth L2 Halo");
        assert!(l2.transfer_dv_km_s > 2.5 && l2.transfer_dv_km_s < 4.5);
        assert!(l2.time_of_flight_days < 120.0);

        let saturn = report
            .rows
            .iter()
            .find(|r| r.target_id == "saturn")
            .expect("saturn row");
        assert!(saturn.dv_saved_km_s > 0.5);
        assert_eq!(saturn.best_assist_body.as_deref(), Some("Jupiter"));

        let csv = report.to_csv();
        assert!(csv.starts_with("target_id,target_name,category,regime,"));
        assert_eq!(csv.lines().count(), DEFAULT_MISSION_BUDGET_TARGETS.len() + 1);

        let json_str = report.to_json_pretty().expect("serialize budget JSON");
        let parsed: MissionTransferBudgetReport =
            serde_json::from_str(&json_str).expect("deserialize budget JSON");
        assert_eq!(parsed.rows.len(), report.rows.len());
    }

    #[test]
    fn tsiolkovsky_mass_budget_and_porkchop_exports_are_physically_exact() {
        let saturn_dv = 11.52;
        let chem = compute_tsiolkovsky_mass_budget(saturn_dv, PropulsionBus::ChemicalCentaur);
        let ion = compute_tsiolkovsky_mass_budget(saturn_dv, PropulsionBus::SolarElectricIon);
        let rtg = compute_tsiolkovsky_mass_budget(saturn_dv, PropulsionBus::RtgNuclearElectric);
        let fusion = compute_tsiolkovsky_mass_budget(saturn_dv, PropulsionBus::LaserSailFusion);

        let expected_chem_prop =
            1.0 - (-saturn_dv / (450.0 * STANDARD_GRAVITY_KM_S2)).exp();
        assert!((chem.propellant_mass_fraction - expected_chem_prop).abs() < 1e-12);
        assert_eq!(chem.payload_mass_fraction, 0.0);
        assert!(chem.feasibility.contains("Multi-Stage"));

        assert!(ion.propellant_mass_fraction < chem.propellant_mass_fraction);
        assert!(rtg.propellant_mass_fraction < ion.propellant_mass_fraction);
        assert!(fusion.propellant_mass_fraction < rtg.propellant_mass_fraction);
        assert!(ion.payload_mass_fraction > 0.50);
        assert_eq!(ion.feasibility, "Single-Stage Nominal");

        let catalog = bootstrap_catalog();
        let mars = catalog.iter().find(|b| b.id == "mars").expect("mars");
        let grid = compute_porkchop_grid(mars, &catalog, 9814.5, 10, 8);
        let csv = grid.to_csv("mars");
        assert_eq!(csv.lines().count(), 81);
        assert!(csv.contains("dep_offset_days,tof_days,dv_km_s,c3_km2_s2,is_optimum"));
        let json = grid.to_json_pretty("mars").expect("porkchop JSON");
        let val: serde_json::Value = serde_json::from_str(&json).expect("parse porkchop JSON");
        assert_eq!(val["cells"].as_array().map(|a| a.len()), Some(80));
    }

    #[test]
    fn dsn_link_budget_audit_verifies_fspl_scaling_owlt_and_solar_rtg_crossover() {
        // Exact Friis FSPL doubling law: doubling distance adds 20*log10(2) = +6.0206 dB
        let fspl_1au = friis_fspl_db(149_597_870_700.0, 8.42e9);
        let fspl_2au = friis_fspl_db(2.0 * 149_597_870_700.0, 8.42e9);
        assert!(
            ((fspl_2au - fspl_1au) - 20.0 * 2.0_f64.log10()).abs() < 1e-9,
            "FSPL doubling must add +6.0206 dB"
        );

        let catalog = bootstrap_catalog();
        let audit = compute_dsn_link_power_audit(&catalog, None, 3.0, 25.0, DsnAntennaKind::Dsn70m);
        assert!(audit.rows.len() >= 20, "expected >= 20 Solar System targets");

        let mars = audit
            .rows
            .iter()
            .find(|r| r.target_id == "mars")
            .expect("mars row");
        let saturn = audit
            .rows
            .iter()
            .find(|r| r.target_id == "saturn")
            .expect("saturn row");
        // Mars is solar-powered; Saturn requires MMRTG and has lower downlink rate & longer OWLT
        assert_eq!(mars.power_recommendation, "Solar Array");
        assert_eq!(saturn.power_recommendation, "MMRTG / Pu-238 RTG");
        assert!(mars.x_band_max_kbps > saturn.x_band_max_kbps * 100.0);
        assert!(saturn.owlt_min_s > mars.owlt_min_s * 10.0);
        assert!(mars.ka_band_max_kbps > mars.x_band_max_kbps);

        let csv = audit.to_csv();
        assert_eq!(csv.lines().count(), audit.rows.len() + 1);
        assert!(csv.contains("fspl_x_min_db,fspl_ka_min_db"));
        let json = audit.to_json_pretty().expect("serialize DSN link JSON");
        let parsed: DsnLinkPowerAudit =
            serde_json::from_str(&json).expect("deserialize DSN link JSON");
        assert_eq!(parsed.rows.len(), audit.rows.len());
    }

    #[test]
    fn mission_trade_thermal_audit_verifies_stefan_boltzmann_edelbaum_bielliptic_and_oberth() {
        // Exact Stefan-Boltzmann blackbody sphere (alpha=1, eps=1) at 1 AU (1361 W/m^2) = 278.3214 K
        let t_1au_bb = stefan_boltzmann_sphere_temp_k(1361.0, 1.0, 1.0);
        assert!(
            (t_1au_bb - 278.3214).abs() < 1e-3,
            "1 AU blackbody sphere equilibrium should be ~278.3214 K, got {t_1au_bb}"
        );
        // Exact Edelbaum coplanar (di=0) delta-v equals |v1 - v2|
        let edel_coplanar = edelbaum_low_thrust_dv_km_s(1.0, 4.0, 0.0);
        let v1 = (1.327_124_400_18e11_f64 / 149_597_870.7).sqrt();
        let v2 = v1 / 2.0;
        assert!(
            (edel_coplanar - (v1 - v2)).abs() < 1e-9,
            "coplanar Edelbaum dV should equal |v1 - v2|, got {edel_coplanar}"
        );

        let catalog = bootstrap_catalog();
        // Large intermediate apoapsis (10x) reveals Hoelker-Silber bi-elliptic advantage at outer-system targets
        let audit = compute_mission_trade_thermal_audit(&catalog, None, 0.30, 0.80, 10.0);
        assert!(audit.rows.len() >= 20);

        let mars = audit
            .rows
            .iter()
            .find(|r| r.target_id == "mars")
            .expect("mars trade row");
        let jupiter = audit
            .rows
            .iter()
            .find(|r| r.target_id == "jupiter")
            .expect("jupiter trade row");
        let pluto = audit
            .rows
            .iter()
            .find(|r| r.target_id == "pluto")
            .expect("pluto trade row");

        // Mars: Hohmann beats Bi-Elliptic; Pluto (r_2/r_1 ~= 39.5 >> 15.58): Bi-Elliptic beats Hohmann
        assert!(!mars.bielliptic_beats_hohmann);
        assert!(
            pluto.bielliptic_beats_hohmann,
            "Pluto (a=39.5 AU) must satisfy Hoelker-Silber bi-elliptic advantage"
        );
        // Deep gravity well (Jupiter) yields substantial positive Oberth capture savings (> 1 km/s, >35% cut, > Mars)
        assert!(
            jupiter.oberth_dv_savings_km_s > 1.0
                && jupiter.oberth_cap_low_km_s < jupiter.oberth_cap_high_km_s * 0.70,
            "Jupiter Oberth capture savings should exceed 1.0 km/s and cut burn by >30%, got {:.3} (low={:.3}, high={:.3})",
            jupiter.oberth_dv_savings_km_s,
            jupiter.oberth_cap_low_km_s,
            jupiter.oberth_cap_high_km_s
        );
        assert!(jupiter.oberth_dv_savings_km_s > mars.oberth_dv_savings_km_s);
        assert!(mars.eq_sphere_temp_k > jupiter.eq_sphere_temp_k);
        assert!(jupiter.eq_sphere_temp_k > pluto.eq_sphere_temp_k);

        let csv = audit.to_csv();
        assert_eq!(csv.lines().count(), audit.rows.len() + 1);
        assert!(csv.contains("dv_hohmann_km_s,dv_bielliptic_km_s,bielliptic_beats_hohmann,dv_edelbaum_km_s"));
        let json = audit.to_json_pretty().expect("serialize trade JSON");
        let parsed: MissionTradeThermalAudit =
            serde_json::from_str(&json).expect("deserialize trade JSON");
        assert_eq!(parsed.rows.len(), audit.rows.len());
    }

    #[test]
    fn orbit_environment_audit_verifies_earth_sso_eclipse_hill_and_radiation_belts() {
        // Exact Earth 600 km circular Sun-Synchronous Orbit inclination (~97.79 deg)
        let sso_earth_600 = sun_synchronous_inclination_deg(
            6378.137 + 600.0,
            6378.137,
            398_600.4418,
            body_j2_harmonic("earth"),
            365.25636,
        )
        .expect("Earth 600 km SSO must exist");
        assert!(
            (sso_earth_600 - 97.787).abs() < 0.05,
            "Earth 600 km SSO inclination should be ~97.79 deg, got {sso_earth_600:.4}"
        );
        // Critical inclination 63.435 deg yields zero apsidal precession
        let (_, apsidal_crit) = j2_secular_precession_deg_per_day(
            7000.0,
            6378.137,
            398_600.4418,
            body_j2_harmonic("earth"),
            (1.0_f64 / 5.0).sqrt().acos().to_degrees(),
        );
        assert!(
            apsidal_crit.abs() < 1e-10,
            "Apsidal rate must vanish at critical inclination, got {apsidal_crit}"
        );
        // Exact beta=0 cylindrical eclipse at r = 2 R is arcsin(0.5)/pi = 1/6
        let f_ecl_2r = cylindrical_eclipse_fraction(1000.0, 2000.0);
        assert!((f_ecl_2r - (1.0 / 6.0)).abs() < 1e-12);

        let catalog = bootstrap_catalog();
        let audit = compute_orbit_environment_audit(&catalog, None, 0.35, 90.0, 2.54);
        assert!(audit.rows.len() >= 18, "expected >= 18 Solar System bodies");

        let mars = audit
            .rows
            .iter()
            .find(|r| r.target_id == "mars")
            .expect("mars orbit row");
        let europa = audit
            .rows
            .iter()
            .find(|r| r.target_id == "europa")
            .expect("europa orbit row");
        let venus = audit
            .rows
            .iter()
            .find(|r| r.target_id == "venus")
            .expect("venus orbit row");

        assert!(mars.sso_inclination_deg.is_some(), "Mars must support SSO");
        assert!(venus.sso_inclination_deg.is_none(), "Venus J2 is too small for SSO");
        assert!(mars.hill_stable && europa.hill_stable);
        assert!(
            europa.tid_krad_per_yr > 300.0 && europa.radiation_class.contains("Vault"),
            "Europa must require vault shielding (>300 krad/yr), got {:.1} ({})",
            europa.tid_krad_per_yr,
            europa.radiation_class
        );
        assert!(
            mars.tid_krad_per_yr < 20.0 && mars.tid_krad_per_yr < europa.tid_krad_per_yr * 0.05,
            "Mars TID should be far below Europa belt dose"
        );
        // Increasing Al shielding reduces TID strictly
        let (tid_thin, _) = estimate_orbit_tid_krad_per_yr("europa", 5.2, 1.35, 2.0);
        let (tid_thick, _) = estimate_orbit_tid_krad_per_yr("europa", 5.2, 1.35, 10.0);
        assert!(tid_thick < tid_thin * 0.4);

        let csv = audit.to_csv();
        assert_eq!(csv.lines().count(), audit.rows.len() + 1);
        assert!(csv.contains("j2_harmonic,nodal_precession_deg_day,apsidal_precession_deg_day,sso_inclination_deg"));
        let json = audit.to_json_pretty().expect("serialize orbit env JSON");
        let parsed: OrbitEnvironmentAudit =
            serde_json::from_str(&json).expect("deserialize orbit env JSON");
        assert_eq!(parsed.rows.len(), audit.rows.len());
    }
}
