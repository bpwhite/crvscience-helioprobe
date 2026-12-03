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

//! Planetary Surface Landers, Ocean-World Cryobots, Galileo-Class Atmospheric Entry / Crash Probes,
//! & Earth Sample-Return Capsules (`src/surface_ops.rs`):
//! - Aero-Shell / Sky-Crane Surface Landers (3-axis seismometry, core drill mineralogy, heat-flow) for solid worlds.
//! - Pu-238 GPHS Copper-Dome Thermal Melt Cryobots with Ice-Sheath Acoustic/RF Relay Pucks for 12 icy ocean worlds.
//! - Galileo / Cassini / Deep-Space-2 Atmospheric Entry & Kinetic Crash-Landing Probes descending from orbit to crush-depth or impact!
//! - Earth Sample-Return Capsules (`SRC`) launching back from target orbit to Earth splashdown & cleanroom curation.

use crate::catalog::{BodyCategory, CelestialBody};
use crate::physics::{
    body_scene_position, body_scene_position_with_offsets, probe_orbit_radius_scene,
    visual_body_radius_scene, Vec3d,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SurfaceUnitKind {
    AeroShellLander,
    OceanCryobot,
    AtmosphericEntryProbe,
}

impl SurfaceUnitKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::AeroShellLander => "Aero-Shell / Sky-Crane Surface Lander",
            Self::OceanCryobot => "GPHS-Pu238 Thermal Melt Ocean Cryobot",
            Self::AtmosphericEntryProbe => "Galileo-Class Atmospheric Entry / Crash Probe",
        }
    }
}

fn default_descent_done() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurfaceDeployment {
    pub body_id: String,
    pub body_name: String,
    pub kind: SurfaceUnitKind,
    pub telemetry_headline: String,
    pub telemetry_report: String,
    pub relay_pucks_deployed: u32,
    pub ice_melt_depth_km: f64,
    #[serde(default)]
    pub active_experiment_done: bool,
    #[serde(default = "default_descent_done")]
    pub descent_progress: f64,
}

impl SurfaceDeployment {
    /// Advances powered orbital-to-surface descent (`0.0..=1.0` over ~4.0 s).
    /// Returns `true` on the frame of surface touchdown.
    pub fn step(&mut self, dt_sec: f64) -> bool {
        if self.descent_progress >= 1.0 {
            return false;
        }
        self.descent_progress = (self.descent_progress + dt_sec / 4.0).min(1.0);
        self.descent_progress >= 1.0
    }
}

pub const ICY_CRYOBOT_WORLDS: [&str; 12] = [
    "europa",
    "enceladus",
    "titan",
    "ganymede",
    "callisto",
    "triton",
    "ceres",
    "pluto",
    "charon",
    "haumea",
    "makemake",
    "eris",
];

pub const ATMOSPHERE_WORLDS: [&str; 14] = [
    "venus",
    "earth",
    "mars",
    "jupiter",
    "saturn",
    "uranus",
    "neptune",
    "titan",
    "triton",
    "proxima_b",
    "trappist_1e",
    "cancri_55e",
    "k2_18b",
    "kepler_186f",
];

pub fn supports_surface_lander(body: &CelestialBody) -> bool {
    match body.category {
        BodyCategory::Star | BodyCategory::Nebula | BodyCategory::LagrangePoint => false,
        BodyCategory::Planet | BodyCategory::Exoplanet => body.radius_km < 18_000.0,
        BodyCategory::DwarfPlanet
        | BodyCategory::Moon
        | BodyCategory::Asteroid
        | BodyCategory::Comet => true,
    }
}

pub fn supports_ocean_cryobot(body: &CelestialBody) -> bool {
    ICY_CRYOBOT_WORLDS.contains(&body.id.as_str())
}

pub fn supports_atmospheric_or_crash_probe(body: &CelestialBody) -> bool {
    !matches!(
        body.category,
        BodyCategory::Star | BodyCategory::Nebula | BodyCategory::LagrangePoint
    ) && body.id != "earth"
}

pub fn has_substantial_atmosphere(body: &CelestialBody) -> bool {
    ATMOSPHERE_WORLDS.contains(&body.id.as_str()) || body.radius_km >= 18_000.0
}

pub fn generate_lander_deployment(body: &CelestialBody) -> SurfaceDeployment {
    let (headline, report) = match body.id.as_str() {
        "mars" => (
            "Sky-Crane Touchdown & Broadband Seismometer Locked",
            "Recorded marsquake P/S-wave arrivals constraining liquid Fe-S-O core radius (~1,660 km) and drilled regolith perchlorate/clay cores.",
        ),
        "titan" => (
            "Parachute Descent Through Orange Tholin Haze (1.45 Bar N2)",
            "Touchdown on cryogenic water-ice cobbles beside liquid methane-ethane drainage channels at -179 °C.",
        ),
        "venus" => (
            "Titanium Pressure-Vessel Touchdown at 92 Bars & 464 °C",
            "High-pressure X-ray fluorescence confirmed basaltic plain composition beneath supercritical CO2 winds.",
        ),
        "bennu" | "apophis" | "psyche" | "vesta" => (
            "Micro-Gravity Harpoon / Thruster-Hold Regolith Contact",
            "Measured ultra-low surface cohesion, thermal inertia, and unweathered chondritic/metallic grain mineralogy.",
        ),
        _ if body.category == BodyCategory::Comet => (
            "Philae-Class Anchor Harpoon & Ice-Screw Comet Touchdown",
            "Anchored into ultra-dark porous cometary dust/ice mantle; sampled sublimating H2O/CO2 jets, glycine-bearing organics, and CONSERT radar interior echoes.",
        ),
        _ => (
            "Autonomous Soft Touchdown & Surface Seismometry Active",
            "Deployed 3-axis broadband seismometer, thermal heat-flow probe, and laser-induced breakdown spectrometer across local regolith.",
        ),
    };

    SurfaceDeployment {
        body_id: body.id.clone(),
        body_name: body.name.clone(),
        kind: SurfaceUnitKind::AeroShellLander,
        telemetry_headline: headline.into(),
        telemetry_report: report.into(),
        relay_pucks_deployed: 1,
        ice_melt_depth_km: 0.0,
        active_experiment_done: false,
        descent_progress: 0.0,
    }
}

pub fn generate_cryobot_deployment(
    body: &CelestialBody,
    deep_vent_upgrade: bool,
) -> SurfaceDeployment {
    let depth_km = match body.id.as_str() {
        "enceladus" => if deep_vent_upgrade { 8.5 } else { 4.2 },
        "europa" => if deep_vent_upgrade { 18.4 } else { 9.5 },
        "titan" => if deep_vent_upgrade { 40.0 } else { 19.0 },
        "ganymede" | "callisto" => if deep_vent_upgrade { 34.0 } else { 15.0 },
        _ => if deep_vent_upgrade { 16.0 } else { 7.5 },
    };
    let pucks = ((depth_km / 2.5_f64).ceil() as u32).max(3);
    let mode_tag = if deep_vent_upgrade {
        "Deep-Ocean Hydrothermal Interface Reached"
    } else {
        "Sub-Ice Brine & Clathrate Melt-Channel Active"
    };

    SurfaceDeployment {
        body_id: body.id.clone(),
        body_name: body.name.clone(),
        kind: SurfaceUnitKind::OceanCryobot,
        telemetry_headline: format!(
            "{} ({:.1} km Melt Depth • {} Relay Pucks)",
            mode_tag, depth_km, pucks
        ),
        telemetry_report: format!(
            "Hemispherical copper-alloy GPHS-Pu238 thermal nose cone descended {:.1} km below {}'s refreezing ice/clathrate crust without Leidenfrost vapor lock, linking data to orbit via {} wireless acoustic/RF ice-sheath relay pucks.",
            depth_km, body.name, pucks
        ),
        relay_pucks_deployed: pucks,
        ice_melt_depth_km: depth_km,
        active_experiment_done: false,
        descent_progress: 0.0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntryProbePhase {
    HypersonicEntry,
    ParachuteCloudDrift,
    TerminalCrushOrImpact,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtmosphericProbeRun {
    pub id: u64,
    pub body_id: String,
    pub body_name: String,
    pub has_atmosphere: bool,
    pub phase: EntryProbePhase,
    pub progress: f64,
    pub duration_sec: f64,
    pub entry_speed_km_s: f64,
    pub start_alt_km: f64,
    pub current_alt_km: f64,
    pub current_pressure_bar: f64,
    pub current_temp_c: f64,
    pub terminal_pressure_bar: f64,
    pub terminal_temp_c: f64,
    pub terminal_headline: String,
    pub terminal_report: String,
}

impl AtmosphericProbeRun {
    pub fn launch_from_orbit(id: u64, body: &CelestialBody) -> Self {
        let has_atmo = has_substantial_atmosphere(body);
        let (entry_v, start_alt, term_bar, term_temp, headline, report) = match body.id.as_str() {
            "jupiter" => (
                47.2,
                450.0,
                22.4,
                153.0,
                "Galileo-Class Crush-Depth Loss of Signal at 22.4 Bars (+153 °C)",
                "Entered Jupiter at 170,000 km/h (47.2 km/s), deployed main parachute below ammonia cloud tops, and relayed 1387 MHz He/H2 mass-spectrometry & Doppler wind profiles across a 150 km sub-cloud descent before 22.4-bar thermal/pressure destruction.",
            ),
            "saturn" => (
                35.5,
                420.0,
                25.0,
                138.0,
                "Cassini Finale-Class Deep Troposphere Crush at 25.0 Bars (+138 °C)",
                "Sliced through 500 m/s equatorial jet winds (94% H2 / 6% He) from -139 °C upper hazes into ammonium-hydrosulfide & water cloud decks before supercritical pressure crushed the descent hull.",
            ),
            "uranus" | "neptune" => (
                23.6,
                380.0,
                32.0,
                182.0,
                "Ice-Giant Deep Methane/Sulfide Troposphere Crush at 32.0 Bars",
                "Pierced -200 °C cryogenic methane-ice clouds and H2S decks, measuring D/H and noble-gas enrichment before 32-bar pressure loss of signal.",
            ),
            "venus" => (
                11.2,
                180.0,
                92.0,
                464.0,
                "Supercritical CO2 Atmosphere & 92-Bar Basaltic Impact (+464 °C)",
                "Survived sulfuric-acid cloud droplets (45–65 km) and transmitted sub-cloud noble gas & IR radiative flux profiles down to hard impact on 464 °C volcanic plains.",
            ),
            "titan" => (
                6.1,
                220.0,
                1.45,
                -179.0,
                "Tholin Haze Parachute Descent & Cryogenic Cobble Impact (1.45 Bar)",
                "Sampled complex C-H-N organic aerosols during subsonic parachute drift through dense N2-CH4 haze before impact at -179 °C.",
            ),
            "k2_18b" => (
                21.8,
                350.0,
                28.5,
                165.0,
                "Hycean H2-Rich Cloud Plunge & Deep Pressure Termination (28.5 Bar)",
                "Measured CH4, CO2, and water-vapor mixing ratios beneath H2-dominated upper scale heights before deep-envelope loss of signal.",
            ),
            _ if has_atmo => (
                (body.escape_velocity_km_s.max(5.5)),
                160.0,
                4.5,
                body.mean_temp_c + 65.0,
                "Atmospheric Entry Profile & High-Speed Surface Crash Telemetry",
                "Recorded upper-atmosphere density scale height, peak entry g-load, and boundary-layer composition prior to terminal surface impact.",
            ),
            _ => (
                (body.escape_velocity_km_s.max(2.4)),
                120.0,
                0.0,
                body.mean_temp_c + 180.0,
                "Hypervelocity Kinetic Impactor Plunge & Ejecta Plume Flash",
                "Executed targeted orbital de-orbit crash (LCROSS/DS2 class), excavating unweathered subsurface regolith & volatile ice grains for overhead orbital spectroscopy.",
            ),
        };

        Self {
            id,
            body_id: body.id.clone(),
            body_name: body.name.clone(),
            has_atmosphere: has_atmo,
            phase: EntryProbePhase::HypersonicEntry,
            progress: 0.0,
            duration_sec: 6.2,
            entry_speed_km_s: entry_v,
            start_alt_km: start_alt,
            current_alt_km: start_alt,
            current_pressure_bar: if has_atmo { 0.001 } else { 0.0 },
            current_temp_c: body.mean_temp_c,
            terminal_pressure_bar: term_bar,
            terminal_temp_c: term_temp,
            terminal_headline: headline.into(),
            terminal_report: report.into(),
        }
    }

    /// Advances atmospheric descent or kinetic impact plunge; returns `true` on the frame of crush-depth / crash termination!
    pub fn step(&mut self, dt_sec: f64, transit_warp: f64) -> bool {
        if self.phase == EntryProbePhase::TerminalCrushOrImpact {
            return false;
        }
        let rate = transit_warp.clamp(0.4, 3.5) / self.duration_sec.max(1.5);
        self.progress = (self.progress + dt_sec * rate).min(1.0);

        let p = self.progress;
        self.current_alt_km = if self.has_atmosphere {
            self.start_alt_km * (1.0 - p * 1.32)
        } else {
            self.start_alt_km * (1.0 - p)
        };
        if self.has_atmosphere {
            // Exponential barometric increase toward crush depth
            let exp_f = ((p * 4.2).exp() - 1.0) / ((4.2_f64).exp() - 1.0);
            self.current_pressure_bar = (0.001 + self.terminal_pressure_bar * exp_f).max(0.001);
            self.current_temp_c =
                self.current_temp_c * (1.0 - dt_sec * 1.5).max(0.0)
                    + (-130.0 + (self.terminal_temp_c + 130.0) * p.powf(1.4))
                        * (dt_sec * 1.5).min(1.0);
            self.phase = if p < 0.34 {
                EntryProbePhase::HypersonicEntry
            } else {
                EntryProbePhase::ParachuteCloudDrift
            };
        }

        if self.progress >= 1.0 {
            self.current_pressure_bar = self.terminal_pressure_bar;
            self.current_temp_c = self.terminal_temp_c;
            self.phase = EntryProbePhase::TerminalCrushOrImpact;
            return true;
        }
        false
    }

    pub fn scene_position(&self, catalog: &[CelestialBody], days_since_j2000: f64) -> Vec3d {
        self.scene_position_with_offsets(catalog, days_since_j2000, &BTreeMap::new())
    }

    pub fn scene_position_with_offsets(
        &self,
        catalog: &[CelestialBody],
        days_since_j2000: f64,
        comet_offsets: &BTreeMap<String, f64>,
    ) -> Vec3d {
        let Some(body) = catalog.iter().find(|b| b.id == self.body_id) else {
            return Vec3d::default();
        };
        let center = body_scene_position_with_offsets(body, catalog, days_since_j2000, comet_offsets);
        let r_surf = visual_body_radius_scene(body);
        let r_orb = probe_orbit_radius_scene(body);
        let p = self.progress.clamp(0.0, 1.0);
        let r_cur = r_orb + (r_surf * 1.02 - r_orb) * p;
        let spiral_ang = (1.0 - p) * 1.85 + 0.6;
        center.add(Vec3d::new(
            r_cur * spiral_ang.cos(),
            r_cur * 0.28 * (1.0 - p),
            r_cur * spiral_ang.sin(),
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CapsulePhase {
    ReturningToEarth,
    RecoveredAtEarth,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleReturnCapsule {
    pub id: u64,
    pub origin_body_id: String,
    pub origin_body_name: String,
    pub sample_mass_grams: f64,
    pub phase: CapsulePhase,
    pub progress: f64,
    pub duration_sec: f64,
    pub origin_scene_pos: [f64; 3],
}

impl SampleReturnCapsule {
    pub fn launch_to_earth(
        id: u64,
        origin: &CelestialBody,
        catalog: &[CelestialBody],
        days_since_j2000: f64,
    ) -> Self {
        Self::launch_to_earth_with_offsets(id, origin, catalog, days_since_j2000, &BTreeMap::new())
    }

    pub fn launch_to_earth_with_offsets(
        id: u64,
        origin: &CelestialBody,
        catalog: &[CelestialBody],
        days_since_j2000: f64,
        comet_offsets: &BTreeMap<String, f64>,
    ) -> Self {
        let p = body_scene_position_with_offsets(origin, catalog, days_since_j2000, comet_offsets);
        Self {
            id,
            origin_body_id: origin.id.clone(),
            origin_body_name: origin.name.clone(),
            sample_mass_grams: if origin.category == BodyCategory::Asteroid {
                121.6
            } else {
                250.0
            },
            phase: CapsulePhase::ReturningToEarth,
            progress: 0.0,
            duration_sec: 4.8,
            origin_scene_pos: [p.x, p.y, p.z],
        }
    }

    pub fn step(&mut self, dt_sec: f64, transit_warp: f64) -> bool {
        if self.phase == CapsulePhase::ReturningToEarth {
            self.progress += (dt_sec * transit_warp.max(0.4)) / self.duration_sec.max(1.0);
            if self.progress >= 1.0 {
                self.progress = 1.0;
                self.phase = CapsulePhase::RecoveredAtEarth;
                return true;
            }
        }
        false
    }

    pub fn scene_position(&self, catalog: &[CelestialBody], days_since_j2000: f64) -> Vec3d {
        let earth_pos = catalog
            .iter()
            .find(|b| b.id == "earth")
            .map(|e| body_scene_position(e, catalog, days_since_j2000))
            .unwrap_or(Vec3d::new(18.5, 0.0, 0.0));
        if self.phase == CapsulePhase::RecoveredAtEarth {
            return earth_pos;
        }
        let start = Vec3d::new(
            self.origin_scene_pos[0],
            self.origin_scene_pos[1],
            self.origin_scene_pos[2],
        );
        let t = self.progress.clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        let chord = earth_pos.sub(start);
        let dist = chord.length();
        let mut side = chord.cross(Vec3d::new(0.0, 1.0, 0.0)).normalized();
        if side.length() < 0.1 {
            side = Vec3d::new(0.0, 0.0, 1.0);
        }
        let ctrl = start
            .lerp(earth_pos, 0.5)
            .sub(side.scale(dist * 0.22))
            .add(Vec3d::new(0.0, (dist * 0.07).min(6.0), 0.0));
        let u = 1.0 - s;
        start
            .scale(u * u)
            .add(ctrl.scale(2.0 * u * s))
            .add(earth_pos.scale(s * s))
    }
}

/// Analytical Allen-Eggers ballistic atmospheric entry & Sutton-Graves stagnation aerothermal profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntryAerothermalProfile {
    pub body_id: String,
    pub body_name: String,
    pub atmosphere_composition: String,
    pub surface_density_kg_m3: f64,
    pub scale_height_km: f64,
    /// Sutton-Graves convective heating coefficient `k` (`W / (m^2 * (kg/m^3)^0.5 * (m/s)^3 * m^-0.5)`).
    pub sutton_graves_k: f64,
    pub entry_velocity_km_s: f64,
    pub flight_path_angle_deg: f64,
    pub ballistic_coeff_kg_m2: f64,
    pub nose_radius_m: f64,
    /// Peak aerodynamic deceleration in Earth `g` (`g_0 = 9.80665 m/s^2`).
    pub peak_decel_g: f64,
    /// Altitude of peak deceleration above the 1-bar / surface reference datum (km).
    pub peak_decel_altitude_km: f64,
    /// Peak dynamic pressure `q_bar_max` at peak deceleration (kPa).
    pub peak_dynamic_pressure_kpa: f64,
    /// Sutton-Graves stagnation-point peak convective heat flux (`W/cm^2`).
    pub peak_convective_flux_w_cm2: f64,
    /// Integrated Allen-Eggers stagnation convective heat load (`kJ/cm^2`).
    pub integrated_heat_load_kj_cm2: f64,
    /// Empirical TPS (Thermal Protection System) mass fraction estimate (%).
    pub tps_mass_fraction_pct: f64,
    pub corridor_regime: String,
}

/// Multi-world atmospheric entry aerothermal corridor comparison audit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntryAerothermalAudit {
    pub flight_path_angle_deg: f64,
    pub ballistic_coeff_kg_m2: f64,
    pub nose_radius_m: f64,
    pub profiles: Vec<EntryAerothermalProfile>,
}

impl EntryAerothermalAudit {
    pub fn to_csv(&self) -> String {
        let mut csv = String::from(
            "body_id,body_name,composition,rho0_kg_m3,scale_height_km,entry_vel_kms,gamma_deg,beta_kg_m2,nose_radius_m,peak_decel_g,peak_decel_alt_km,peak_q_kpa,peak_qconv_w_cm2,heat_load_kj_cm2,tps_mass_pct,corridor_regime\n",
        );
        for p in &self.profiles {
            let esc_name = p.body_name.replace('"', "\"\"");
            let esc_comp = p.atmosphere_composition.replace('"', "\"\"");
            let esc_reg = p.corridor_regime.replace('"', "\"\"");
            csv.push_str(&format!(
                "{},\"{}\",\"{}\",{:.5},{:.2},{:.3},{:.2},{:.1},{:.3},{:.2},{:.2},{:.2},{:.2},{:.3},{:.2},\"{}\"\n",
                p.body_id,
                esc_name,
                esc_comp,
                p.surface_density_kg_m3,
                p.scale_height_km,
                p.entry_velocity_km_s,
                p.flight_path_angle_deg,
                p.ballistic_coeff_kg_m2,
                p.nose_radius_m,
                p.peak_decel_g,
                p.peak_decel_altitude_km,
                p.peak_dynamic_pressure_kpa,
                p.peak_convective_flux_w_cm2,
                p.integrated_heat_load_kj_cm2,
                p.tps_mass_fraction_pct,
                esc_reg
            ));
        }
        csv
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Reference atmospheric parameters `(composition, rho0_kg_m3, scale_height_km, sutton_graves_k)`
/// grounded in NASA NSSDCA Planetary Fact Sheets & Sutton-Graves (1971) NASA TR R-376.
fn reference_atmosphere_params(body: &CelestialBody) -> Option<(&'static str, f64, f64, f64)> {
    match body.id.as_str() {
        "venus" => Some(("CO2 96.5% / N2 3.5%", 65.0, 15.9, 1.896e-4)),
        "earth" => Some(("N2 78% / O2 21%", 1.217, 8.5, 1.7415e-4)),
        "mars" => Some(("CO2 95.3% / N2 2.7%", 0.020, 11.1, 1.896e-4)),
        "jupiter" => Some(("H2 89.8% / He 10.2%", 0.16, 27.0, 1.356e-4)),
        "saturn" => Some(("H2 96.3% / He 3.25%", 0.19, 59.5, 1.356e-4)),
        "uranus" => Some(("H2 82.5% / He 15.2% / CH4 2.3%", 0.42, 27.7, 1.356e-4)),
        "neptune" => Some(("H2 80% / He 19% / CH4 1.5%", 0.45, 19.7, 1.356e-4)),
        "titan" => Some(("N2 94.2% / CH4 5.6%", 5.30, 21.0, 1.7415e-4)),
        "triton" => Some(("N2 99.9% / CH4 trace", 0.00012, 16.0, 1.7415e-4)),
        "proxima_b" => Some(("N2/CO2 terrestrial envelope", 1.40, 8.0, 1.82e-4)),
        "trappist_1e" => Some(("N2/O2/CO2 terrestrial envelope", 1.15, 9.2, 1.78e-4)),
        "cancri_55e" => Some(("Super-heated SiO/CO/CO2 vapor", 8.50, 14.5, 1.896e-4)),
        "k2_18b" => Some(("H2/He Hycean envelope + H2O/CH4", 0.35, 32.0, 1.356e-4)),
        "kepler_186f" => Some(("CO2/N2 super-Earth envelope", 2.10, 8.8, 1.86e-4)),
        _ if body.radius_km >= 18_000.0 => Some(("H2/He giant envelope", 0.25, 30.0, 1.356e-4)),
        _ => None,
    }
}

/// Compute Allen-Eggers ballistic entry deceleration and Sutton-Graves stagnation-point convective
/// heating for any atmospheric catalog target.
pub fn compute_entry_aerothermal_profile(
    body: &CelestialBody,
    entry_vel_km_s_override: Option<f64>,
    flight_path_angle_deg: f64,
    ballistic_coeff_kg_m2: f64,
    nose_radius_m: f64,
) -> Option<EntryAerothermalProfile> {
    let (comp, rho0, scale_h_km, k_sg) = reference_atmosphere_params(body)?;
    let gamma_deg = flight_path_angle_deg.clamp(-85.0, -1.5);
    let sin_gamma = gamma_deg.abs().to_radians().sin().max(1e-3);
    let beta = ballistic_coeff_kg_m2.clamp(10.0, 5_000.0);
    let r_n = nose_radius_m.clamp(0.05, 10.0);
    let h_m = (scale_h_km * 1_000.0).max(500.0);

    // Default interplanetary atmospheric interface velocity ~ 0.88 * v_escape (direct hyperbolic/elliptic entry)
    let v_entry_km_s = entry_vel_km_s_override
        .unwrap_or_else(|| (body.escape_velocity_km_s * 0.88).max(1.2))
        .clamp(0.5, 80.0);
    let v_e = v_entry_km_s * 1_000.0;

    // Allen-Eggers (1958) peak deceleration: a_max = v_e^2 * sin(|gamma|) / (2 * e * H)
    const G0: f64 = 9.80665;
    let e_const = std::f64::consts::E;
    let peak_decel_m_s2 = (v_e * v_e * sin_gamma) / (2.0 * e_const * h_m);
    let peak_decel_g = peak_decel_m_s2 / G0;

    // Density at peak deceleration: rho_gmax = beta * sin(|gamma|) / H
    let rho_gmax = (beta * sin_gamma) / h_m;
    let peak_decel_altitude_km = if rho0 > rho_gmax {
        scale_h_km * (rho0 / rho_gmax).ln()
    } else {
        0.0
    };

    // Velocity at peak deceleration: v_gmax = v_e * exp(-0.5)
    let v_gmax = v_e * (-0.5_f64).exp();
    let peak_dynamic_pressure_kpa = 0.5 * rho_gmax * v_gmax * v_gmax / 1_000.0;

    // Sutton-Graves peak convective heat flux occurs at v_qmax = v_e * exp(-1/6), rho_qmax = beta*sin(|gamma|)/(3*H)
    let rho_qmax = (beta * sin_gamma) / (3.0 * h_m);
    let v_qmax = v_e * (-1.0_f64 / 6.0).exp();
    let q_conv_w_m2 = k_sg * (rho_qmax / r_n).sqrt() * v_qmax.powi(3);
    let peak_convective_flux_w_cm2 = q_conv_w_m2 / 10_000.0;

    // Integrated Allen-Eggers stagnation convective heat load:
    // Q_total = k_SG * sqrt(pi * H * beta / (r_n * sin|gamma|)) * v_e^2 * 0.5 (approx)
    let q_load_j_m2 =
        0.5 * k_sg * (std::f64::consts::PI * h_m * beta / (r_n * sin_gamma)).sqrt() * v_e * v_e;
    let integrated_heat_load_kj_cm2 = q_load_j_m2 / 1.0e7;

    // Empirical TPS mass fraction correlation (Laub & Venkatapathy 2003): f_TPS ~ 0.091 * (Q [J/cm^2])^0.5157
    let q_j_cm2 = (integrated_heat_load_kj_cm2 * 1_000.0).max(1.0);
    let tps_mass_fraction_pct = (0.091 * q_j_cm2.powf(0.5157)).clamp(2.5, 58.0);

    let corridor_regime = if peak_convective_flux_w_cm2 >= 5_000.0 || peak_decel_g >= 150.0 {
        "Galileo-Class Extreme Ablative (Carbon-Phenolic)"
    } else if peak_convective_flux_w_cm2 >= 400.0 || peak_decel_g >= 40.0 {
        "High-Heat / High-G Ablative (PICA / Avcoat)"
    } else if peak_convective_flux_w_cm2 >= 30.0 || peak_decel_g >= 10.0 {
        "Nominal Planetary Entry Corridor"
    } else {
        "Benign / Low-Density Aerocapture Corridor"
    }
    .to_string();

    Some(EntryAerothermalProfile {
        body_id: body.id.clone(),
        body_name: body.name.clone(),
        atmosphere_composition: comp.to_string(),
        surface_density_kg_m3: rho0,
        scale_height_km: scale_h_km,
        sutton_graves_k: k_sg,
        entry_velocity_km_s: v_entry_km_s,
        flight_path_angle_deg: gamma_deg,
        ballistic_coeff_kg_m2: beta,
        nose_radius_m: r_n,
        peak_decel_g,
        peak_decel_altitude_km,
        peak_dynamic_pressure_kpa,
        peak_convective_flux_w_cm2,
        integrated_heat_load_kj_cm2,
        tps_mass_fraction_pct,
        corridor_regime,
    })
}

/// Compute atmospheric entry aerothermal profiles for one target (when `target_filter` is `Some`)
/// or across all substantial-atmosphere worlds in the catalog.
pub fn compute_atmospheric_entry_audit(
    catalog: &[CelestialBody],
    target_filter: Option<&str>,
    flight_path_angle_deg: f64,
    ballistic_coeff_kg_m2: f64,
    nose_radius_m: f64,
) -> EntryAerothermalAudit {
    let filter_lc = target_filter.map(|s| s.trim().to_ascii_lowercase());
    let mut profiles = Vec::new();
    for body in catalog {
        if let Some(ref f) = filter_lc {
            if body.id.to_ascii_lowercase() != *f {
                continue;
            }
        }
        if matches!(
            body.category,
            BodyCategory::Star | BodyCategory::Nebula | BodyCategory::LagrangePoint
        ) {
            continue;
        }
        if has_substantial_atmosphere(body) {
            if let Some(prof) = compute_entry_aerothermal_profile(
                body,
                None,
                flight_path_angle_deg,
                ballistic_coeff_kg_m2,
                nose_radius_m,
            ) {
                profiles.push(prof);
            }
        }
    }
    EntryAerothermalAudit {
        flight_path_angle_deg: flight_path_angle_deg.clamp(-85.0, -1.5),
        ballistic_coeff_kg_m2: ballistic_coeff_kg_m2.clamp(10.0, 5_000.0),
        nose_radius_m: nose_radius_m.clamp(0.05, 10.0),
        profiles,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::bootstrap_catalog;

    #[test]
    fn atmospheric_entry_aerothermal_audit_matches_physical_scaling() {
        let catalog = bootstrap_catalog();
        let audit = compute_atmospheric_entry_audit(&catalog, None, -12.0, 120.0, 0.75);
        assert_eq!(audit.profiles.len(), ATMOSPHERE_WORLDS.len());

        let mars = audit
            .profiles
            .iter()
            .find(|p| p.body_id == "mars")
            .expect("mars profile");
        let venus = audit
            .profiles
            .iter()
            .find(|p| p.body_id == "venus")
            .expect("venus profile");
        let jupiter = audit
            .profiles
            .iter()
            .find(|p| p.body_id == "jupiter")
            .expect("jupiter profile");

        assert!(
            jupiter.peak_convective_flux_w_cm2 > venus.peak_convective_flux_w_cm2
                && venus.peak_convective_flux_w_cm2 > mars.peak_convective_flux_w_cm2,
            "expected q_conv(Jupiter) > q_conv(Venus) > q_conv(Mars)"
        );
        assert!(jupiter.peak_decel_g > mars.peak_decel_g);

        // Steeper flight-path angle increases peak deceleration proportionally to sin(|gamma|)
        let mars_body = catalog.iter().find(|b| b.id == "mars").expect("mars body");
        let shallow = compute_entry_aerothermal_profile(mars_body, Some(5.5), -10.0, 120.0, 0.75)
            .expect("shallow");
        let steep = compute_entry_aerothermal_profile(mars_body, Some(5.5), -20.0, 120.0, 0.75)
            .expect("steep");
        let expected_ratio = 20.0_f64.to_radians().sin() / 10.0_f64.to_radians().sin();
        let actual_ratio = steep.peak_decel_g / shallow.peak_decel_g;
        assert!(
            (actual_ratio - expected_ratio).abs() < 1e-6,
            "Allen-Eggers g_peak ratio mismatch: expected {expected_ratio}, got {actual_ratio}"
        );

        let json = audit.to_json_pretty().expect("json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        assert_eq!(
            parsed["profiles"].as_array().map(|a| a.len()),
            Some(ATMOSPHERE_WORLDS.len())
        );
        let csv = audit.to_csv();
        assert_eq!(csv.lines().count(), ATMOSPHERE_WORLDS.len() + 1);
    }
}
