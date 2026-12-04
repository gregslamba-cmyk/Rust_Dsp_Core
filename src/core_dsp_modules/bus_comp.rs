//! # VCA Bus Compressor Core
//!
//! Reusable DSP core for a transformer-coupled VCA bus compressor.
//! f64 precision, zero heap allocations in process(), NaN/Inf sanitized.
//! Copyright (c) 2026 Alberto Gregorio Ferraris.

#![forbid(unsafe_code)]
use crate::core_dsp_modules::transformer_hysteresis::TransformerHysteresis;
use crate::core_dsp_modules::nonlinear_stages::AcCoupling;
use crate::core_dsp_modules::filters::{Biquad, FilterType};
use crate::core_dsp_modules::dynamics::RmsDetector;
use crate::core_dsp_modules::realtime_controls::EnvelopeFollower;

const DEFAULT_XOVER_HZ: f64 = 180.0;
const DEF_SR: f64 = 48_000.0;

pub struct VcaBusComp {
    input_transformer: TransformerHysteresis,
    output_transformer: TransformerHysteresis,
    sc_filter: Biquad<f64>,
    ac_out: AcCoupling,
    rms: RmsDetector,
    attack_env: EnvelopeFollower<f64>,
    release_env: EnvelopeFollower<f64>,
    last_env: f64,
    sample_rate: f64,
    threshold_db: f64,
    ratio: f64,
    knee_db: f64,
    attack_ms: f64,
    release_ms: f64,
    input_imu: f64,
    output_imu: f64,
    makeup_gain_db: f64,
    hpf_freq_hz: f64,
    /// Ultimo valore di riduzione guadagno calcolato (positivo = attenuazione), per telemetria.
    last_gr_db: f64,
}

impl Default for VcaBusComp {
    fn default() -> Self { Self::new(DEF_SR) }
}

impl VcaBusComp {
    pub fn new(sr: f64) -> Self {
        let sr = if sr.is_finite() && sr > 0.0 { sr } else { DEF_SR };
        let mut it = TransformerHysteresis::new();
        let mut ot = TransformerHysteresis::new();
        let _ = it.configure(sr, DEFAULT_XOVER_HZ);
        let _ = ot.configure(sr, DEFAULT_XOVER_HZ);
        it.set_slew_limit(sr);
        ot.set_slew_limit(sr);
        let mut sc = Biquad::<f64>::default();
        let _ = sc.configure(sr, FilterType::HighPass, 80.0, 0.707, 0.0);
        let mut ao = AcCoupling::new();
        let _ = ao.configure(sr, Some(7.0));
        let rms = RmsDetector::new(480);
        let mut ae = EnvelopeFollower::default();
        let _ = ae.initialize(sr, 0.001, 0.1);
        let mut re = EnvelopeFollower::default();
        let _ = re.initialize(sr, 0.05, 0.5);
        Self {
            input_transformer: it, output_transformer: ot,
            sc_filter: sc, ac_out: ao, rms,
            attack_env: ae, release_env: re,
            last_env: 0.0,
            sample_rate: sr,
            threshold_db: -20.0, ratio: 4.0, knee_db: 6.0,
            attack_ms: 1.0, release_ms: 100.0,
            input_imu: 0.5, output_imu: 0.5,
            makeup_gain_db: 0.0, hpf_freq_hz: 80.0,
            last_gr_db: 0.0,
        }
    }

    pub fn configure(&mut self, sr: f64) -> bool {
        if !sr.is_finite() || sr <= 0.0 { return false; }
        self.sample_rate = sr;
        let _ = self.input_transformer.configure(sr, DEFAULT_XOVER_HZ);
        let _ = self.output_transformer.configure(sr, DEFAULT_XOVER_HZ);
        self.input_transformer.set_slew_limit(sr);
        self.output_transformer.set_slew_limit(sr);
        let _ = self.sc_filter.configure(sr, FilterType::HighPass, self.hpf_freq_hz, 0.707, 0.0);
        let _ = self.ac_out.configure(sr, Some(7.0));
        self.rms.reset();
        self.attack_env.reset();
        self.release_env.reset();
        true
    }

    pub fn reset(&mut self) {
        self.input_transformer.reset();
        self.output_transformer.reset();
        self.sc_filter.reset();
        self.ac_out.reset();
        self.rms.reset();
        self.attack_env.reset();
        self.release_env.reset();
        self.last_env = 0.0;
        self.last_gr_db = 0.0;
    }

    /// Restituisce l'ultima riduzione guadagno calcolata in dB (positivo = attenuazione).
    #[inline]
    pub fn gain_reduction_db(&self) -> f64 {
        self.last_gr_db
    }
}

pub fn set_threshold_db(c: &mut VcaBusComp, db: f64) { c.threshold_db = if db.is_finite() { db.clamp(-40.0, 20.0) } else { -20.0 }; }
pub fn set_ratio(c: &mut VcaBusComp, r: f64) { c.ratio = if r.is_finite() { r.clamp(1.0, 100.0) } else { 4.0 }; }
pub fn set_knee_db(c: &mut VcaBusComp, k: f64) { c.knee_db = if k.is_finite() { k.clamp(0.0, 24.0) } else { 6.0 }; }
pub fn set_attack_ms(c: &mut VcaBusComp, ms: f64) { c.attack_ms = if ms.is_finite() { ms.clamp(0.01, 30.0) } else { 1.0 }; }
pub fn set_release_ms(c: &mut VcaBusComp, ms: f64) { c.release_ms = if ms.is_finite() { ms.clamp(0.05, 2000.0) } else { 100.0 }; }
pub fn set_makeup_gain_db(c: &mut VcaBusComp, db: f64) { c.makeup_gain_db = if db.is_finite() { db.clamp(-20.0, 20.0) } else { 0.0 }; }
pub fn set_input_imu(c: &mut VcaBusComp, imu: f64) { c.input_imu = if imu.is_finite() { imu.clamp(0.0, 1.0) } else { 0.0 }; }
pub fn set_output_imu(c: &mut VcaBusComp, imu: f64) { c.output_imu = if imu.is_finite() { imu.clamp(0.0, 1.0) } else { 0.0 }; }
pub fn set_sidechain_hpf_hz(c: &mut VcaBusComp, hz: f64) {
    let frequency = if hz.is_finite() && hz > 0.0 {
        hz
    } else {
        80.0
    };
    if frequency != c.hpf_freq_hz {
        c.hpf_freq_hz = frequency;
        let _ = c.sc_filter.configure(
            c.sample_rate,
            FilterType::HighPass,
            c.hpf_freq_hz,
            0.707,
            0.0,
        );
    }
}

#[inline]
pub fn process(c: &mut VcaBusComp, input: f64) -> f64 {
    process_with_sidechain(c, input, None)
}

#[inline]
pub fn process_with_sidechain(
    c: &mut VcaBusComp,
    input: f64,
    sidechain: Option<f64>,
) -> f64 {
    if !input.is_finite() { return 0.0; }
    let x = c.input_transformer.process(input, 1.0 + c.input_imu, c.input_imu * 0.6, 0.5);
    let key = sidechain.filter(|sample| sample.is_finite()).unwrap_or(x);
    let sc = c.sc_filter.process(key);
    let level = c.rms.process(sc);
    let attack = c.attack_env.next(level);
    let release = c.release_env.next(level);
    let env = if level > c.last_env { attack } else { release };
    c.last_env = env;
    let env_db = 20.0 * level.max(1e-10).log10();
    let over_db = env_db - c.threshold_db;
    let knee = c.knee_db.max(0.001);
    let gr_db: f64 = if over_db < -knee { 0.0 } else if over_db > knee {
        (over_db * (c.ratio - 1.0) / c.ratio).clamp(0.0, 60.0)
    } else {
        (over_db * over_db) / (8.0 * knee * (c.ratio - 1.0).max(0.001))
    };
    c.last_gr_db = gr_db;
    let gr_lin = 10.0_f64.powf(-gr_db / 20.0);
    let x = x * gr_lin;
    let x = c.output_transformer.process(x, 1.0 + c.output_imu, c.output_imu * 0.6, 0.5);
    let makeup = 10.0_f64.powf(c.makeup_gain_db.clamp(-20.0, 20.0) / 20.0);
    let out = c.ac_out.process(x * makeup, 0);
    if out.is_finite() { out } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::VcaBusComp;

    #[test] fn silence_in_silence_out() { let mut c = VcaBusComp::new(48_000.0); assert_eq!(super::process(&mut c, 0.0),0.0); }
    #[test] fn finite_output() { let mut c = VcaBusComp::new(48_000.0); for _ in 0..100 { let y=super::process(&mut c, 0.5); assert!(y.is_finite()); } }

    #[test]
    fn missing_or_non_finite_key_matches_internal_detection() {
        let mut internal = VcaBusComp::new(48_000.0);
        let mut fallback = VcaBusComp::new(48_000.0);

        for sample in [0.1, 0.5, -0.3, 0.2] {
            assert_eq!(super::process(&mut internal, sample), super::process_with_sidechain(&mut fallback, sample, Some(f64::NAN)));
        }
    }

    #[test]
    fn external_key_changes_gain_reduction_without_replacing_program_audio() {
        let mut internal = VcaBusComp::new(48_000.0);
        let mut external = VcaBusComp::new(48_000.0);
        let mut differs = false;

        for index in 0..256 {
            let program = if index % 2 == 0 { 0.08 } else { -0.08 };
            let key = if index % 2 == 0 { 0.8 } else { -0.8 };
            let internal_output = super::process(&mut internal, program);
            let external_output = super::process_with_sidechain(&mut external, program, Some(key));
            differs |= (internal_output - external_output).abs() > 1e-9;
        }

        assert!(differs);
    }
}