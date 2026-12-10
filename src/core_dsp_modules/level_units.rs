// Copyright (c) 2026 Alberto Gregorio Ferraris. All rights reserved.
// Dual Licensed: GNU GPLv3 or later + Commercial Proprietary License.

//! Motore universale di conversione per tutti gli standard di misurazione audio,
//! elettrici, broadcast, loudness, psicoacustici e musicali.

pub const ZERO_VU_DBFS_EBU: f64 = -18.0;
pub const ZERO_VU_DBFS_SMPTE20: f64 = -20.0;
pub const ZERO_VU_DBFS_16: f64 = -16.0;
pub const ZERO_VU_DBFS_14: f64 = -14.0;
pub const ZERO_VU_DBFS: f64 = ZERO_VU_DBFS_EBU;

pub const ZERO_VU_DBU: f64 = 4.0;
pub const ZERO_DBFS_DBU: f64 = 22.0;
pub const ZERO_DBU_VRMS: f64 = 0.774_596_669_241_483_4;
pub const DBV_TO_DBU_OFFSET: f64 = 2.218_487_496_163_563_7;

pub const CONSUMER_MINUS_10_DBV: f64 = -10.0;
pub const CONSUMER_MINUS_10_DBU: f64 = -10.0;

pub const EBU_R128_TARGET_LUFS: f64 = -23.0;
pub const ATSC_A85_TARGET_LUFS: f64 = -24.0;
pub const ARIB_TRB32_TARGET_LKFS: f64 = -24.0;
pub const STREAMING_AES_TARGET_LUFS: f64 = -16.0;
pub const STREAMING_POP_TARGET_LUFS: f64 = -14.0;

pub const K20_REFERENCE_DBFS: f64 = -20.0;
pub const K14_REFERENCE_DBFS: f64 = -14.0;
pub const K12_REFERENCE_DBFS: f64 = -12.0;
pub const STUDIO_MONITOR_REF_DBSPL: f64 = 85.0;
pub const SPL_REF_PA: f64 = 20e-6;

pub const CREST_FACTOR_SINE_DB: f64 = 3.010_299_956_639_812;
pub const CREST_FACTOR_PROGRAM_DB: f64 = 13.5;

pub const FET_1176_NOMINAL_THRESHOLD_DBFS: f64 = -4.0;
pub const OPTO_LA2A_NOMINAL_THRESHOLD_DBFS: f64 = -8.0;
pub const BUS_COMP_NOMINAL_THRESHOLD_DBFS: f64 = -6.0;
pub const LIMITER_DEFAULT_CEILING_DBFS: f64 = -0.3;
pub const SILENCE_FLOOR_DBFS: f64 = -120.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LevelScale {
    Dbfs,
    Dbtp,
    Linear,
    /// `0 VU = +4 dBu = -18 dBFS` (EBU R68 / standard suite).
    Vu,
    /// `0 VU = +4 dBu = -20 dBFS` (SMPTE RP155 Nord America).
    VuSmpte20,
    /// `0 VU = +4 dBu = -16 dBFS` (Taratura hot studio).
    Vu16,
    /// `0 VU = +4 dBu = -14 dBFS` (Taratura rock/pop).
    Vu14,
    /// Livello assoluto riferito a `0.7746 Vrms` (include `+4 dBu` pro e `-10 dBu` semipro).
    Dbu,
    /// Potenza riferita a `1 mW` su `600 Ohm` (identica a `dBu`).
    Dbm600,
    /// Potenza riferita a `1 mW` su `50 Ohm` (RF/strumentazione: `0 dBm = 0.2236 Vrms`).
    Dbm50,
    /// Potenza riferita a `1 Watt` (`0 dBW = +30 dBm`).
    Dbw600,
    /// Livello riferito a `1.0 Vrms` (include `-10 dBV` consumer = `0.3162 Vrms` = `-29.78 dBFS`).
    Dbv,
    /// Tensione efficace in Volt RMS.
    Vrms,
    /// Tensione di picco in Volt per sinusoide (`sqrt(2) * Vrms`).
    VpeakSine,
    /// Tensione picco-picco in Volt per sinusoide (`2 * sqrt(2) * Vrms`).
    VppSine,
    /// Loudness ITU-R BS.1770-4 (`LUFS` / `LKFS`).
    Lufs,
    /// Loudness relativa al target EBU R128 (`0 LU = -23.0 LUFS`).
    LuEbu,
    /// Loudness relativa al target ATSC A/85 & ARIB TR-B32 (`0 LU = -24.0 LUFS`).
    LuAtsc,
    /// Loudness relativa al target streaming AES (`0 LU = -16.0 LUFS`).
    LuStreaming16,
    /// Loudness relativa al target streaming pop (`0 LU = -14.0 LUFS`).
    LuStreaming14,
    /// Scala Bob Katz `K-20` (`0 K-20 = -20.0 dBFS`).
    K20,
    /// Scala Bob Katz `K-14` (`0 K-14 = -14.0 dBFS`).
    K14,
    /// Scala Bob Katz `K-12` (`0 K-12 = -12.0 dBFS`).
    K12,
    /// Pressione sonora calibrata in regia (`0 VU = 85.0 dBSPL`).
    DbSplCalibrated,
}

impl LevelScale {
    #[inline]
    pub fn to_dbfs(self, value: f64) -> f64 {
        if !value.is_finite() {
            return SILENCE_FLOOR_DBFS;
        }
        match self {
            Self::Dbfs | Self::Dbtp | Self::Lufs => value,
            Self::Linear => linear_to_dbfs(value),
            Self::Vu => value + ZERO_VU_DBFS_EBU,
            Self::VuSmpte20 => value + ZERO_VU_DBFS_SMPTE20,
            Self::Vu16 => value + ZERO_VU_DBFS_16,
            Self::Vu14 => value + ZERO_VU_DBFS_14,
            Self::Dbu | Self::Dbm600 => value - ZERO_DBFS_DBU,
            Self::Dbm50 => vrms_to_dbu(dbm_to_vrms(value, 50.0)) - ZERO_DBFS_DBU,
            Self::Dbw600 => (value + 30.0) - ZERO_DBFS_DBU,
            Self::Dbv => (value + DBV_TO_DBU_OFFSET) - ZERO_DBFS_DBU,
            Self::Vrms => vrms_to_dbu(value) - ZERO_DBFS_DBU,
            Self::VpeakSine => vrms_to_dbu(value / std::f64::consts::SQRT_2) - ZERO_DBFS_DBU,
            Self::VppSine => vrms_to_dbu(value / (2.0 * std::f64::consts::SQRT_2)) - ZERO_DBFS_DBU,
            Self::LuEbu => value + EBU_R128_TARGET_LUFS,
            Self::LuAtsc => value + ATSC_A85_TARGET_LUFS,
            Self::LuStreaming16 => value + STREAMING_AES_TARGET_LUFS,
            Self::LuStreaming14 => value + STREAMING_POP_TARGET_LUFS,
            Self::K20 => value + K20_REFERENCE_DBFS,
            Self::K14 => value + K14_REFERENCE_DBFS,
            Self::K12 => value + K12_REFERENCE_DBFS,
            Self::DbSplCalibrated => (value - STUDIO_MONITOR_REF_DBSPL) + ZERO_VU_DBFS_EBU,
        }
    }

    #[inline]
    pub fn from_dbfs(self, dbfs: f64) -> f64 {
        if !dbfs.is_finite() {
            return match self {
                Self::Linear | Self::Vrms | Self::VpeakSine | Self::VppSine => 0.0,
                _ => SILENCE_FLOOR_DBFS,
            };
        }
        match self {
            Self::Dbfs | Self::Dbtp | Self::Lufs => dbfs,
            Self::Linear => dbfs_to_linear(dbfs),
            Self::Vu => dbfs - ZERO_VU_DBFS_EBU,
            Self::VuSmpte20 => dbfs - ZERO_VU_DBFS_SMPTE20,
            Self::Vu16 => dbfs - ZERO_VU_DBFS_16,
            Self::Vu14 => dbfs - ZERO_VU_DBFS_14,
            Self::Dbu | Self::Dbm600 => dbfs + ZERO_DBFS_DBU,
            Self::Dbm50 => vrms_to_dbm_load(dbu_to_vrms(dbfs + ZERO_DBFS_DBU), 50.0),
            Self::Dbw600 => (dbfs + ZERO_DBFS_DBU) - 30.0,
            Self::Dbv => (dbfs + ZERO_DBFS_DBU) - DBV_TO_DBU_OFFSET,
            Self::Vrms => dbu_to_vrms(dbfs + ZERO_DBFS_DBU),
            Self::VpeakSine => dbu_to_vrms(dbfs + ZERO_DBFS_DBU) * std::f64::consts::SQRT_2,
            Self::VppSine => dbu_to_vrms(dbfs + ZERO_DBFS_DBU) * 2.0 * std::f64::consts::SQRT_2,
            Self::LuEbu => dbfs - EBU_R128_TARGET_LUFS,
            Self::LuAtsc => dbfs - ATSC_A85_TARGET_LUFS,
            Self::LuStreaming16 => dbfs - STREAMING_AES_TARGET_LUFS,
            Self::LuStreaming14 => dbfs - STREAMING_POP_TARGET_LUFS,
            Self::K20 => dbfs - K20_REFERENCE_DBFS,
            Self::K14 => dbfs - K14_REFERENCE_DBFS,
            Self::K12 => dbfs - K12_REFERENCE_DBFS,
            Self::DbSplCalibrated => (dbfs - ZERO_VU_DBFS_EBU) + STUDIO_MONITOR_REF_DBSPL,
        }
    }

    #[inline]
    pub fn convert(value: f64, from: Self, to: Self) -> f64 {
        if from == to { value } else { to.from_dbfs(from.to_dbfs(value)) }
    }
}

#[inline]
pub fn pa_to_dbspl(pascals: f64) -> f64 {
    let p = pascals.abs();
    if !p.is_finite() || p <= 1e-12 { 0.0 } else { 20.0 * (p / SPL_REF_PA).log10() }
}

#[inline]
pub fn dbspl_to_pa(dbspl: f64) -> f64 {
    if !dbspl.is_finite() { 0.0 } else { SPL_REF_PA * 10.0_f64.powf(dbspl * 0.05) }
}

#[inline]
pub fn phon_to_sone(phon: f64) -> f64 {
    if !phon.is_finite() || phon <= 0.0 { 0.0 } else { 2.0_f64.powf((phon - 40.0) * 0.1) }
}

#[inline]
pub fn sone_to_phon(sone: f64) -> f64 {
    if !sone.is_finite() || sone <= 1e-9 { 0.0 } else { 40.0 + 10.0 * sone.log2() }
}

#[inline]
pub fn hz_to_mel(hz: f64) -> f64 {
    if !hz.is_finite() || hz <= 0.0 { 0.0 } else { 2595.0 * (1.0 + hz / 700.0).log10() }
}

#[inline]
pub fn mel_to_hz(mel: f64) -> f64 {
    if !mel.is_finite() || mel <= 0.0 { 0.0 } else { 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0) }
}

#[inline]
pub fn hz_to_bark(hz: f64) -> f64 {
    if !hz.is_finite() || hz <= 0.0 { 0.0 } else { ((26.81 * hz) / (1960.0 + hz)) - 0.53 }
}

#[inline]
pub fn hz_to_erb_rate(hz: f64) -> f64 {
    if !hz.is_finite() || hz <= 0.0 { 0.0 } else { 21.4 * (0.004_37 * hz + 1.0).log10() }
}

#[inline]
pub fn hz_to_midi(hz: f64) -> f64 {
    if !hz.is_finite() || hz <= 0.0 { 0.0 } else { 69.0 + 12.0 * (hz / 440.0).log2() }
}

#[inline]
pub fn midi_to_hz(midi: f64) -> f64 {
    if !midi.is_finite() { 0.0 } else { 440.0 * 2.0_f64.powf((midi - 69.0) / 12.0) }
}

#[inline]
pub fn vrms_to_dbm_load(vrms: f64, impedance_ohm: f64) -> f64 {
    let v = vrms.abs();
    if !v.is_finite() || v <= 1e-9 || impedance_ohm <= 0.0 {
        SILENCE_FLOOR_DBFS
    } else {
        10.0 * ((v * v / impedance_ohm) / 0.001).log10()
    }
}

#[inline]
pub fn dbm_to_vrms(dbm: f64, impedance_ohm: f64) -> f64 {
    if !dbm.is_finite() || impedance_ohm <= 0.0 {
        0.0
    } else {
        (0.001 * impedance_ohm * 10.0_f64.powf(dbm * 0.1)).sqrt()
    }
}

#[inline]
pub fn dbfs_to_linear(dbfs: f64) -> f64 {
    if !dbfs.is_finite() || dbfs <= SILENCE_FLOOR_DBFS { 0.0 } else { 10.0_f64.powf(dbfs * 0.05) }
}

#[inline]
pub fn linear_to_dbfs(linear: f64) -> f64 {
    let mag = linear.abs();
    if !mag.is_finite() || mag <= 1e-6 { SILENCE_FLOOR_DBFS } else { (20.0 * mag.log10()).max(SILENCE_FLOOR_DBFS) }
}

#[inline]
pub const fn vu_to_dbfs(vu: f64) -> f64 { vu + ZERO_VU_DBFS }
#[inline]
pub const fn dbfs_to_vu(dbfs: f64) -> f64 { dbfs - ZERO_VU_DBFS }
#[inline]
pub const fn dbu_to_dbfs(dbu: f64) -> f64 { dbu - ZERO_DBFS_DBU }
#[inline]
pub const fn dbfs_to_dbu(dbfs: f64) -> f64 { dbfs + ZERO_DBFS_DBU }
#[inline]
pub const fn dbv_to_dbu(dbv: f64) -> f64 { dbv + DBV_TO_DBU_OFFSET }
#[inline]
pub const fn dbu_to_dbv(dbu: f64) -> f64 { dbu - DBV_TO_DBU_OFFSET }

#[inline]
pub fn dbu_to_vrms(dbu: f64) -> f64 {
    if !dbu.is_finite() { 0.0 } else { ZERO_DBU_VRMS * 10.0_f64.powf(dbu * 0.05) }
}

#[inline]
pub fn vrms_to_dbu(vrms: f64) -> f64 {
    let v = vrms.abs();
    if !v.is_finite() || v <= 1e-9 { SILENCE_FLOOR_DBFS } else { 20.0 * (v / ZERO_DBU_VRMS).log10() }
}

#[inline]
pub const fn sine_rms_to_peak_dbfs(rms_dbfs: f64) -> f64 { rms_dbfs + CREST_FACTOR_SINE_DB }
#[inline]
pub const fn sine_peak_to_rms_dbfs(peak_dbfs: f64) -> f64 { peak_dbfs - CREST_FACTOR_SINE_DB }
#[inline]
pub const fn program_rms_to_peak_dbfs(rms_dbfs: f64) -> f64 { rms_dbfs + CREST_FACTOR_PROGRAM_DB }
#[cfg(test)]
mod tests {
use super::*;
#[test]
fn all_studio_consumer_broadcast_and_acoustic_standards() {
// +4 dBu Pro vs -10 dBV Consumer vs -10 dBu Semipro
assert!((LevelScale::convert(4.0, LevelScale::Dbu, LevelScale::Dbfs) - (-18.0)).abs() < 1e-12);
assert!((LevelScale::convert(-10.0, LevelScale::Dbv, LevelScale::Dbu) - (-7.781_512_503_836_436)).abs() < 1e-12);
assert!((LevelScale::convert(-10.0, LevelScale::Dbv, LevelScale::Dbfs) - (-29.781_512_503_836_436)).abs() < 1e-12);
assert!((LevelScale::convert(-10.0, LevelScale::Dbu, LevelScale::Dbfs) - (-32.0)).abs() < 1e-12);
assert!((LevelScale::convert(-10.0, LevelScale::Dbu, LevelScale::Vrms) - 0.244_948_974_278_317_8).abs() < 1e-12);
// VU Calibrations (-14 / -16 / -18 / -20)
assert!((LevelScale::convert(0.0, LevelScale::VuSmpte20, LevelScale::Dbfs) - (-20.0)).abs() < 1e-12);
assert!((LevelScale::convert(0.0, LevelScale::Vu14, LevelScale::Dbfs) - (-14.0)).abs() < 1e-12);
// Broadcast / Streaming LUFS & LU
assert!((LevelScale::convert(0.0, LevelScale::LuEbu, LevelScale::Lufs) - (-23.0)).abs() < 1e-12);
assert!((LevelScale::convert(0.0, LevelScale::LuAtsc, LevelScale::Lufs) - (-24.0)).abs() < 1e-12);
assert!((LevelScale::convert(0.0, LevelScale::LuStreaming16, LevelScale::Lufs) - (-16.0)).abs() < 1e-12);
assert!((LevelScale::convert(0.0, LevelScale::LuStreaming14, LevelScale::Lufs) - (-14.0)).abs() < 1e-12);
// MIDI <-> Hz
assert!((hz_to_midi(440.0) - 69.0).abs() < 1e-12);
assert!((midi_to_hz(69.0) - 440.0).abs() < 1e-12);
}
}
