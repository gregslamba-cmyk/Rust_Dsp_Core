// Copyright (c) 2026 Alberto Gregorio Ferraris. All rights reserved.
// Dual Licensed: GNU GPLv3 or later + Commercial Proprietary License.

//! Motore universale di conversione delle unità di misura del suono e tabella capisaldi di studio.

pub const ZERO_VU_DBFS: f64 = -18.0;
pub const ZERO_VU_DBU: f64 = 4.0;
pub const ZERO_DBFS_DBU: f64 = 22.0;
pub const ZERO_DBU_VRMS: f64 = 0.774_596_669_241_483_4;
pub const DBV_TO_DBU_OFFSET: f64 = 2.218_487_496_163_563_7;
pub const EBU_R128_TARGET_LUFS: f64 = -23.0;
pub const ATSC_A85_TARGET_LUFS: f64 = -24.0;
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
    Linear,
    Vu,
    Dbu,
    Dbm600,
    Dbv,
    Vrms,
    VppSine,
    Lufs,
    LuEbu,
    LuAtsc,
    K20,
    K14,
    K12,
    DbSplCalibrated,
}

impl LevelScale {
    #[inline]
    pub fn to_dbfs(self, value: f64) -> f64 {
        if !value.is_finite() {
            return SILENCE_FLOOR_DBFS;
        }
        match self {
            Self::Dbfs | Self::Lufs => value,
            Self::Linear => linear_to_dbfs(value),
            Self::Vu => value + ZERO_VU_DBFS,
            Self::Dbu | Self::Dbm600 => value - ZERO_DBFS_DBU,
            Self::Dbv => (value + DBV_TO_DBU_OFFSET) - ZERO_DBFS_DBU,
            Self::Vrms => vrms_to_dbu(value) - ZERO_DBFS_DBU,
            Self::VppSine => vrms_to_dbu(value / (2.0 * std::f64::consts::SQRT_2)) - ZERO_DBFS_DBU,
            Self::LuEbu => value + EBU_R128_TARGET_LUFS,
            Self::LuAtsc => value + ATSC_A85_TARGET_LUFS,
            Self::K20 => value + K20_REFERENCE_DBFS,
            Self::K14 => value + K14_REFERENCE_DBFS,
            Self::K12 => value + K12_REFERENCE_DBFS,
            Self::DbSplCalibrated => (value - STUDIO_MONITOR_REF_DBSPL) + ZERO_VU_DBFS,
        }
    }

    #[inline]
    pub fn from_dbfs(self, dbfs: f64) -> f64 {
        if !dbfs.is_finite() {
            return match self {
                Self::Linear | Self::Vrms | Self::VppSine => 0.0,
                _ => SILENCE_FLOOR_DBFS,
            };
        }
        match self {
            Self::Dbfs | Self::Lufs => dbfs,
            Self::Linear => dbfs_to_linear(dbfs),
            Self::Vu => dbfs - ZERO_VU_DBFS,
            Self::Dbu | Self::Dbm600 => dbfs + ZERO_DBFS_DBU,
            Self::Dbv => (dbfs + ZERO_DBFS_DBU) - DBV_TO_DBU_OFFSET,
            Self::Vrms => dbu_to_vrms(dbfs + ZERO_DBFS_DBU),
            Self::VppSine => dbu_to_vrms(dbfs + ZERO_DBFS_DBU) * 2.0 * std::f64::consts::SQRT_2,
            Self::LuEbu => dbfs - EBU_R128_TARGET_LUFS,
            Self::LuAtsc => dbfs - ATSC_A85_TARGET_LUFS,
            Self::K20 => dbfs - K20_REFERENCE_DBFS,
            Self::K14 => dbfs - K14_REFERENCE_DBFS,
            Self::K12 => dbfs - K12_REFERENCE_DBFS,
            Self::DbSplCalibrated => (dbfs - ZERO_VU_DBFS) + STUDIO_MONITOR_REF_DBSPL,
        }
    }

    #[inline]
    pub fn convert(value: f64, from: Self, to: Self) -> f64 {
        if from == to { value } else { to.from_dbfs(from.to_dbfs(value)) }
    }
}

/// Conversioni acustiche e psicoacustiche continue (Pressione Sonora, Sone, Scale Frequenziali).
#[inline]
pub fn pa_to_dbspl(pascals: f64) -> f64 {
    let p = pascals.abs();
    if !p.is_finite() || p <= 1e-12 { 0.0 } else { 20.0 * (p / SPL_REF_PA).log10() }
}

#[inline]
pub fn dbspl_to_pa(dbspl: f64) -> f64 {
    if !dbspl.is_finite() { 0.0 } else { SPL_REF_PA * 10.0_f64.powf(dbspl * 0.05) }
}

/// Loudness percepita in Sone (Stevens: 40 Phon = 1 Sone, +10 Phon = x2 Sone).
#[inline]
pub fn phon_to_sone(phon: f64) -> f64 {
    if !phon.is_finite() || phon <= 0.0 { 0.0 } else { 2.0_f64.powf((phon - 40.0) * 0.1) }
}

#[inline]
pub fn sone_to_phon(sone: f64) -> f64 {
    if !sone.is_finite() || sone <= 1e-9 { 0.0 } else { 40.0 + 10.0 * sone.log2() }
}

/// Frequenza Hz <-> Scala Mel (O'Shaughnessy).
#[inline]
pub fn hz_to_mel(hz: f64) -> f64 {
    if !hz.is_finite() || hz <= 0.0 { 0.0 } else { 2595.0 * (1.0 + hz / 700.0).log10() }
}

#[inline]
pub fn mel_to_hz(mel: f64) -> f64 {
    if !mel.is_finite() || mel <= 0.0 { 0.0 } else { 700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0) }
}

/// Frequenza Hz <-> Scala Bark (Zwicker / Traunmuller).
#[inline]
pub fn hz_to_bark(hz: f64) -> f64 {
    if !hz.is_finite() || hz <= 0.0 { 0.0 } else { ((26.81 * hz) / (1960.0 + hz)) - 0.53 }
}

/// Frequenza Hz <-> Scala ERB-rate (Glasberg & Moore).
#[inline]
pub fn hz_to_erb_rate(hz: f64) -> f64 {
    if !hz.is_finite() || hz <= 0.0 { 0.0 } else { 21.4 * (0.004_37 * hz + 1.0).log10() }
}

/// Potenza elettrica dBm su carico arbitrario `impedance_ohm` (es. 600 Ohm, 150 Ohm, 8 Ohm).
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
    fn universal_acoustic_and_electrical_conversions() {
        assert!((LevelScale::convert(0.0, LevelScale::Vu, LevelScale::Dbu) - 4.0).abs() < 1e-12);
        assert!((LevelScale::convert(4.0, LevelScale::Dbu, LevelScale::Dbfs) - (-18.0)).abs() < 1e-12);
        assert!((LevelScale::convert(-23.0, LevelScale::Lufs, LevelScale::LuEbu) - 0.0).abs() < 1e-12);
        assert!((pa_to_dbspl(1.0) - 93.979_400_086_720_37).abs() < 1e-9);
        assert!((phon_to_sone(50.0) - 2.0).abs() < 1e-12);
        assert!((hz_to_mel(1000.0) - 1000.0).abs() < 1.0);
        assert!((vrms_to_dbm_load(ZERO_DBU_VRMS, 600.0) - 0.0).abs() < 1e-9);
    }
}
