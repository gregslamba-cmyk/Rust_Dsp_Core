// Copyright (c) 2026 Alberto Gregorio Ferraris. All rights reserved.
// Dual Licensed: GNU GPLv3 or later + Commercial Proprietary License.

//! Equipollenze e conversioni standard tra scale analogiche e digitali (`dBFS`, `VU`, `dBu`, `dBV`, `Vrms`, `RMS` vs `Peak`).
//!
//! Unica fonte di verità per tutta la suite Analog-Vibe / Digital-Vibe.

/// Riferimento standard di studio (EBU R68 / SMPTE RP155): `0 VU = +4 dBu = -18.0 dBFS`.
pub const ZERO_VU_DBFS: f64 = -18.0;
/// Livello analogico nominale corrispondente a `0 VU` (`+4.0 dBu`).
pub const ZERO_VU_DBU: f64 = 4.0;
/// `0 dBFS` corrisponde a `+22.0 dBu` (`0 VU + 18 dB` di headroom).
pub const ZERO_DBFS_DBU: f64 = 22.0;
/// Tensione di riferimento per `0 dBu` (`0.7745966692414834 Vrms` su `600 Ohm`).
pub const ZERO_DBU_VRMS: f64 = 0.774_596_669_241_483_4;
/// Differenza esatta tra `dBu` e `dBV` (`20 * log10(1.0 / 0.77459667) = +2.2184875 dB`).
pub const DBV_TO_DBU_OFFSET: f64 = 2.218_487_496_163_563_7;

/// Crest factor (Peak - RMS) di una sinusoide pura (`10 * log10(2) = 3.0103 dB`).
pub const CREST_FACTOR_SINE_DB: f64 = 3.010_299_956_639_812;
/// Crest factor tipico del rumore rosa / programma musicale (`~13.5 dB`).
pub const CREST_FACTOR_PROGRAM_DB: f64 = 13.5;

/// Soglie hardware nominali calibrate affinché `0 VU` (`-18 dBFS` RMS, picchi `-4.5 dBFS`) attraversi a guadagno unitario:
pub const FET_1176_NOMINAL_THRESHOLD_DBFS: f64 = -4.0;
pub const OPTO_LA2A_NOMINAL_THRESHOLD_DBFS: f64 = -8.0;
pub const BUS_COMP_NOMINAL_THRESHOLD_DBFS: f64 = -6.0;
pub const LIMITER_DEFAULT_CEILING_DBFS: f64 = -0.3;

/// Soglia minima di silenzio digitale (`-120 dBFS`).
pub const SILENCE_FLOOR_DBFS: f64 = -120.0;

#[inline]
pub fn dbfs_to_linear(dbfs: f64) -> f64 {
    if !dbfs.is_finite() || dbfs <= SILENCE_FLOOR_DBFS {
        0.0
    } else {
        10.0_f64.powf(dbfs * 0.05)
    }
}

#[inline]
pub fn linear_to_dbfs(linear: f64) -> f64 {
    let mag = linear.abs();
    if !mag.is_finite() || mag <= 1e-6 {
        SILENCE_FLOOR_DBFS
    } else {
        (20.0 * mag.log10()).max(SILENCE_FLOOR_DBFS)
    }
}

#[inline]
pub const fn vu_to_dbfs(vu: f64) -> f64 {
    vu + ZERO_VU_DBFS
}

#[inline]
pub const fn dbfs_to_vu(dbfs: f64) -> f64 {
    dbfs - ZERO_VU_DBFS
}

#[inline]
pub const fn dbu_to_dbfs(dbu: f64) -> f64 {
    dbu - ZERO_DBFS_DBU
}

#[inline]
pub const fn dbfs_to_dbu(dbfs: f64) -> f64 {
    dbfs + ZERO_DBFS_DBU
}

#[inline]
pub const fn dbv_to_dbu(dbv: f64) -> f64 {
    dbv + DBV_TO_DBU_OFFSET
}

#[inline]
pub const fn dbu_to_dbv(dbu: f64) -> f64 {
    dbu - DBV_TO_DBU_OFFSET
}

#[inline]
pub fn dbu_to_vrms(dbu: f64) -> f64 {
    if !dbu.is_finite() {
        0.0
    } else {
        ZERO_DBU_VRMS * 10.0_f64.powf(dbu * 0.05)
    }
}

#[inline]
pub fn vrms_to_dbu(vrms: f64) -> f64 {
    let v = vrms.abs();
    if !v.is_finite() || v <= 1e-9 {
        SILENCE_FLOOR_DBFS
    } else {
        20.0 * (v / ZERO_DBU_VRMS).log10()
    }
}

/// Picco atteso in dBFS di una sinusoide dato il suo valore RMS in dBFS.
#[inline]
pub const fn sine_rms_to_peak_dbfs(rms_dbfs: f64) -> f64 {
    rms_dbfs + CREST_FACTOR_SINE_DB
}

/// Valore RMS in dBFS di una sinusoide dato il suo picco in dBFS.
#[inline]
pub const fn sine_peak_to_rms_dbfs(peak_dbfs: f64) -> f64 {
    peak_dbfs - CREST_FACTOR_SINE_DB
}

/// Picco atteso in dBFS di un programma musicale / rumore rosa dato il suo RMS in dBFS.
#[inline]
pub const fn program_rms_to_peak_dbfs(rms_dbfs: f64) -> f64 {
    rms_dbfs + CREST_FACTOR_PROGRAM_DB
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_level_equivalences_are_exact() {
        assert!((vu_to_dbfs(0.0) - (-18.0)).abs() < 1e-12);
        assert!((dbfs_to_vu(-18.0) - 0.0).abs() < 1e-12);
        assert!((dbu_to_dbfs(4.0) - (-18.0)).abs() < 1e-12);
        assert!((dbfs_to_dbu(0.0) - 22.0).abs() < 1e-12);
        assert!((dbu_to_vrms(0.0) - ZERO_DBU_VRMS).abs() < 1e-12);
        assert!((dbu_to_vrms(4.0) - 1.227_642_6).abs() < 1e-6);
        assert!((vrms_to_dbu(1.0) - DBV_TO_DBU_OFFSET).abs() < 1e-9);
        assert!((program_rms_to_peak_dbfs(ZERO_VU_DBFS) - (-4.5)).abs() < 1e-12);
    }

    #[test]
    fn linear_dbfs_roundtrip_and_silence_safety() {
        let lin = dbfs_to_linear(ZERO_VU_DBFS);
        assert!((lin - 0.125_892_541_179_416_73).abs() < 1e-12);
        assert!((linear_to_dbfs(lin) - ZERO_VU_DBFS).abs() < 1e-9);
        assert_eq!(dbfs_to_linear(f64::NAN), 0.0);
        assert_eq!(linear_to_dbfs(0.0), SILENCE_FLOOR_DBFS);
    }
}
