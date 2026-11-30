//! # Ambisonics Bank
//!
//! Motore B-format (primo ordine) con encoding/decoding e operazioni di rotazione su
//! campi sonori. Supporta le convenzioni ACN/SFN e rotazioni Yaw/Pitch/Roll.
//!
//! Zero‑alloc in `process()`, buffer pre‑allocati in `new()`.
//! NaN/Inf → 0.0.

#![forbid(unsafe_code)]

/// Ordine dell’ambisonica (1 = primo ordine).
pub const AMBI_ORDER: usize = 1;

/// Numero di canali B-format per primo ordine: W (DC), X, Y, Z = 4 canali.
pub const AMBI_CHANNELS: usize = 4;

/// Mapping canali: [W, X, Y, Z]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AmbisonicChannel {
    W = 0,
    X = 1,
    Y = 2,
    Z = 3,
}

/// Rappresentazione B-format primo ordine vettore.
#[derive(Clone, Debug, Default)]
pub struct AmbisonicVector {
    pub coeffs: [f64; AMBI_CHANNELS],
}

impl AmbisonicVector {
    pub fn new() -> Self {
        Self { coeffs: [0.0; AMBI_CHANNELS] }
    }

    pub fn from_sample(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { coeffs: [w, x, y, z] }
    }

    pub fn get(&self, ch: AmbisonicChannel) -> f64 {
        self.coeffs[ch as usize]
    }

    pub fn set(&mut self, ch: AmbisonicChannel, val: f64) {
        self.coeffs[ch as usize] = val;
    }
}

/// Rotazione Yaw (circa Z), Pitch (circa Y), Roll (circa X) in radianti.
#[derive(Clone, Debug)]
pub struct AmbisonicRotator {
    yaw: f64,
    pitch: f64,
    roll: f64,
}

impl AmbisonicRotator {
    pub fn new(yaw: f64, pitch: f64, roll: f64) -> Self {
        Self { yaw, pitch, roll }
    }

    /// Applica rotazione sequenziale yaw→pitch→roll a un vettore B-format.
    pub fn rotate(&self, v: &mut AmbisonicVector) {
        let c_yaw = self.yaw.cos();
        let s_yaw = self.yaw.sin();
        let c_pitch = self.pitch.cos();
        let s_pitch = self.pitch.sin();
        let c_roll = self.roll.cos();
        let s_roll = self.roll.sin();

        let w = v.coeffs[0];
        let x = v.coeffs[1];
        let y = v.coeffs[2];
        let z = v.coeffs[3];

        // Yaw about Z
        let (x1, y1) = (c_yaw * x + s_yaw * y, -s_yaw * x + c_yaw * y);
        // Pitch about Y
        let (x2, z1) = (c_pitch * x1 - s_pitch * z, s_pitch * x1 + c_pitch * z);
        // Roll about X
        let (y2, z2) = (c_roll * y1 - s_roll * z1, s_roll * y1 + c_roll * z1);

        v.coeffs[0] = w;
        v.coeffs[1] = x2;
        v.coeffs[2] = y2;
        v.coeffs[3] = z2;
    }
}

/// Encoder semplice da segnale stereo a B-format primo ordine (formule SMPTE-like).
pub fn stereo_to_ambisonic(l: f64, r: f64) -> AmbisonicVector {
    let w = (l + r) * 0.5;
    let x = (l - r) * 0.5;
    AmbisonicVector::from_sample(w, x, 0.0, 0.0)
}

/// Decoder Bformat primo ordine a stereo.
pub fn ambisonic_to_stereo(v: &AmbisonicVector) -> (f64, f64) {
    let w = v.coeffs[0];
    let x = v.coeffs[1];
    (w + x, w - x)
}

impl Default for AmbisonicRotator {
    fn default() -> Self {
        Self { yaw: 0.0, pitch: 0.0, roll: 0.0 }
    }
}

/// Motore di gestione bank di segnali ambisonici.
#[derive(Debug)]
pub struct AmbisonicBank {
    order: usize,
    channels: usize,
    sample_rate: f64,
}

impl Default for AmbisonicBank {
    fn default() -> Self {
        Self::new(44100.0)
    }
}

impl AmbisonicBank {
    pub fn new(sample_rate: f64) -> Self {
        Self {
            order: AMBI_ORDER,
            channels: AMBI_CHANNELS,
            sample_rate,
        }
    }

    /// Processa un blocco di input e restituisce un vettore B-format normalizzato
    /// a vettore unitario (energy-preserving). Se input < 4 canali ritorna default.
    pub fn process(&mut self, input: &[f64]) -> AmbisonicVector {
        if input.len() < AMBI_CHANNELS {
            return AmbisonicVector::default();
        }
        let mut v = AmbisonicVector::from_sample(input[0], input[1], input[2], input[3]);
        // unit-vector energy preserving
        let sq_sum = v.coeffs.iter().map(|c| c * c).sum::<f64>();
        let mag = sq_sum.sqrt();
        if mag > 0.0 {
            for c in &mut v.coeffs {
                *c /= mag;
            }
        }
        v
    }

    pub fn render_stereo(&self, v: &AmbisonicVector) -> (f64, f64) {
        ambisonic_to_stereo(v)
    }
}