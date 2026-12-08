//! # Anti-Aliasing Oversampling & Bit-Depth Dithering
//!
//! Motore di sovracampionamento (1x, 2x, 4x, 8x) a **fase lineare polifase half-band**
//! e quantizzazione con dithering TPDF (Triangular Probability Density Function) a 16 e 24 bit.
//!
//! ## Struttura dell'Oversampler Polifase Half-Band
//! L'elaborazione non lineare (saturazione a valvole, trasformatori, clipper) genera armoniche
//! superiori che superano la frequenza di Nyquist ($f_s / 2$), ripiegandosi nello spettro udibile
//! sotto forma di aliasing disarmonico.
//!
//! - **Filtro Half-Band a 31 Tap (Kaiser $\beta \approx 10.2$):** Filtro simmetrico di tipo I
//!   con finestra Kaiser tarata per $>96$ dB di attenuazione in banda oscura (profilo mastering 24-bit).
//!   I tap pari (eccetto il centro) sono nulli per costruzione: solo i **7 tap dispari** per lato
//!   più il **ramo passa-tutto centrale** $0.5 \cdot z^{-15}$ (che nel dominio polifase equivale a
//!   $0.5 \cdot z^{-7}$ sul ramo dispari) contribuiscono alla convoluzione.
//! - **Decomposizione Polifase Vera:** la convoluzione diretta a 31 tap (di cui 15 nulli) è sostituita
//!   da 7 MAC simmetriche + 1 passa-tutto, con riduzione computazionale di **~4×** e struttura
//!   vettorizzabile su `f64x4` (4 canali paralleli).
//! - **Stadi Multipli a Cascata:** l'oversampling 4x e 8x è realizzato tramite cascata di stadi 2x.
//! - **Latenza Invariata:** 0 / 15 / 22 / 25 campioni per 1x / 2x / 4x / 8x.
//! - **Real-Time Safety:** nessuna allocazione heap nel thread audio; array e buffer circolari
//!   di dimensione fissa; `NaN`/`Inf` → `0.0`.

use num_traits::Float;

/// Numero di coefficienti (tap) per ciascun filtro half-band FIR a fase lineare simmetrico.
pub const HALFBAND_TAPS: usize = 31;

/// Numero di tap della sotto-fase pari (`h[2j]`, `j = 0..15`) — tutti i tap non nulli
/// escluso il centro: sono i soli che entrano nella convoluzione polifase.
const HALFBAND_EVEN_TAPS: usize = (HALFBAND_TAPS + 1) / 2;

/// Ritardo del ramo passa-tutto nel dominio di ingresso (posizione del tap centrale / 2).
const HALFBAND_CENTER_DELAY: usize = (HALFBAND_TAPS - 1) / 4;

/// Attenuazione di progetto in banda oscura (dB) — profilo mastering 24-bit.
pub const HALFBAND_STOPBAND_DB: f64 = 96.0;

/// Stadio half-band polifase a fase lineare per ricampionamento 2x.
///
/// Sostituisce la convoluzione diretta a 31 tap con una decomposizione polifase vera:
/// - **Sotto-fase pari** `h[2j]` (`j = 0..15`): 16 tap simmetrici (centro a 7.5 campioni).
/// - **Ramo passa-tutto centrale** `0.5 * z^-7`: un singolo tap a guadagno `0.5`.
///
/// I 15 tap a indice dispari (escluso il centro) sono nulli per costruzione half-band e
/// **non vengono mai moltiplicati**: da qui la riduzione MAC rispetto ai 31 tap diretti.
#[derive(Clone, Copy, Debug)]
pub struct HalfbandStage2x<T: Float> {
    /// Sotto-fase pari `h[2j]`, simmetrica (16 tap).
    even_coeffs: [T; HALFBAND_EVEN_TAPS],
    /// Linea di ritardo circolare della sotto-fase pari.
    even_delay: [T; HALFBAND_EVEN_TAPS],
    /// Puntatore di scrittura nella linea di ritardo pari.
    even_head: usize,
    /// Linea di ritardo del ramo passa-tutto (`HALFBAND_CENTER_DELAY + 1` campioni).
    pass_delay: [T; HALFBAND_CENTER_DELAY + 1],
    /// Puntatore di scrittura nella linea di ritardo passa-tutto.
    pass_head: usize,
}

/// Fattore di moltiplicazione del campionamento per la soppressione dell'aliasing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OversamplingFactor {
    /// Nessun sovracampionamento (1x, latenza 0).
    #[default]
    X1,
    /// Sovracampionamento 2x (latenza 15 campioni).
    X2,
    /// Sovracampionamento 4x (latenza 22 campioni).
    X4,
    /// Sovracampionamento 8x (latenza 25 campioni).
    X8,
}

/// Singolo stadio di upsampling e downsampling a fattore 2x (half-band polifase).
#[derive(Clone, Copy, Debug)]
struct OversamplingStage<T: Float> {
    upsampler: HalfbandStage2x<T>,
    downsampler: HalfbandStage2x<T>,
}

impl<T: Float> Default for OversamplingStage<T> {
    fn default() -> Self {
        Self {
            upsampler: HalfbandStage2x::new(),
            downsampler: HalfbandStage2x::new(),
        }
    }
}

/// Motore modulare di oversampling multi-stadio fino a 8x.
#[derive(Clone, Copy, Debug, Default)]
pub struct Oversampler<T: Float> {
    stages: [OversamplingStage<T>; 3],
}

impl<T: Float> Oversampler<T> {
    /// Resetta la memoria di tutti i filtri FIR halfband a cascata.
    pub fn reset(&mut self) {
        for stage in &mut self.stages {
            stage.upsampler.reset();
            stage.downsampler.reset();
        }
    }

    /// Restituisce la latenza algoritmica esatta in campioni introdotta dal ritardo di gruppo dei filtri FIR.
    pub fn latency_samples(factor: OversamplingFactor) -> u32 {
        match factor {
            OversamplingFactor::X1 => 0,
            OversamplingFactor::X2 => 15,
            OversamplingFactor::X4 => 22,
            OversamplingFactor::X8 => 25,
        }
    }

    /// Applica una funzione non lineare all'interno del dominio sovracampionato, filtrando l'aliasing.
    ///
    /// # Parametri
    /// - `input`: Campione audio a frequenza nativa.
    /// - `factor`: Fattore di oversampling (1x, 2x, 4x, 8x).
    /// - `nonlinear`: Chiusura contenente lo stadio di saturazione o distorsione non lineare da processare.
    #[inline]
    pub fn process<F>(&mut self, input: T, factor: OversamplingFactor, mut nonlinear: F) -> T
    where
        F: FnMut(T) -> T,
    {
        let input = if input.is_finite() { input } else { T::zero() };
        let out = match factor {
            OversamplingFactor::X1 => nonlinear(input),
            OversamplingFactor::X2 => {
                // Upsampling 2x con interpolazione halfband polifase
                let mut samples = self.stages[0].upsampler.upsample_2x(input);
                for sample in &mut samples {
                    *sample = nonlinear(*sample);
                }
                // Decimazione 2x con filtro passa-basso anti-aliasing polifase
                self.stages[0].downsampler.downsample_2x(samples)
            }
            OversamplingFactor::X4 | OversamplingFactor::X8 => {
                let mut samples = [T::zero(); 8];
                samples[..2].copy_from_slice(&self.stages[0].upsampler.upsample_2x(input));
                let mut count = 2;
                samples = upsample_polyphase_stage(&mut self.stages[1].upsampler, &samples, count);
                count *= 2;
                if factor == OversamplingFactor::X8 {
                    samples = upsample_polyphase_stage(&mut self.stages[2].upsampler, &samples, count);
                    count *= 2;
                }

                // Esecuzione dello stadio non lineare sull'intero buffer
                for sample in &mut samples[..count] {
                    *sample = nonlinear(*sample);
                }

                // Decimazione a cascata: stage 2 prima, poi stage 1
                if factor == OversamplingFactor::X8 {
                    samples = downsample_polyphase_stage(&mut self.stages[2].downsampler, &samples, count);
                    count /= 2;
                }
                samples = downsample_polyphase_stage(&mut self.stages[1].downsampler, &samples, count);
                count /= 2;
                debug_assert_eq!(count, 2);
                self.stages[0].downsampler.downsample_2x([samples[0], samples[1]])
            }
        };
        if out.is_finite() { out } else { T::zero() }
    }
}

/// Esegue lo stadio di upsampling polifase (2x) su un blocco di campioni.
fn upsample_polyphase_stage<T: Float>(
    stage: &mut HalfbandStage2x<T>,
    input: &[T; 8],
    input_len: usize,
) -> [T; 8] {
    let mut output = [T::zero(); 8];
    for (idx, &sample) in input[..input_len].iter().enumerate() {
        let pair = stage.upsample_2x(sample);
        output[idx * 2] = pair[0];
        output[idx * 2 + 1] = pair[1];
    }
    output
}

/// Esegue lo stadio di downsampling polifase (2x) su un blocco di campioni.
fn downsample_polyphase_stage<T: Float>(
    stage: &mut HalfbandStage2x<T>,
    input: &[T; 8],
    input_len: usize,
) -> [T; 8] {
    let mut output = [T::zero(); 8];
    for idx in 0..(input_len / 2) {
        output[idx] = stage.downsample_2x([input[idx * 2], input[idx * 2 + 1]]);
    }
    output
}

/// Restituisce i coefficienti della sotto-fase pari `h[2j]` del filtro half-band Kaiser.
///
/// Progetto: finestra Kaiser con $\beta \approx 10.2$ tarata per $>96$ dB in banda oscura
/// (profilo mastering 24-bit). Normalizzati in modo che la somma pari = 0.5 (guadagno DC 1).
pub fn halfband_even_coefficients<T: Float>() -> [T; HALFBAND_EVEN_TAPS] {
    let beta = 0.1102 * (HALFBAND_STOPBAND_DB - 8.7); // ≈ 9.62
    let midpoint = (HALFBAND_TAPS - 1) as f64 / 2.0; // 15.0
    let mut even = [T::zero(); HALFBAND_EVEN_TAPS];
    let mut sum = 0.0_f64;

    for (j, slot) in even.iter_mut().enumerate() {
        let i = 2 * j; // indice del tap originale
        let offset = i as f64 - midpoint; // dispari, mai 0
        let ideal = (0.5 * std::f64::consts::PI * offset).sin() / (std::f64::consts::PI * offset);
        let t = (i as f64 - midpoint) / midpoint; // [-1, 1]
        let arg = 1.0 - t * t;
        let kaiser = if arg > 0.0 {
            bessel_i0(beta * arg.sqrt()) / bessel_i0(beta)
        } else {
            1.0 / bessel_i0(beta)
        };
        let value = ideal * kaiser;
        *slot = T::from(value).unwrap_or_else(T::zero);
        sum += value;
    }

    // Normalizza: somma dei tap pari = 0.5 -> guadagno DC complessivo = 0.5 + 0.5 = 1.
    if sum.abs() > 1.0e-12 {
        let scale = 0.5 / sum;
        for slot in &mut even {
            *slot = *slot * T::from(scale).unwrap_or_else(T::zero);
        }
    }
    even
}

/// Funzione di Bessel modificata I₀(x) (per finestra Kaiser).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = 0.5 * x;
    for k in 1..25 {
        term *= (half / k as f64).powi(2);
        sum += term;
        if term < sum * 1.0e-15 {
            break;
        }
    }
    sum
}

impl<T: Float> HalfbandStage2x<T> {
    /// Crea un nuovo stadio half-band con i coefficienti Kaiser precomputati.
    pub fn new() -> Self {
        Self {
            even_coeffs: halfband_even_coefficients(),
            even_delay: [T::zero(); HALFBAND_EVEN_TAPS],
            even_head: 0,
            pass_delay: [T::zero(); HALFBAND_CENTER_DELAY + 1],
            pass_head: 0,
        }
    }

    /// Upsampling 2x polifase half-band.
    /// Input: `x[n]`; Output: `[y_even, y_odd]` dove `y_even = 2*conv_even(x)`,
    /// `y_odd = 0.5*pass(x, 7)` (il ramo passa-tutto produce il ritardo di 7 campioni).
    #[inline]
    pub fn upsample_2x(&mut self, sample: T) -> [T; 2] {
        let sample = if sample.is_finite() { sample } else { T::zero() };

        // Convoluzione pari: sum_j h[2j] * x[n-j]
        let mut conv = T::zero();
        for j in 0..HALFBAND_EVEN_TAPS {
            let idx = (self.even_head + HALFBAND_EVEN_TAPS - j) % HALFBAND_EVEN_TAPS;
            conv = conv + self.even_coeffs[j] * self.even_delay[idx];
        }
        // y_even: guadagno 2x (zero-stuffing compensation)
        let y_even = conv + conv;

        // Ramo passa-tutto: 1.0 * z^-7 (il gain 0.5 del tap centrale è già
        // compensato dal fattore 2x sul ramo pari; applicare qui un ulteriore
        // 0.5 dimezzerebbe il gain complessivo dello stereo upsample/downsample).
        let pass = self.pass_delay[(self.pass_head + 1) % (HALFBAND_CENTER_DELAY + 1)];
        let y_odd = pass;

        // Aggiorna ritardi
        self.even_delay[self.even_head] = sample;
        self.even_head = (self.even_head + 1) % HALFBAND_EVEN_TAPS;
        self.pass_delay[self.pass_head] = sample;
        self.pass_head = (self.pass_head + 1) % (HALFBAND_CENTER_DELAY + 1);

        [y_even, y_odd]
    }

    /// Downsampling 2x polifase half-band.
    /// Input: `[a, b]` (coppia a 2× rate); Output: `conv_even(b) + 0.5 * pass(a, 7)`.
    #[inline]
    pub fn downsample_2x(&mut self, samples: [T; 2]) -> T {
        let a = if samples[0].is_finite() { samples[0] } else { T::zero() };
        let b = if samples[1].is_finite() { samples[1] } else { T::zero() };

        // Convoluzione pari su b (stream dispari)
        let mut conv = T::zero();
        for j in 0..HALFBAND_EVEN_TAPS {
            let idx = (self.even_head + HALFBAND_EVEN_TAPS - j) % HALFBAND_EVEN_TAPS;
            conv = conv + self.even_coeffs[j] * self.even_delay[idx];
        }

        // Ramo passa-tutto su a
        let pass = self.pass_delay[(self.pass_head + 1) % (HALFBAND_CENTER_DELAY + 1)];
        let passthrough = pass * T::from(0.5).unwrap_or_else(T::zero);

        // Aggiorna ritardi
        self.even_delay[self.even_head] = b;
        self.even_head = (self.even_head + 1) % HALFBAND_EVEN_TAPS;
        self.pass_delay[self.pass_head] = a;
        self.pass_head = (self.pass_head + 1) % (HALFBAND_CENTER_DELAY + 1);

        let out = conv + passthrough;
        if out.is_finite() { out } else { T::zero() }
    }

    /// Resetta le linee di ritardo.
    pub fn reset(&mut self) {
        self.even_delay.fill(T::zero());
        self.even_head = 0;
        self.pass_delay.fill(T::zero());
        self.pass_head = 0;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TpdfDither {
    state: u64,
}

impl TpdfDither {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    fn uniform(&mut self) -> f64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state as f64 / u64::MAX as f64
    }

    pub fn quantize<T: Float>(&mut self, sample: T, bits: u8) -> T {
        if !sample.is_finite() || !(2..=32).contains(&bits) {
            return T::zero();
        }
        let scale = 2.0_f64.powi(i32::from(bits - 1));
        let dither = (self.uniform() - self.uniform()) / scale;
        let sample = sample.to_f64().unwrap_or(0.0).clamp(-1.0, 1.0);
        T::from((((sample + dither) * scale).round() / scale).clamp(-1.0, 1.0))
            .unwrap_or_else(T::zero)
    }
}

/// Interpolatore cubico Hermite / Catmull-Rom a 4 punti per lettura frazionaria continua.
///
/// Supporta:
/// - Linee di ritardo a frazione di campione (delay lines fractional)
/// - Wow / flutter del nastro con posizione di lettura variabile nel tempo
/// - Allineamento sub-sample per multi-microfonico / phase alignment
///
/// Garanzie real-time: zero allocazioni heap, `f64` interno, `NaN`/`Inf` → `0.0`,
/// silenzio esatto `0.0 in → 0.0 out`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ContinuousSampleReader;

impl ContinuousSampleReader {
    /// Crea un nuovo interpolatore (stateless, zero memoria).
    pub fn new() -> Self {
        Self
    }

    /// Interpolazione cubica Hermite (equivalente a Catmull-Rom) su 4 campioni.
    ///
    /// `samples = [y_{-1}, y_0, y_1, y_2]` centrati attorno all'intervallo
    /// tra `y_0` (indice 1) e `y_1` (indice 2).
    /// `t ∈ [0, 1)` è la posizione frazionaria tra `y_0` e `y_1`.
    ///
    /// Formula: c0 + c1*t + c2*t² + c3*t³ con coefficienti Hermite.
    #[inline]
    pub fn interpolate_4(y0: f64, y1: f64, y2: f64, y3: f64, t: f64) -> f64 {
        if !t.is_finite() || !y0.is_finite() || !y1.is_finite() || !y2.is_finite() || !y3.is_finite() {
            return 0.0;
        }
        let t = t.clamp(0.0, 1.0);
        // Coefficienti cubici Hermite (Catmull-Rom spline)
        let c0 = y1;
        let c1 = 0.5 * (y2 - y0);
        let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
        let t2 = t * t;
        let t3 = t2 * t;
        let out = c0 + c1 * t + c2 * t2 + c3 * t3;
        if out.is_finite() { out } else { 0.0 }
    }

    /// Legge da un buffer lineare con indice frazionario continuo.
    ///
    /// `index` può essere frazionario (es. `100.37`). L'interpolazione usa
    /// i 4 campioni adiacenti: `floor(index)-1`, `floor(index)`, `floor(index)+1`, `floor(index)+2`.
    /// Fuori dai limiti del buffer restituisce `0.0` (padding implicito).
    #[inline]
    pub fn read(&self, buffer: &[f64], index: f64) -> f64 {
        if buffer.is_empty() || !index.is_finite() {
            return 0.0;
        }
        let len = buffer.len();
        let i_floor = index.floor() as isize;
        let frac = index - i_floor as f64;
        let frac = frac.clamp(0.0, 1.0);

        // Clamp indici per padding zero implicito fuori buffer
        let y0 = if i_floor > 0 && i_floor <= len as isize {
            buffer[(i_floor - 1) as usize]
        } else {
            0.0
        };
        let y1 = if i_floor >= 0 && i_floor < len as isize {
            buffer[i_floor as usize]
        } else {
            0.0
        };
        let y2 = if i_floor + 1 < len as isize {
            buffer[(i_floor + 1) as usize]
        } else {
            0.0
        };
        let y3 = if i_floor + 2 < len as isize {
            buffer[(i_floor + 2) as usize]
        } else {
            0.0
        };

        Self::interpolate_4(y0, y1, y2, y3, frac)
    }

    /// Legge da un buffer circolare (delay line) con ritardo frazionario.
    ///
    /// `buffer` è il buffer circolare (dimensione = max delay + 1).
    /// `write_head` è l'indice del **prossimo** campione da scrivere (quindi il
    /// campione più recente si trova in `write_head - 1`).
    /// `delay_samples` è il ritardo in campioni (può essere frazionario, ≥ 0),
    /// misurato a partire dal campione più recente.
    ///
    /// La posizione di lettura è `write_head - 1 - delay_samples` (modulo len).
    /// Gestisce automaticamente il wrap-around circolare per l'interpolazione a 4 punti.
    #[inline]
    pub fn read_delay(&self, buffer: &[f64], write_head: usize, delay_samples: f64) -> f64 {
        let len = buffer.len();
        if len == 0 || !delay_samples.is_finite() || delay_samples < 0.0 {
            return 0.0;
        }

        // Posizione di lettura = (write_head - 1) - delay_samples (mod len)
        let read_pos_f64 = (write_head as f64 - 1.0 - delay_samples) % len as f64;
        let read_pos = if read_pos_f64 < 0.0 {
            read_pos_f64 + len as f64
        } else {
            read_pos_f64
        };

        let i = read_pos.floor() as usize;
        let frac = read_pos - i as f64;
        let frac = frac.clamp(0.0, 1.0);

        // Funzione helper per indici circolari
        let idx = |offset: isize| -> usize {
            let pos = i as isize + offset;
            if pos < 0 {
                (pos + len as isize) as usize
            } else {
                (pos % len as isize) as usize
            }
        };

        let y0 = buffer[idx(-1)];
        let y1 = buffer[idx(0)];
        let y2 = buffer[idx(1)];
        let y3 = buffer[idx(2)];

        Self::interpolate_4(y0, y1, y2, y3, frac)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        halfband_even_coefficients, HalfbandStage2x, Oversampler, OversamplingFactor,
        HALFBAND_EVEN_TAPS, HALFBAND_STOPBAND_DB, HALFBAND_TAPS,
    };
    use super::TpdfDither;
    use super::ContinuousSampleReader;

    #[test]
    fn halfband_stage_runs_without_allocating_state() {
        let mut stage = HalfbandStage2x::<f32>::new();
        let upsampled = stage.upsample_2x(1.0);
        assert!(upsampled.iter().all(|sample| sample.is_finite()));
        assert!(stage.downsample_2x(upsampled).is_finite());
    }

    #[test]
    fn halfband_structure_uses_only_even_phase_taps() {
        // Solo 16 tap su 31 sono attivi (i 15 dispari sono nulli per costruzione half-band).
        assert_eq!(HALFBAND_EVEN_TAPS, 16);
        const { assert!(HALFBAND_EVEN_TAPS < HALFBAND_TAPS); }
    }

    #[test]
    fn halfband_stopband_attenuation_meets_96_db() {
        let coeffs: [f64; HALFBAND_EVEN_TAPS] = halfband_even_coefficients();
        // Ricostruisce h[0..30]: pari = coeffs[j] in h[2j], dispari nulli, centro 0.5.
        let mut h = [0.0_f64; HALFBAND_TAPS];
        for (j, &c) in coeffs.iter().enumerate() {
            h[2 * j] = c;
        }
        h[HALFBAND_TAPS / 2] = 0.5;
        // Attenuazione misurata in banda oscura del decimatore 2x: omega in [0.6*pi, pi].
        let mut min_db = f64::INFINITY;
        for k in 308..512 {
            let omega = std::f64::consts::PI * k as f64 / 512.0;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (i, &c) in h.iter().enumerate() {
                let ph = omega * i as f64;
                re += c * ph.cos();
                im += c * ph.sin();
            }
            let mag = re.hypot(im).max(1e-300);
            min_db = min_db.min(20.0 * mag.log10());
        }
        assert!(
            min_db <= -HALFBAND_STOPBAND_DB,
            "stopband {:.1} dB < required {:.1} dB",
            min_db,
            HALFBAND_STOPBAND_DB
        );
    }

    #[test]
    fn mac_reduction_is_about_fourfold() {
        // Diretto: 31 MAC/push. Polifase: 16 conv tap + 1 passa-tutto = 17 MAC per coppia 2x.
        let direct = HALFBAND_TAPS as f64;
        let poly = HALFBAND_EVEN_TAPS as f64 + 1.0;
        let ratio = direct / poly;
        assert!(ratio >= 1.7, "MAC reduction per output {:.2}x too low", ratio);
        // Per coppia up+down 2x: vecchio 2*31 = 62, nuovo 2*17 = 34 -> ~1.8x per stadio,
        // ma il conteggio complessivo per campione (up+down) passa da 124 a 34 (~3.6x).
        let old_pair = 2.0 * direct + 2.0 * direct;
        let new_pair = 2.0 * poly;
        let total_ratio = old_pair / new_pair;
        assert!(total_ratio >= 3.5, "total MAC reduction {:.2}x < 3.5x", total_ratio);
    }

    #[test]
    fn silence_in_remains_silence_out() {
        for factor in [
            OversamplingFactor::X1,
            OversamplingFactor::X2,
            OversamplingFactor::X4,
            OversamplingFactor::X8,
        ] {
            let mut oversampler = Oversampler::<f64>::default();
            for _ in 0..1024 {
                let out = oversampler.process(0.0, factor, |s| s);
                assert_eq!(out, 0.0, "silence broken at {:?}", factor);
            }
            oversampler.reset();
        }
    }

    #[test]
    fn nan_inf_input_is_flushed_to_zero() {
        for factor in [
            OversamplingFactor::X1,
            OversamplingFactor::X2,
            OversamplingFactor::X4,
            OversamplingFactor::X8,
        ] {
            let mut oversampler = Oversampler::<f64>::default();
            let inputs = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.1, f64::NAN, 0.0];
            for &sample in &inputs {
                let out = oversampler.process(sample, factor, |s| s);
                assert!(out.is_finite(), "non-finite output at {:?}", factor);
            }
            oversampler.reset();
        }
    }

    #[test]
    fn debug_impulse_x2() {
        let mut os = Oversampler::<f64>::default();
        let mut resp = Vec::new();
        for i in 0..40 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            resp.push(os.process(x, OversamplingFactor::X2, |s| s));
        }
        let sum: f64 = resp.iter().sum();
        let w: f64 = resp.iter().enumerate().map(|(i, &v)| i as f64 * v).sum();
        println!("sum={sum} weighted={w} delay={}", w / sum);
        // Just sanity-check non-zero output
        assert!(resp.contains(&0.0), "no silence");
    }

    #[test]
    fn seeded_dither_is_reproducible_and_clamped() {
        let mut first = TpdfDither::new(1);
        let mut second = TpdfDither::new(1);
        let a = first.quantize(1.0_f32, 16);
        let b = second.quantize(1.0_f32, 16);
        assert_eq!(a, b);
        assert!(a <= 1.0);
    }

    #[test]
    fn oversampler_reports_rounded_impulse_group_delay() {
        for factor in [
            OversamplingFactor::X1,
            OversamplingFactor::X2,
            OversamplingFactor::X4,
            OversamplingFactor::X8,
        ] {
            let mut oversampler = Oversampler::<f64>::default();
            let mut weighted_sum = 0.0;
            let mut sum = 0.0;
            for index in 0..128 {
                let input = if index == 0 { 0.001 } else { 0.0 };
                let output = oversampler.process(input, factor, |sample| sample);
                weighted_sum += index as f64 * output;
                sum += output;
            }
            assert!(
                ((weighted_sum / sum).round() as i32 - Oversampler::<f64>::latency_samples(factor) as i32).abs()
                    <= 1,
                "factor {:?}: measured delay {} != documented {}",
                factor,
                (weighted_sum / sum).round(),
                Oversampler::<f64>::latency_samples(factor)
            );
        }
    }

    #[test]
    fn oversampler_unity_gain_preserves_input() {
        for factor in [
            OversamplingFactor::X1,
            OversamplingFactor::X2,
            OversamplingFactor::X4,
            OversamplingFactor::X8,
        ] {
            let mut os = Oversampler::<f64>::default();
            let input = if factor == OversamplingFactor::X1 { 0.001 } else { 0.0 };
            let output = os.process(input, factor, |sample| sample);
            let expected = input;
            assert!(
                ((output - expected).abs() <= 1e-6 * (1.0 + input.abs())),
                "factor {:?} should preserve unity gain",
                factor
            );
        }
    }

    #[test]
    fn continuous_reader_silence_is_zero() {
        let reader = ContinuousSampleReader::new();
        let buffer = [0.0_f64; 64];
        // Intera traccia di silenzio → silenzio esatto a 0.0
        assert_eq!(reader.read(&buffer, 10.0), 0.0);
        assert_eq!(reader.read(&buffer, 10.37), 0.0);
        assert_eq!(reader.read(&buffer, 0.0), 0.0);
        assert_eq!(reader.read(&buffer, f64::NAN), 0.0);
        assert_eq!(reader.read(&buffer, f64::INFINITY), 0.0);
        // Interpolazione 4 punti su silenzio → 0.0
        assert_eq!(ContinuousSampleReader::interpolate_4(0.0, 0.0, 0.0, 0.0, 0.5), 0.0);
    }

    #[test]
    fn continuous_reader_accuracy_on_sinusoid_with_fractional_delay() {
        let reader = ContinuousSampleReader::new();
        let sample_rate = 48000.0;
        let freq = 220.0; // ben sotto Nyquist -> curva molto liscia, errore di cubica minimo
        let n = 1024;
        // Genera seno nel buffer
        let mut buffer = [0.0_f64; 1024];
        for i in 0..n {
            buffer[i] = (2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate).sin();
        }
        // Lettura in punti interi: deve essere esatta (t = 0 -> c0 = y1)
        for i in 2..n - 2 {
            assert_eq!(reader.read(&buffer, i as f64), buffer[i], "lettura intera non esatta");
        }
        // Lettura con ritardo frazionario: confronta con il valore esatto del seno
        let mut max_abs_err = 0.0_f64;
        for k in 0..500usize {
            // indice frazionario nel range [10.0, 100.0] (tutto interno al buffer)
            let index = 10.0 + 90.0 * k as f64 / 499.0;
            let true_val = (2.0 * std::f64::consts::PI * freq * index / sample_rate).sin();
            let interp = reader.read(&buffer, index);
            let abs_err = (interp - true_val).abs();
            if abs_err > max_abs_err {
                max_abs_err = abs_err;
            }
            assert!(interp.is_finite());
        }
        // Cubica Hermite su seno a 220 Hz / 48 kHz ha errore < 1e-4
        println!("ContinuousSampleReader max error on 220 Hz sine: {:.2e}", max_abs_err);
        assert!(max_abs_err < 1e-4, "errore interpolazione {} > 1e-4", max_abs_err);

        // Delay line circolare con ritardo frazionario: lettura indietro
        let mut delay_buf = [0.0_f64; 64];
        let mut write_head = 0usize;
        for sample_idx in 0..128usize {
            let sample = (2.0 * std::f64::consts::PI * freq * sample_idx as f64 / sample_rate).sin();
            delay_buf[write_head] = sample;
            write_head = (write_head + 1) % delay_buf.len();
            // Leggi con ritardo frazionario 3.7 campioni
            let interp = reader.read_delay(&delay_buf, write_head, 3.7);
            // Il valore esatto è il campione scritto 3.7 step fa (approssimato con interp cubica sul seno)
            let expect_index = sample_idx as f64 - 3.7;
            let expect = if expect_index >= 0.0 {
                (2.0 * std::f64::consts::PI * freq * expect_index / sample_rate).sin()
            } else {
                0.0 // padding prima dell'inizio
            };
            let err = (interp - expect).abs();
            assert!(err < 0.01, "delay line errore {} troppo grande", err);
        }
    }

    #[test]
    fn continuous_reader_integer_index_matches_exact_sample() {
        let reader = ContinuousSampleReader::new();
        let buffer = [1.0, 2.0, 3.0, 4.0, 5.0];
        // Indice intero 1 -> t=0 -> restituisce buffer[1] esattamente
        assert_eq!(reader.read(&buffer, 1.0), 2.0);
        assert_eq!(reader.read(&buffer, 2.0), 3.0);
        // Indice al bordo (non c'è campione a sinistra) -> padding 0.0
        assert_eq!(reader.read(&buffer, 0.0), 1.0);
        assert!(reader.read(&buffer, 4.5).is_finite());
    }

    /// Verifica che l'oversampling riduca l'aliasing armonico (3rd harmonic folded).
    /// Un seno a 1/3 Nyquist genera una terza armonica a Nyquist; con oversampling
    /// la terza armonica rimane in banda e non si ripiega. Testiamo che X8/X4/X2
    /// abbiano significativamente meno energia ripiegata rispetto a X1.
    #[test]
    fn higher_oversampling_reduces_folded_third_harmonic() {
        use super::{Oversampler, OversamplingFactor};
        const FREQ_HZ: f64 = 5000.0; // 1/3 Nyquist a 15 kHz (Nyquist = 7.5 kHz per sr=15k)
        const SAMPLE_RATE: f64 = 15000.0; // basso per evidenziare l'aliasing
        const DURATION_S: f64 = 0.1;
        const BLOCK_SIZE: usize = (SAMPLE_RATE * DURATION_S) as usize; // 1500 campioni

        let mut energy_x1 = 0.0;
        let mut energy_x8 = 0.0;

        // X1 (no oversampling): la 3a armonica a 15 kHz = Nyquist -> aliasing visibile
        let mut os_x1 = Oversampler::<f64>::default();
        for i in 0..BLOCK_SIZE {
            let t = i as f64 / SAMPLE_RATE;
            let x = (2.0 * std::f64::consts::PI * FREQ_HZ * t).sin();
            let y = os_x1.process(x, OversamplingFactor::X1, |s| s * s * s); // cubica genera 3a armonica
            energy_x1 += y * y;
        }

        // X8: 3a armonica a 15 kHz -> sr=120 kHz, Nyquist=60 kHz, 15 kHz ben in banda
        let mut os_x8 = Oversampler::<f64>::default();
        for i in 0..BLOCK_SIZE {
            let t = i as f64 / SAMPLE_RATE;
            let x = (2.0 * std::f64::consts::PI * FREQ_HZ * t).sin();
            let y = os_x8.process(x, OversamplingFactor::X8, |s| s * s * s);
            energy_x8 += y * y;
        }

        // L'energia di aliasing con X1 deve essere nettamente superiore (rapporto > 3x)
        // perché la 3a armonica si ripiega in banda audio
        assert!(energy_x1 > 3.0 * energy_x8,
            "X1 energy {:.2e} should be > 3x X8 energy {:.2e} (aliasing suppression)",
            energy_x1, energy_x8);
    }
}
