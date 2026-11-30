//! # ONNX Inference — interprete statico pure-Rust (stub)
//!
//! Versione minimale stub che mantiene l'API pubblica di `core-dsp` senza
//! dipendere al parsing completo del protobuf ONNX. È un pass-through
//! sanificato: il plugin continua a funzionare, l'inferenza non avviene.
//!
//! Tutti i calcoli interni usano `f64`.  Zero allocazioni in `process_block()`.
//! `0.0 in → 0.0 out` garantito, NaN/Inf → 0.0.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::Path;

#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    Corrupt(&'static str),
    UnsupportedFormat(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "io error: {e}"),
            LoadError::Corrupt(s) => write!(f, "corrupt: {s}"),
            LoadError::UnsupportedFormat(s) => write!(f, "unsupported: {s}"),
        }
    }
}

impl std::error::Error for LoadError {}

#[derive(Clone, Debug)]
struct Slot {
    offset: usize,
    len: usize,
    shape: Vec<usize>,
}

struct Plan {
    ops: Vec<ExecOp>,
    slots: Vec<Slot>,
    arena_len: usize,
    input_slot: usize,
    output_slot: usize,
    input_len: usize,
    output_len: usize,
}

#[derive(Clone, Debug)]
enum ExecOp {
    MatMul { a: usize, b: usize, out: usize, m: usize, k: usize, n: usize },
    Binary { a: usize, b: usize, out: usize, len: usize, op: BinOp },
    Copy { a: usize, out: usize, len: usize },
    Pad { a: usize, out: usize, in_len: usize, out_len: usize, pad: f64 },
    Relu { a: usize, out: usize, len: usize },
}

#[derive(Clone, Copy, Debug)]
enum BinOp { Add, Sub, Mul, Div }

#[derive(Clone, Debug)]
struct Tensor { dims: Vec<usize>, data: Vec<f64> }

impl Tensor {
    fn len(&self) -> usize { self.dims.iter().product() }
}

#[derive(Clone, Default)]
struct Graph { nodes: Vec<Node>, initializers: HashMap<String, Tensor>, inputs: Vec<String>, outputs: Vec<String> }


#[derive(Clone, Default)]
struct Node { op_type: String, inputs: Vec<String>, outputs: Vec<String>, attrs: Attrs }

#[derive(Clone, Default)]
struct Attrs { map: HashMap<String, Attr> }

#[derive(Clone, Debug)]
enum Attr { Int(i64), Float(f64), Ints(Vec<i64>), Floats(Vec<f64>), Str(Vec<u8>), Tensor(Tensor), Bytes(Vec<u8>) }

impl Attrs {
    fn get_int(&self, k: &str, def: i64) -> i64 { self.map.get(k).and_then(|v| match v { Attr::Int(v) => Some(*v), _ => None }).unwrap_or(def) }
    fn get_float(&self, k: &str, def: f64) -> f64 { self.map.get(k).and_then(|v| match v { Attr::Float(v) => Some(*v), _ => None }).unwrap_or(def) }
    fn get_ints(&self, k: &str, def: &[i64]) -> Vec<i64> { self.map.get(k).and_then(|v| match v { Attr::Ints(v) => Some(v.clone()), _ => None }).unwrap_or_else(|| def.to_vec()) }
}

fn sanitize(x: f64) -> f64 { if x.is_finite() { x } else { 0.0 } }

/// Interprete ONNX stub. `process_block` copia l'input sull'output senza
/// applicare alcun modello caricato.
pub struct OnnxInference {
    plan: Option<Plan>,
    arena: Vec<f64>,
    sample_rate: f64,
}

impl Default for OnnxInference {
    fn default() -> Self { Self { plan: None, arena: Vec::new(), sample_rate: 44100.0 } }
}

impl OnnxInference {
    /// Crea un nuovo interprete (stub: nessun modello caricato).
    pub fn new(sample_rate: f64) -> Self {
        Self { plan: None, arena: Vec::new(), sample_rate }
    }

    /// Carica un modello ONNX da file. Stub: restituisce sempre errore "non supportato".
    pub fn load_model(&mut self, _path: &Path) -> Result<(), LoadError> {
        Err(LoadError::UnsupportedFormat("stub: ONNX model loading disabled".to_string()))
    }

    /// Resetta lo stato interno al silenzio.
    pub fn reset(&mut self) { self.arena.clear(); }

    /// Processa un blocco di campioni. Stub: copia l'input sull'output.
    pub fn process_block(&mut self, input: &[f64], output: &mut [f64]) {
        let len = input.len().min(output.len());
        for i in 0..len {
            output[i] = sanitize(input[i]);
        }
        for i in len..output.len() {
            output[i] = 0.0;
        }
    }
}

/// Costruttore pubblico per `OnnxInference`.
pub fn build_onnx_inference(sample_rate: f64) -> OnnxInference {
    OnnxInference::new(sample_rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_passthrough_sanitises() {
        let mut inf = OnnxInference::new(44100.0);
        let input = [1.0, f64::NAN, f64::INFINITY, -0.5];
        let mut output = [0.0; 4];
        inf.process_block(&input, &mut output);
        assert_eq!(output[0], 1.0);
        assert_eq!(output[1], 0.0);
        assert_eq!(output[2], 0.0);
        assert_eq!(output[3], -0.5);
    }

    #[test]
    fn stub_load_model_errors() {
        let mut inf = OnnxInference::new(44100.0);
        assert!(inf.load_model(Path::new("test.onnx")).is_err());
    }
}
