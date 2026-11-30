//! Dynamics processing module
#![forbid(unsafe_code)]

#[inline(always)]
fn sanitize(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() { 0.0 } else { x }
}

/// RMS detector with configurable window.
#[derive(Debug, Clone)]
pub struct RmsDetector {
    window: usize,
    buffer: Vec<f64>,
    sum: f64,
    idx: usize,
}

impl Default for RmsDetector {
    fn default() -> Self {
        Self::new(1)
    }
}

impl RmsDetector {
    pub fn new(window: usize) -> Self {
        Self {
            window: window.max(1),
            buffer: vec![0.0; window.max(1)],
            sum: 0.0,
            idx: 0,
        }
    }

    pub fn process(&mut self, sample: f64) -> f64 {
        let s = sanitize(sample);
        if s == 0.0 {
            return 0.0;
        }
        let old = self.buffer[self.idx];
        self.sum -= old * old;
        let val = s * s;
        self.sum += val;
        self.buffer[self.idx] = s;
        self.idx = (self.idx + 1) % self.window;
        let rms = (self.sum / self.window as f64).sqrt();
        sanitize(rms)
    }

    pub fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.sum = 0.0;
        self.idx = 0;
    }
}

/// Peak detector with hold.
pub struct PeakDetector {
    hold: usize,
    peak: f64,
    count: usize,
}

impl PeakDetector {
    pub fn new(hold: usize) -> Self {
        Self { hold, peak: 0.0, count: 0 }
    }

    pub fn process(&mut self, sample: f64) -> f64 {
        let s = sanitize(sample).abs();
        if s > self.peak {
            self.peak = s;
            self.count = self.hold;
        } else if self.count > 0 {
            self.count -= 1;
        }
        if self.count == 0 {
            self.peak = 0.0;
        }
        self.peak
    }

    pub fn reset(&mut self) {
        self.peak = 0.0;
        self.count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_detector_empty_buffer() {
        let mut d = RmsDetector::new(4);
        assert_eq!(d.process(0.0), 0.0);
        // Con finestra 4 e un singolo campione 1.0: RMS = sqrt(1/4) = 0.5
        assert_eq!(d.process(1.0), 0.5);
    }

    #[test]
    fn peak_detector_hold() {
        let mut p = PeakDetector::new(2);
        assert_eq!(p.process(0.5), 0.5);
        // Dopo il primo campione, il picco resta in hold finché count non arriva a 0
        assert_eq!(p.process(0.0), 0.5);
    }
}
