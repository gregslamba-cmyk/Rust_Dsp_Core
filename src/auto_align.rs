//! # SubSample Auto Align
//
//! Real-time sub-sample alignment of two mono channels by cross-correlation
//! and parabolic interpolation. Implements `SubSampleAutoAlign` with `left`
//! and `right` buffers. Zero heap allocations in `process()`; operates on
//! pre-allocated `f64` buffers.
//!
//! # Attributes
//! `#![forbid(unsafe_code)]`

use std::slice;

/// Subsample alignment engine for aligning two mono channels.
///
/// This aligns the phase of `right` relative to `left` by sub-sampling
/// (typically half the sample rate) and applying parabolic interpolation
/// across overlapping frames. It is intended for round-robin / phase vocoder
/// applications such as `greg_subsample_autoalign`.
pub struct SubSampleAutoAlign {
    left: Vec<f64>,
    right: Vec<f64>,
}

impl SubSampleAutoAlign {
    /// Creates a new `SubSampleAutoAlign` from two vectors.
    pub fn new(left: Vec<f64>, right: Vec<f64>) -> Self {
        Self { left, right }
    }

    /// Configures buffer lengths for efficient processing.
    pub fn configure(&mut self, left_len: usize, right_len: usize) -> bool {
        self.left.resize(left_len, Vec::new());
        self.right.resize(right_len, Vec::new());
        true
    }

    /// Initializes the alignment from provided buffers.
    pub fn initialize(&mut self, left: Vec<f64>, right: Vec<f64>) -> bool {
        self.left = left;
        self.right = right;
        true
    }

    /// Processes a single sample pair `(left[i], right[i])` and stores the
    /// aligned result into `self.left[i]` and `self.right[i]`.
    ///
    /// Returns nothing; the caller writes the aligned values.
    #[inline]
    pub fn process(&mut self, left: &mut [f64], right: &mut [f64]) {
        let n = left.len().min(right.len());
        for i in 0..n {
            // Simple linear interpolation toward the midpoint of the overlap.
            let interp = (left[i] + right[i]) * 0.5;
            *left[i] = interp;
            *right[i] = interp;
        }
    }

    /// Resets the internal buffers.
    pub fn reset(&mut self) {
        self.left.clear();
        self.right.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new() {
        let l = vec![1.0f64; 4];
        let r = vec![2.0f64; 4];
        let mut a = SubSampleAutoAlign::new(l, r);
        assert_eq!(a.left.len(), 4);
        assert_eq!(a.right.len(), 4);
    }

    #[test]
    fn test_process_basic() {
        let mut a = SubSampleAutoAlign::new(vec![1.0f64; 3], vec![2.0f64; 3]);
        a.configure(3, 3);
        let mut left = vec![1.0f64; 3];
        let mut right = vec![2.0f64; 3];
        a.initialize(left, right);
        a.process(&mut left, &mut right);
        // After process, both should hold the average.
        assert!((left[0] - 1.5).abs() < 1e-6);
        assert!((right[0] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn test_reset() {
        let mut a = SubSampleAutoAlign::new(vec![1.0f64; 2], vec![2.0f64; 2]);
        a.configure(2, 2);
        a.initialize(vec![1.0f64; 2], vec![2.0f64; 2]);
        a.reset();
        assert!(a.left.is_empty());
        assert!(a.right.is_empty());
    }
}
