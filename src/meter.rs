/// Linear amplitude to dBFS; near-silence maps to -120.0.
pub fn to_db(amp: f32) -> f32 {
    if amp <= 1e-6 {
        -120.0
    } else {
        20.0 * amp.log10()
    }
}

/// Text bar: maps -60..0 dB onto 0..width `#`, remainder `.`; always `width` chars.
pub fn bar(db: f32, width: usize) -> String {
    let frac = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
    let filled = ((frac * width as f32).round() as usize).min(width);
    let mut s = "#".repeat(filled);
    s.push_str(&".".repeat(width - filled));
    s
}

/// Running peak / RMS accumulator.
#[derive(Debug, Default)]
pub struct Meter {
    peak: f32,
    sum_sq: f64,
    count: u64,
}

impl Meter {
    /// An empty meter (peak 0, no samples).
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds samples. Takes interleaved samples as they come from `Capture::read`; the peak and
    /// RMS are computed over all channels together, not per channel.
    pub fn push(&mut self, samples: &[f32]) {
        for &s in samples {
            self.peak = self.peak.max(s.abs());
            self.sum_sq += (s as f64) * (s as f64);
        }
        self.count += samples.len() as u64;
    }

    /// Returns `(peak, rms)` as linear amplitudes (use [`to_db`] for dBFS) and resets the meter.
    /// With no samples pushed since the last reset, returns `(0.0, 0.0)`.
    pub fn take(&mut self) -> (f32, f32) {
        let rms = if self.count == 0 {
            0.0
        } else {
            (self.sum_sq / self.count as f64).sqrt() as f32
        };
        let out = (self.peak, rms);
        *self = Self::default();
        out
    }
}

/// Little-endian f32 decode; a trailing partial 4-byte group is ignored.
pub(crate) fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_db_values() {
        assert_eq!(to_db(1.0), 0.0);
        assert!((to_db(0.5) + 6.0206).abs() < 0.01);
        assert_eq!(to_db(0.0), -120.0);
    }

    #[test]
    fn bar_widths() {
        let b = bar(-60.0, 30);
        assert_eq!(b.chars().count(), 30);
        assert_eq!(b.matches('#').count(), 0);
        assert_eq!(bar(0.0, 30).matches('#').count(), 30);
        assert_eq!(bar(-200.0, 30).chars().count(), 30);
        assert_eq!(bar(10.0, 30).chars().count(), 30);
    }

    #[test]
    fn bar_mid_range() {
        assert_eq!(bar(-30.0, 30).matches('#').count(), 15);
    }

    #[test]
    fn meter_peak_rms_and_reset() {
        let mut m = Meter::new();
        m.push(&[0.5, -1.0]);
        let (peak, rms) = m.take();
        assert_eq!(peak, 1.0);
        assert!((rms - 0.7906).abs() < 0.01);
        assert_eq!(m.take(), (0.0, 0.0));
    }

    #[test]
    fn bytes_to_f32_ignores_partial() {
        assert_eq!(bytes_to_f32(&[0, 0, 0x80, 0x3f, 1, 2]), vec![1.0]);
    }
}
