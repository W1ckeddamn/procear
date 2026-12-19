//! Prints the peak and RMS level of one application every 0.5 s for 5 s.
//! Usage: cargo run --example levels -- <PID or process name>

use std::time::{Duration, Instant};

use procear::{Capture, CaptureConfig, Meter, resolve_pid, to_db};

fn main() -> Result<(), procear::Error> {
    let target = std::env::args().nth(1).unwrap_or_else(|| "chrome".to_string());
    let pid = resolve_pid(&target)?;
    let mut cap = Capture::start(CaptureConfig { pid, exclude: false })?;
    let mut meter = Meter::new();
    let start = Instant::now();
    let mut next = Duration::from_millis(500);
    while next <= Duration::from_secs(5) {
        // Waits up to 100 ms (may return earlier); empty = no complete frame was ready.
        meter.push(&cap.read(100)?);
        if start.elapsed() >= next {
            let (peak, rms) = meter.take();
            println!("пик {:6.1} дБ, RMS {:6.1} дБ", to_db(peak), to_db(rms));
            next += Duration::from_millis(500);
        }
    }
    cap.stop()
}
