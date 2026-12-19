//! Records one application into a float32 WAV file.
//! Usage: cargo run --example capture_to_wav -- <PID or process name> [seconds] [file.wav]
//! Needs the `wav` feature (on by default).

use std::time::{Duration, Instant};

use procear::{CHANNELS, Capture, CaptureConfig, SAMPLE_RATE, resolve_pid};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let target = args.next().ok_or("укажите PID или имя процесса")?;
    let seconds: f64 = args.next().map(|s| s.parse()).transpose()?.unwrap_or(3.0);
    let limit = Duration::try_from_secs_f64(seconds)?;
    let path = args.next().unwrap_or_else(|| "example.wav".to_string());

    let pid = resolve_pid(&target)?;
    let mut cap = Capture::start(CaptureConfig { pid, exclude: false })?;
    let spec = hound::WavSpec {
        channels: CHANNELS,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut wav = hound::WavWriter::create(&path, spec)?;

    let mut frames = 0usize;
    let start = Instant::now();
    while start.elapsed() < limit {
        let samples = match cap.read(100) {
            Ok(s) => s,
            Err(e) => {
                // Close the file properly so the audio recorded so far stays readable.
                wav.finalize()?;
                return Err(e.into());
            }
        };
        for s in &samples {
            // On a write error the file is left unfinished (its header may be wrong).
            wav.write_sample(*s)?;
        }
        frames += samples.len() / CHANNELS as usize;
    }
    cap.stop()?;
    wav.finalize()?;
    println!("{path}: {frames} кадров ({:.2} с звука)", frames as f64 / SAMPLE_RATE as f64);
    Ok(())
}
