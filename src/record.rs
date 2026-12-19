//! `record` command of the CLI: sinks, meter line and summary on top of `procear::Capture`.

use std::error::Error;
use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use procear::{CHANNELS, Capture, CaptureConfig, Meter, SAMPLE_RATE, bar, f32_to_i16, to_db};

const METER_EVERY: Duration = Duration::from_millis(200);
/// Longest wait for audio per loop turn, so Ctrl+C, `-d` and the meter stay responsive.
const READ_TIMEOUT_MS: u32 = 200;

/// Sample format of the WAV file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WavFormat {
    /// 32-bit float (WAVE_FORMAT_EXTENSIBLE header).
    Float32,
    /// 16-bit integer PCM (plain WAVE_FORMAT_PCM header).
    Pcm16,
}

pub enum Sink {
    Wav(String, WavFormat),
    Stdout,
    None,
}

pub struct Options {
    pub pid: u32,
    pub exclude: bool,
    pub sink: Sink,
    pub duration: Option<Duration>,
}

pub struct Summary {
    /// Audio actually written (or metered, with no file): frames / 48000.
    pub seconds: f64,
    pub peak_db: f32,
}

/// Elapsed-time label for the meter line: `[ 3.2/10.0 с]` with a limit, `[ 3.2 с]` without.
pub fn elapsed_label(elapsed: f64, limit: Option<f64>) -> String {
    match limit {
        Some(l) => format!("[{elapsed:4.1}/{l:.1} с]"),
        None => format!("[{elapsed:4.1} с]"),
    }
}

enum Out {
    Wav(hound::WavWriter<io::BufWriter<std::fs::File>>, WavFormat),
    Stdout(io::Stdout),
    None,
}

impl Out {
    /// Writes whole frames. Returns Ok(false) when the stdout reader went away.
    fn write(&mut self, samples: &[f32]) -> Result<bool, Box<dyn Error>> {
        match self {
            Out::Wav(w, fmt) => {
                let r = match fmt {
                    WavFormat::Float32 => samples.iter().try_for_each(|&s| w.write_sample(s)),
                    WavFormat::Pcm16 => {
                        samples.iter().try_for_each(|&s| w.write_sample(f32_to_i16(s)))
                    }
                };
                r.map_err(|e| format!("ошибка записи WAV: {e}"))?;
                Ok(true)
            }
            Out::Stdout(s) => {
                let bytes: Vec<u8> = samples.iter().flat_map(|x| x.to_le_bytes()).collect();
                let r = s.write_all(&bytes).and_then(|_| s.flush());
                match r {
                    Ok(()) => Ok(true),
                    Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(false),
                    Err(e) => Err(format!("ошибка записи в stdout: {e}").into()),
                }
            }
            Out::None => Ok(true),
        }
    }

    fn finish(self) -> Result<(), Box<dyn Error>> {
        if let Out::Wav(w, _) = self {
            w.finalize()
                .map_err(|e| format!("не удалось завершить WAV-файл: {e}"))?;
        }
        Ok(())
    }
}

fn meter_line(peak: f32, rms: f32, time: &str) {
    let (p, r) = (to_db(peak), to_db(rms));
    eprint!("\r{time} пик {p:7.1} дБ [{}]  RMS {r:7.1} дБ ", bar(p, 30));
    let _ = io::stderr().flush();
}

fn open_sink(sink: &Sink) -> Result<Out, Box<dyn Error>> {
    Ok(match sink {
        Sink::Wav(path, fmt) => {
            let (bits_per_sample, sample_format) = match fmt {
                WavFormat::Float32 => (32, hound::SampleFormat::Float),
                WavFormat::Pcm16 => (16, hound::SampleFormat::Int),
            };
            let spec = hound::WavSpec {
                channels: CHANNELS,
                sample_rate: SAMPLE_RATE,
                bits_per_sample,
                sample_format,
            };
            let w = hound::WavWriter::create(path, spec)
                .map_err(|e| format!("не удалось создать файл «{path}»: {e}"))?;
            Out::Wav(w, *fmt)
        }
        Sink::Stdout => Out::Stdout(io::stdout()),
        Sink::None => Out::None,
    })
}

pub fn run(opts: Options, stop: Arc<AtomicBool>) -> Result<Summary, Box<dyn Error>> {
    let mut cap = Capture::start(CaptureConfig { pid: opts.pid, exclude: opts.exclude })?;

    // Open the sink only after the stream has started, so a failed start leaves no file behind
    // (and does not truncate an existing one). On failure `cap` is dropped, which stops it.
    let mut out = open_sink(&opts.sink)?;

    let start = Instant::now();
    let mut meter = Meter::new();
    let mut overall_peak = 0.0f32;
    let mut last_meter = Instant::now();
    let limit = opts.duration;
    let limit_secs = limit.map(|l| l.as_secs_f64());
    let mut frames_written: u64 = 0;

    let result: Result<(), Box<dyn Error>> = (|| {
        loop {
            // Everything that is ready; if nothing is, waits up to READ_TIMEOUT_MS.
            // Silence produces no data: an empty read is normal, keep recording.
            let samples = cap.read(READ_TIMEOUT_MS)?;
            if !samples.is_empty() {
                meter.push(&samples);
                if !out.write(&samples)? {
                    return Ok(()); // stdout reader closed the pipe
                }
                frames_written += (samples.len() / CHANNELS as usize) as u64;
            }
            if last_meter.elapsed() >= METER_EVERY {
                let (p, r) = meter.take();
                overall_peak = overall_peak.max(p);
                meter_line(p, r, &elapsed_label(start.elapsed().as_secs_f64(), limit_secs));
                last_meter = Instant::now();
            }
            // Checked after reading, so packets already delivered are not lost.
            if stop.load(Ordering::SeqCst) || limit.is_some_and(|l| start.elapsed() >= l) {
                return Ok(());
            }
        }
    })();

    let seconds = frames_written as f64 / SAMPLE_RATE as f64;
    let (p, _) = meter.take();
    overall_peak = overall_peak.max(p);
    eprintln!();
    let stopped = cap.stop();
    let finished = out.finish();
    result?;
    finished?;
    stopped?;
    Ok(Summary { seconds, peak_db: to_db(overall_peak) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elapsed_label_formats() {
        assert_eq!(elapsed_label(3.2, Some(10.0)), "[ 3.2/10.0 с]");
        assert_eq!(elapsed_label(3.2, None), "[ 3.2 с]");
        assert_eq!(elapsed_label(125.04, None), "[125.0 с]");
    }
}
