//! Capture the audio of a single Windows application (WASAPI process loopback).
//!
//! Needs Windows 11 (build 20348 or newer). Audio comes as interleaved stereo `f32` samples
//! at [`SAMPLE_RATE`] Hz ([`CHANNELS`] channels: L, R, L, R, ...). Error messages are in Russian,
//! the same text the `procear` command-line tool prints.
//!
//! # Threads
//!
//! [`Capture`] initializes COM (multithreaded apartment) on the calling thread and keeps COM
//! objects that belong to that thread. Create it, call [`Capture::read`] and drop or stop it on
//! one thread; it is neither `Send` nor `Sync`. If the thread already uses COM in a
//! single-threaded apartment, [`Capture::start`] returns an error. COM is not uninitialized when
//! the capture ends.
//!
//! # Example
//!
//! Peak level of a process for about one second:
//!
//! ```no_run
//! use std::time::{Duration, Instant};
//! use procear::{Capture, CaptureConfig, Meter, resolve_pid, to_db};
//!
//! fn main() -> Result<(), procear::Error> {
//!     let pid = resolve_pid("chrome")?;
//!     let mut cap = Capture::start(CaptureConfig { pid, exclude: false })?;
//!     let mut meter = Meter::new();
//!     let start = Instant::now();
//!     while start.elapsed() < Duration::from_secs(1) {
//!         // Waits up to 100 ms, possibly less; empty = no complete frame was ready.
//!         let samples = cap.read(100)?;
//!         meter.push(&samples);
//!     }
//!     cap.stop()?;
//!     let (peak, rms) = meter.take();
//!     println!("пик {:.1} дБ, RMS {:.1} дБ", to_db(peak), to_db(rms));
//!     Ok(())
//! }
//! ```
//!
//! Helpers that need no audio:
//!
//! ```
//! use procear::{Meter, bar, f32_to_i16, to_db};
//!
//! let mut m = Meter::new();
//! m.push(&[0.5, -0.5]);
//! let (peak, _rms) = m.take();
//! assert!((to_db(peak) + 6.02).abs() < 0.01);
//! assert_eq!(bar(to_db(peak), 10), "#########.");
//! assert_eq!(f32_to_i16(1.0), 32767);
//! ```
//!
//! [`Capture`] cannot be sent to another thread:
//!
//! ```compile_fail
//! fn needs_send<T: Send>() {}
//! needs_send::<procear::Capture>();
//! ```

mod capture;
mod meter;
mod procs;

use std::fmt;

pub use capture::{CHANNELS, Capture, CaptureConfig, SAMPLE_RATE, f32_to_i16};
pub use meter::{Meter, bar, to_db};

/// Error with a human-readable message (in Russian).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    msg: String,
}

impl Error {
    pub(crate) fn new(msg: impl Into<String>) -> Self {
        Self { msg: msg.into() }
    }

    /// The message, the same text as `Display`.
    pub fn message(&self) -> &str {
        &self.msg
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for Error {}

/// Running processes grouped by name: `(name, sorted pids)`, sorted by name.
///
/// `filter` keeps names that contain this substring, case-insensitively.
pub fn list_processes(filter: Option<&str>) -> Result<Vec<(String, Vec<u32>)>, Error> {
    procs::list(filter)
}

/// Turns a PID or a process name into a PID.
///
/// A number that is the PID of a running process is used as is. Otherwise `target` is a process
/// name (`.exe` and case do not matter); with several processes of that name the root of their
/// process tree is chosen (the earliest started one if there are several roots).
pub fn resolve_pid(target: &str) -> Result<u32, Error> {
    procs::resolve(target)
}
