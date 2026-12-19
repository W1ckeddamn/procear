use std::collections::VecDeque;
use std::marker::PhantomData;

use wasapi::{
    AudioCaptureClient, AudioClient, Direction, Handle, SampleType, StreamMode, WasapiError,
    WaveFormat, initialize_mta,
};

use crate::Error;
use crate::meter::bytes_to_f32;

/// Sample rate of the captured audio, Hz.
pub const SAMPLE_RATE: u32 = 48000;
/// Number of interleaved channels (stereo).
pub const CHANNELS: u16 = 2;
/// Bytes per frame: 2 channels * float32.
const FRAME: usize = 8;

/// Float sample to 16-bit PCM: clamps to [-1, 1], scales by 32767 and rounds,
/// so the range is symmetric (-1.0 -> -32767; -32768 is never produced). NaN -> 0.
pub fn f32_to_i16(x: f32) -> i16 {
    if x.is_nan() {
        return 0;
    }
    (x.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

/// What to capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureConfig {
    /// Target process. Its child processes are included.
    pub pid: u32,
    /// `true`: capture everything except this process (and its children).
    pub exclude: bool,
}

/// A running capture of one application's audio.
///
/// Stops when [`stop`](Capture::stop) is called or when dropped. Must be created and used on one
/// thread (see the crate docs); it is neither `Send` nor `Sync`.
pub struct Capture {
    client: AudioClient,
    capture: AudioCaptureClient,
    event: Handle,
    queue: VecDeque<u8>,
    running: bool,
    /// COM objects of this thread: keep the type !Send and !Sync.
    _thread_bound: PhantomData<*const ()>,
}

impl Capture {
    /// Initializes COM on this thread, connects to the process audio and starts the stream.
    pub fn start(config: CaptureConfig) -> Result<Capture, Error> {
        initialize_mta()
            .ok()
            .map_err(|e| Error::new(format!("не удалось инициализировать COM: {e}")))?;

        let fmt = WaveFormat::new(32, 32, SampleType::Float, SAMPLE_RATE as usize, CHANNELS as usize, None);
        let what = if config.exclude { "всего, кроме процесса" } else { "процесса" };
        let mut client = AudioClient::new_application_loopback_client(config.pid, !config.exclude)
            .map_err(|e| Error::new(format!("не удалось подключиться к звуку {what} {}: {e}", config.pid)))?;
        let mode = StreamMode::EventsShared { autoconvert: true, buffer_duration_hns: 0 };
        client.initialize_client(&fmt, Direction::Capture, mode, None).map_err(|e| {
            Error::new(format!("не удалось инициализировать захват (нужна Windows 11 / сборка 20348+): {e}"))
        })?;
        let event = client
            .set_get_eventhandle()
            .map_err(|e| Error::new(format!("не удалось создать событие WASAPI: {e}")))?;
        let capture = client
            .get_audiocaptureclient()
            .map_err(|e| Error::new(format!("не удалось получить клиент захвата: {e}")))?;
        client
            .start_stream()
            .map_err(|e| Error::new(format!("не удалось запустить захват: {e}")))?;

        Ok(Capture {
            client,
            capture,
            event,
            queue: VecDeque::new(),
            running: true,
            _thread_bound: PhantomData,
        })
    }

    /// Returns the audio captured so far as interleaved stereo `f32` samples at [`SAMPLE_RATE`].
    ///
    /// Only whole frames are returned (the length is a multiple of [`CHANNELS`]); a partial
    /// frame is kept for the next call. If no complete frame is buffered, waits up to
    /// `timeout_ms` for the WASAPI event and reads again.
    ///
    /// An empty `Vec` means no complete frame was available; it is not an error (silence
    /// produces no data). It can come back before `timeout_ms` has passed, for example when the
    /// event fires for packets that were already read, so do not count calls as elapsed time.
    pub fn read(&mut self, timeout_ms: u32) -> Result<Vec<f32>, Error> {
        self.drain()?;
        if self.queue.len() < FRAME {
            match self.event.wait_for_event(timeout_ms) {
                Ok(()) | Err(WasapiError::EventTimeout) => {}
                Err(e) => return Err(Error::new(format!("ошибка ожидания события WASAPI: {e}"))),
            }
            self.drain()?;
        }
        let whole = self.queue.len() / FRAME * FRAME;
        let bytes: Vec<u8> = self.queue.drain(..whole).collect();
        Ok(bytes_to_f32(&bytes))
    }

    /// Stops the stream. Audio not yet read is discarded.
    pub fn stop(mut self) -> Result<(), Error> {
        self.running = false;
        self.client
            .stop_stream()
            .map_err(|e| Error::new(format!("не удалось остановить захват: {e}")))
    }

    /// Moves every packet that is ready into the queue.
    fn drain(&mut self) -> Result<(), Error> {
        let err = |e: WasapiError| Error::new(format!("ошибка захвата: {e}"));
        while self.capture.get_next_packet_size().map_err(err)?.unwrap_or(0) > 0 {
            self.capture.read_from_device_to_deque(&mut self.queue).map_err(err)?;
        }
        Ok(())
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if self.running {
            let _ = self.client.stop_stream();
        }
    }
}

impl std::fmt::Debug for Capture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Capture")
            .field("buffered_bytes", &self.queue.len())
            .field("running", &self.running)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_i16_values() {
        assert_eq!(f32_to_i16(0.0), 0);
        assert_eq!(f32_to_i16(1.0), 32767);
        assert_eq!(f32_to_i16(-1.0), -32767);
        assert_eq!(f32_to_i16(2.0), 32767);
        assert_eq!(f32_to_i16(-2.0), -32767);
        assert_eq!(f32_to_i16(0.5), 16384);
        assert_eq!(f32_to_i16(f32::NAN), 0);
    }
}
