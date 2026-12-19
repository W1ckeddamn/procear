mod record;

use std::error::Error;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use clap::{Parser, Subcommand};

use record::{Options, Sink, WavFormat};

#[derive(Parser)]
#[command(name = "procear", about = "Захват звука одного приложения (WASAPI process loopback)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Показать запущенные процессы и их PID
    List {
        /// Подстрока имени процесса
        filter: Option<String>,
    },
    /// Записать звук приложения
    Record {
        /// PID или имя процесса (например, chrome)
        target: String,
        /// Файл WAV (по умолчанию capture.wav)
        #[arg(short, long, conflicts_with = "stdout")]
        output: Option<String>,
        /// Остановиться через N секунд (иначе Ctrl+C)
        #[arg(short, long)]
        duration: Option<f64>,
        /// Захватывать всё, кроме этого приложения
        #[arg(long)]
        exclude: bool,
        /// Только индикатор уровня, без файла
        #[arg(long, conflicts_with_all = ["stdout", "output"])]
        no_file: bool,
        /// Сырой PCM (float32 LE, 48000 Гц, 2 канала) в stdout; весь текст в stderr
        #[arg(long)]
        stdout: bool,
        /// WAV в 16-битном PCM (читается модулем Python `wave`) вместо float32
        #[arg(long, conflicts_with_all = ["stdout", "no_file"])]
        pcm16: bool,
    },
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(e) => {
            // --help / --version are not errors; everything else exits with 1.
            let _ = e.print();
            return if e.use_stderr() { ExitCode::from(1) } else { ExitCode::SUCCESS };
        }
    };
    match real_main(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Ошибка: {e}");
            ExitCode::from(1)
        }
    }
}

/// Validates `-d`: positive and representable as a `Duration` (so capture cannot panic).
fn parse_duration(secs: f64) -> Result<Duration, String> {
    match Duration::try_from_secs_f64(secs) {
        Ok(d) if !d.is_zero() => Ok(d),
        _ => Err("длительность (-d) должна быть положительным числом секунд".to_string()),
    }
}

fn real_main(cli: Cli) -> Result<(), Box<dyn Error>> {
    match cli.cmd {
        Cmd::List { filter } => {
            let groups = procear::list_processes(filter.as_deref())?;
            if groups.is_empty() {
                println!("Ничего не найдено.");
            }
            for (name, pids) in groups {
                let pids: Vec<String> = pids.iter().map(u32::to_string).collect();
                println!("{name}: {}", pids.join(", "));
            }
            Ok(())
        }
        Cmd::Record { target, output, duration, exclude, no_file, stdout, pcm16 } => {
            let duration = duration.map(parse_duration).transpose()?;
            let pid = procear::resolve_pid(&target)?;
            let sink = if stdout {
                Sink::Stdout
            } else if no_file {
                Sink::None
            } else {
                let fmt = if pcm16 { WavFormat::Pcm16 } else { WavFormat::Float32 };
                Sink::Wav(output.unwrap_or_else(|| "capture.wav".to_string()), fmt)
            };
            let dest = match &sink {
                Sink::Wav(p, WavFormat::Float32) => format!("в файл «{p}» (float32)"),
                Sink::Wav(p, WavFormat::Pcm16) => format!("в файл «{p}» (PCM 16 бит)"),
                Sink::Stdout => "в stdout".to_string(),
                Sink::None => "без записи в файл".to_string(),
            };
            let mode = if exclude { "всё, кроме процесса" } else { "процесс" };
            eprintln!("Захват: {mode} {pid}, {dest}. Остановка: Ctrl+C.");

            let stop = Arc::new(AtomicBool::new(false));
            let flag = stop.clone();
            ctrlc::set_handler(move || flag.store(true, Ordering::SeqCst))
                .map_err(|e| format!("не удалось установить обработчик Ctrl+C: {e}"))?;

            let s = record::run(Options { pid, exclude, sink, duration }, stop)?;
            let mut line = format!("Записано {:.1} с, пик {:.1} дБ", s.seconds, s.peak_db);
            if s.peak_db <= -120.0 {
                line.push_str(" — тишина");
            }
            if stdout {
                eprintln!("{line}");
            } else {
                println!("{line}");
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_duration_accepts_positive() {
        assert_eq!(parse_duration(2.5), Ok(Duration::from_millis(2500)));
    }

    #[test]
    fn parse_duration_rejects_bad_values() {
        for d in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e300] {
            assert!(parse_duration(d).is_err(), "{d} should be rejected");
        }
    }
}
