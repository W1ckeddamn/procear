//! Public API checks that need no audio device.

use procear::{CHANNELS, Error, Meter, SAMPLE_RATE, bar, f32_to_i16, list_processes, resolve_pid, to_db};

fn own_exe_name() -> String {
    std::env::current_exe()
        .unwrap()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned()
}

#[test]
fn constants() {
    assert_eq!(SAMPLE_RATE, 48000);
    assert_eq!(CHANNELS, 2);
}

#[test]
fn resolve_pid_unknown_name_is_russian_error() {
    let e: Error = resolve_pid("nonexistent-xyz-procear-test").unwrap_err();
    let msg = e.to_string();
    assert!(msg.contains("nonexistent-xyz-procear-test"), "{msg}");
    assert!(msg.contains("не найден"), "{msg}");
    // Usable as a boxed std error.
    let _boxed: Box<dyn std::error::Error> = Box::new(e);
}

#[test]
fn resolve_pid_own_pid_and_name() {
    let me = std::process::id();
    assert_eq!(resolve_pid(&me.to_string()).unwrap(), me);
    // The test binary may have several instances only in odd setups; the result must be a live pid
    // with our name.
    let name = own_exe_name();
    let pid = resolve_pid(&name).unwrap();
    let groups = list_processes(Some(&name)).unwrap();
    assert!(groups.iter().any(|(_, pids)| pids.contains(&pid)));
}

#[test]
fn list_processes_filter() {
    let name = own_exe_name();
    let groups = list_processes(Some(&name.to_uppercase())).unwrap();
    let me = std::process::id();
    assert!(groups.iter().any(|(n, pids)| n.eq_ignore_ascii_case(&name) && pids.contains(&me)));
    for (n, pids) in &groups {
        assert!(n.to_lowercase().contains(&name.to_lowercase()));
        assert!(pids.windows(2).all(|w| w[0] < w[1]), "pids sorted");
    }
    assert!(list_processes(Some("nonexistent-xyz-procear-test")).unwrap().is_empty());
}

#[test]
fn meter_and_helpers() {
    let mut m = Meter::new();
    m.push(&[0.5, -0.5, 0.5, -0.5]);
    let (peak, rms) = m.take();
    assert_eq!(peak, 0.5);
    assert!((rms - 0.5).abs() < 1e-6);
    assert!((to_db(peak) + 6.0206).abs() < 0.01);
    assert_eq!(bar(to_db(peak), 10).chars().count(), 10);
    assert_eq!(f32_to_i16(-1.0), -32767);
}
