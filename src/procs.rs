use crate::Error;

#[derive(Debug, Clone)]
pub struct ProcInfo {
    pub pid: u32,
    pub parent: Option<u32>,
    pub name: String,
    pub start: u64,
}

fn norm(name: &str) -> String {
    let l = name.to_lowercase();
    l.strip_suffix(".exe").map(str::to_string).unwrap_or(l)
}

pub fn snapshot() -> Result<Vec<ProcInfo>, Error> {
    use sysinfo::{ProcessRefreshKind, RefreshKind, System};
    let sys = System::new_with_specifics(
        RefreshKind::nothing().with_processes(ProcessRefreshKind::everything()),
    )
    .map_err(|e| Error::new(format!("не удалось получить список процессов: {e}")))?;
    Ok(sys
        .processes()
        .values()
        .map(|p| ProcInfo {
            pid: p.pid().as_u32(),
            parent: p.parent().map(|x| x.as_u32()),
            name: p.name().to_string_lossy().into_owned(),
            start: p.start_time(),
        })
        .collect())
}

pub fn pick_root(procs: &[ProcInfo], target: &str) -> Option<u32> {
    let t = norm(target);
    let matches: Vec<&ProcInfo> = procs.iter().filter(|p| norm(&p.name) == t).collect();
    let is_root = |p: &&&ProcInfo| !p.parent.is_some_and(|pp| matches.iter().any(|m| m.pid == pp));
    matches
        .iter()
        .filter(is_root)
        .min_by_key(|p| (p.start, p.pid))
        .or_else(|| matches.iter().min_by_key(|p| (p.start, p.pid)))
        .map(|p| p.pid)
}

pub fn resolve(target: &str) -> Result<u32, Error> {
    let procs = snapshot()?;
    if let Ok(pid) = target.parse::<u32>()
        && procs.iter().any(|p| p.pid == pid)
    {
        return Ok(pid);
    }
    pick_root(&procs, target).ok_or_else(|| {
        Error::new(format!(
            "Процесс «{target}» не найден. Посмотрите список запущенных процессов командой `list`."
        ))
    })
}

pub fn list(filter: Option<&str>) -> Result<Vec<(String, Vec<u32>)>, Error> {
    let f = filter.map(|s| s.to_lowercase());
    let mut map: std::collections::BTreeMap<String, Vec<u32>> = Default::default();
    for p in snapshot()? {
        if f.as_ref().is_some_and(|f| !p.name.to_lowercase().contains(f)) {
            continue;
        }
        map.entry(p.name).or_default().push(p.pid);
    }
    Ok(map
        .into_iter()
        .map(|(n, mut v)| {
            v.sort_unstable();
            (n, v)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(pid: u32, parent: Option<u32>, name: &str, start: u64) -> ProcInfo {
        ProcInfo { pid, parent, name: name.to_string(), start }
    }

    fn chrome() -> Vec<ProcInfo> {
        vec![
            p(1, None, "explorer.exe", 1),
            p(10, Some(1), "chrome.exe", 100),
            p(11, Some(10), "chrome.exe", 101),
            p(12, Some(10), "chrome.exe", 102),
        ]
    }

    #[test]
    fn tree_returns_root() {
        assert_eq!(pick_root(&chrome(), "chrome.exe"), Some(10));
    }

    #[test]
    fn case_and_exe_insensitive() {
        assert_eq!(pick_root(&chrome(), "CHROME.EXE"), Some(10));
        assert_eq!(pick_root(&chrome(), "chrome"), Some(10));
    }

    #[test]
    fn unknown_is_none() {
        assert_eq!(pick_root(&chrome(), "firefox"), None);
    }

    #[test]
    fn unrelated_roots_earliest_start() {
        let v = vec![p(20, None, "app.exe", 500), p(21, None, "app.exe", 300)];
        assert_eq!(pick_root(&v, "app"), Some(21));
    }

    #[test]
    fn parent_non_match_is_root() {
        let v = vec![p(1, Some(999), "x.exe", 5), p(2, Some(1), "x.exe", 6)];
        assert_eq!(pick_root(&v, "x"), Some(1));
    }

    #[test]
    fn equal_start_lower_pid() {
        let v = vec![p(31, None, "a.exe", 7), p(30, None, "a.exe", 7)];
        assert_eq!(pick_root(&v, "a"), Some(30));
    }

    #[test]
    fn parent_cycle_falls_back() {
        let v = vec![p(40, Some(41), "c.exe", 9), p(41, Some(40), "c.exe", 8)];
        assert_eq!(pick_root(&v, "c"), Some(41));
    }
}
