//! Interpreter discovery and macOS framework unwrapping for confined external eval kernels.
//!
//! On macOS, `allow_subprocess = false` denies `SYS_posix_spawn` under Seatbelt. Both Apple's
//! `/usr/bin/python3` (`xcselect` shim) and `CPython`'s `Frameworks/Python*.framework/Versions/3.x/bin/python3.x`
//! (`Mac/Tools/pythonw.c` launcher) invoke `posix_spawn(..., POSIX_SPAWN_SETEXEC)` to launch
//! `Resources/Python.app/Contents/MacOS/Python`, which fails with `EPERM`. This module unwraps
//! framework Python launchers directly to `Resources/Python.app/Contents/MacOS/Python` and skips
//! `/usr/bin/python3` in favor of real Homebrew / python.org / `CommandLineTools` / Xcode framework
//! binaries.

use std::{
    collections::BTreeSet,
    env,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
};

use oms_confinement::default_search_path;
use oms_platform_user::canonicalize;

use crate::{
    error::EvalError,
    types::{EvalConfig, EvalLanguage},
};

/// Relative path from a macOS Python framework version directory (`Versions/<ver>`) to the actual
/// executable inside `Python.app`, bypassing `pythonw.c` (`posix_spawn(..., POSIX_SPAWN_SETEXEC)`).
const MACOS_FRAMEWORK_PYTHON_APP_REL: &str = "Resources/Python.app/Contents/MacOS/Python";

/// Maximum version directory entries scanned inside a macOS `.framework/Versions` folder (`CS-37`).
const MAX_FRAMEWORK_VERSION_ENTRIES: usize = 32;

/// Discover and validate the host interpreter executable for `language`.
pub fn resolve_interpreter(
    config: &EvalConfig,
    language: EvalLanguage,
) -> Result<PathBuf, EvalError> {
    let explicit = match language {
        EvalLanguage::Python => config.python_interpreter.as_deref(),
        EvalLanguage::JavaScript => config.javascript_interpreter.as_deref(),
        EvalLanguage::Expr => {
            return Err(EvalError::InvalidArgument(
                "pure-Rust expr evaluator does not use an external interpreter".to_owned(),
            ));
        }
    };

    if let Some(explicit_path) = explicit {
        let canonical = validate_executable(explicit_path, language)?;
        if cfg!(target_os = "macos")
            && language == EvalLanguage::Python
            && is_macos_xcselect_python_shim(&canonical)
        {
            if let Some(unwrapped) =
                find_first_framework_app_binary(&macos_known_python_frameworks(true))
            {
                return Ok(unwrapped);
            }
            return Err(EvalError::InterpreterUnavailable {
                language,
                reason: "macOS /usr/bin/python3 is an xcselect shim requiring posix_spawn (disallowed under Seatbelt confinement) and no underlying Python framework binary was found".to_owned(),
            });
        }
        return Ok(canonical);
    }

    let (trusted_dirs, fallback_dirs) = candidate_search_dirs();
    let framework_roots = if language == EvalLanguage::Python {
        macos_known_python_frameworks(false)
    } else {
        Vec::new()
    };

    resolve_interpreter_in_dirs(
        &trusted_dirs,
        &fallback_dirs,
        &framework_roots,
        |path| cfg!(target_os = "macos") && is_macos_xcselect_python_shim(path),
        language,
    )
}

fn resolve_interpreter_in_dirs(
    trusted_dirs: &[PathBuf],
    fallback_dirs: &[PathBuf],
    framework_roots: &[PathBuf],
    skip_shim: impl Fn(&Path) -> bool,
    language: EvalLanguage,
) -> Result<PathBuf, EvalError> {
    let candidates: &[&str] = match language {
        EvalLanguage::Python => {
            if cfg!(windows) {
                &["python3.exe", "python.exe"]
            } else {
                &["python3", "python"]
            }
        }
        EvalLanguage::JavaScript => {
            if cfg!(windows) {
                &["node.exe"]
            } else {
                &["node"]
            }
        }
        EvalLanguage::Expr => &[],
    };

    let mut saw_skipped_shim = false;

    for dir in trusted_dirs {
        for binary_name in candidates {
            let candidate = dir.join(binary_name);
            if let Ok(canonical) = validate_executable(&candidate, language) {
                if language == EvalLanguage::Python && skip_shim(&canonical) {
                    saw_skipped_shim = true;
                    continue;
                }
                return Ok(canonical);
            }
        }
    }

    if language == EvalLanguage::Python {
        if let Some(framework_bin) = find_first_framework_app_binary(framework_roots) {
            return Ok(framework_bin);
        }
    }

    for dir in fallback_dirs {
        for binary_name in candidates {
            let candidate = dir.join(binary_name);
            if let Ok(canonical) = validate_executable(&candidate, language) {
                if language == EvalLanguage::Python && skip_shim(&canonical) {
                    saw_skipped_shim = true;
                    continue;
                }
                return Ok(canonical);
            }
        }
    }

    if saw_skipped_shim {
        return Err(EvalError::InterpreterUnavailable {
            language,
            reason: "only the macOS /usr/bin/python3 xcselect shim was found, which requires posix_spawn (disallowed under Seatbelt confinement); install Command Line Tools or Homebrew Python".to_owned(),
        });
    }

    Err(EvalError::InterpreterUnavailable {
        language,
        reason: format!(
            "no executable {} interpreter found in safe system PATH directories",
            language.as_str()
        ),
    })
}

fn candidate_search_dirs() -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut trusted_dirs = Vec::new();
    let mut fallback_dirs = Vec::new();
    let mut seen = BTreeSet::new();

    // Prefer trusted system / Homebrew search paths first (preventing `~/.local/bin` shims from
    // shadowing system interpreters), then fall back to remaining absolute host PATH directories
    // so pyenv/nvm/nix/virtualenv installations still work when system binaries are absent.
    for dir in env::split_paths(&default_search_path()) {
        if dir.is_absolute() && seen.insert(dir.clone()) {
            trusted_dirs.push(dir);
        }
    }
    if let Some(host_path) = env::var_os("PATH") {
        for dir in env::split_paths(&host_path) {
            if dir.is_absolute() && seen.insert(dir.clone()) {
                fallback_dirs.push(dir);
            }
        }
    }
    (trusted_dirs, fallback_dirs)
}

fn macos_known_python_frameworks(prefer_developer: bool) -> Vec<PathBuf> {
    if !cfg!(target_os = "macos") {
        let _ = prefer_developer;
        return Vec::new();
    }

    let mut developer_roots = Vec::new();
    if let Some(dev_dir) = env::var_os("DEVELOPER_DIR") {
        let dev_path = PathBuf::from(dev_dir);
        if dev_path.is_absolute() {
            developer_roots.push(
                dev_path
                    .join("Library")
                    .join("Frameworks")
                    .join("Python3.framework"),
            );
        }
    }
    developer_roots.push(PathBuf::from(
        "/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework",
    ));
    developer_roots.push(PathBuf::from(
        "/Applications/Xcode.app/Contents/Developer/Library/Frameworks/Python3.framework",
    ));

    let homebrew_and_library_roots = vec![
        PathBuf::from("/opt/homebrew/Frameworks/Python.framework"),
        PathBuf::from("/usr/local/Frameworks/Python.framework"),
        PathBuf::from("/Library/Frameworks/Python.framework"),
    ];

    if prefer_developer {
        developer_roots.extend(homebrew_and_library_roots);
        developer_roots
    } else {
        let mut combined = homebrew_and_library_roots;
        combined.extend(developer_roots);
        combined
    }
}

fn is_macos_xcselect_python_shim(canonical: &Path) -> bool {
    canonical == Path::new("/usr/bin/python3") || canonical == Path::new("/usr/bin/python")
}

fn validate_executable(path: &Path, language: EvalLanguage) -> Result<PathBuf, EvalError> {
    let canonical = validate_executable_file(path, language)?;
    if language == EvalLanguage::Python {
        if let Some(unwrapped) = unwrap_macos_framework_python(&canonical) {
            return Ok(unwrapped);
        }
    }
    Ok(canonical)
}

fn validate_executable_file(path: &Path, language: EvalLanguage) -> Result<PathBuf, EvalError> {
    let canonical = canonicalize(path).map_err(|error| EvalError::InterpreterUnavailable {
        language,
        reason: format!("cannot resolve '{}': {error}", path.display()),
    })?;
    let meta = fs::metadata(&canonical).map_err(|error| EvalError::InterpreterUnavailable {
        language,
        reason: format!("cannot stat '{}': {error}", canonical.display()),
    })?;
    if !meta.is_file() {
        return Err(EvalError::InterpreterUnavailable {
            language,
            reason: format!("'{}' is not a regular file", canonical.display()),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(EvalError::InterpreterUnavailable {
                language,
                reason: format!("'{}' is not executable", canonical.display()),
            });
        }
    }
    Ok(canonical)
}

/// Unwrap macOS framework Python launchers (`pythonw.c` or CLT/Xcode `usr/bin/python3`) directly
/// to `Resources/Python.app/Contents/MacOS/Python` so confined kernels never invoke `posix_spawn`.
fn unwrap_macos_framework_python(canonical: &Path) -> Option<PathBuf> {
    let bin_dir = canonical.parent()?;
    if bin_dir.file_name() != Some(OsStr::new("bin")) {
        return None;
    }

    let parent_dir = bin_dir.parent()?;

    // Framework version bin launcher: `<...>/<Name>.framework/Versions/<ver>/bin/python3.x`.
    let is_framework_version = parent_dir
        .parent()
        .filter(|dir| dir.file_name() == Some(OsStr::new("Versions")))
        .and_then(Path::parent)
        .is_some_and(|fw| {
            fw.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("framework"))
        });
    if is_framework_version {
        let app_bin = parent_dir.join(MACOS_FRAMEWORK_PYTHON_APP_REL);
        if let Ok(resolved) = validate_executable_file(&app_bin, EvalLanguage::Python) {
            return Some(resolved);
        }
    }

    // Apple CommandLineTools / Xcode `<dev_root>/usr/bin/python3` launcher alongside
    // `<dev_root>/Library/Frameworks/Python3.framework` (never matching root `/usr/bin`).
    if parent_dir.file_name() == Some(OsStr::new("usr")) {
        if let Some(dev_root) = parent_dir.parent().filter(|root| root.parent().is_some()) {
            for fw_name in ["Python3.framework", "Python.framework"] {
                let fw_dir = dev_root.join("Library").join("Frameworks").join(fw_name);
                if let Some(resolved) = resolve_framework_app_binary(&fw_dir) {
                    return Some(resolved);
                }
            }
        }
    }

    // Homebrew Cellar `<...>/Cellar/python@3.x/<ver>/bin/python3.x` non-symlink launcher.
    let is_cellar_prefix = parent_dir
        .parent()
        .and_then(Path::parent)
        .is_some_and(|dir| dir.file_name() == Some(OsStr::new("Cellar")));
    if is_cellar_prefix {
        let fw_dir = parent_dir.join("Frameworks").join("Python.framework");
        if let Some(resolved) = resolve_framework_app_binary(&fw_dir) {
            return Some(resolved);
        }
    }

    None
}

fn find_first_framework_app_binary(framework_roots: &[PathBuf]) -> Option<PathBuf> {
    for framework_dir in framework_roots {
        if let Some(resolved) = resolve_framework_app_binary(framework_dir) {
            return Some(resolved);
        }
    }
    None
}

fn resolve_framework_app_binary(framework_dir: &Path) -> Option<PathBuf> {
    let versions_dir = framework_dir.join("Versions");
    let current_bin = versions_dir
        .join("Current")
        .join(MACOS_FRAMEWORK_PYTHON_APP_REL);
    if let Ok(resolved) = validate_executable_file(&current_bin, EvalLanguage::Python) {
        let is_legacy_py2 = resolved_framework_version(&resolved)
            .and_then(parse_framework_version_key)
            .is_some_and(|(major, _)| major < 3);
        if !is_legacy_py2 {
            return Some(resolved);
        }
    }

    let entries = fs::read_dir(&versions_dir).ok()?;
    let mut version_dirs: Vec<((u64, u64), PathBuf)> = Vec::new();
    for entry in entries.flatten().take(MAX_FRAMEWORK_VERSION_ENTRIES) {
        let name = entry.file_name();
        if name == OsStr::new("Current") {
            continue;
        }
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(key) = parse_framework_version_key(&name.to_string_lossy()) else {
            continue;
        };
        if key.0 < 3 {
            continue;
        }
        version_dirs.push((key, path));
    }
    version_dirs.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| right.1.cmp(&left.1)));
    for (_, ver_dir) in version_dirs {
        let app_bin = ver_dir.join(MACOS_FRAMEWORK_PYTHON_APP_REL);
        if let Ok(resolved) = validate_executable_file(&app_bin, EvalLanguage::Python) {
            return Some(resolved);
        }
    }
    None
}

fn resolved_framework_version(path: &Path) -> Option<&str> {
    for ancestor in path.ancestors() {
        if ancestor
            .parent()
            .is_some_and(|parent| parent.file_name() == Some(OsStr::new("Versions")))
        {
            return ancestor.file_name().and_then(OsStr::to_str);
        }
    }
    None
}

fn parse_framework_version_key(raw: &str) -> Option<(u64, u64)> {
    let mut parts = raw.split('.');
    let major_str = parts.next()?;
    let major_digits: String = major_str.chars().take_while(char::is_ascii_digit).collect();
    if major_digits.is_empty() {
        return None;
    }
    let major: u64 = major_digits.parse().ok()?;
    let minor: u64 = parts.next().map_or(0, |part| {
        let digits: String = part.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().unwrap_or(0)
    });
    Some((major, minor))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_fake_executable(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::{fs::Permissions, os::unix::fs::PermissionsExt};
            fs::set_permissions(path, Permissions::from_mode(0o755)).unwrap();
        }
    }

    #[test]
    fn macos_discovery_skips_xcselect_shim_and_picks_highest_python3_framework_binary() {
        let root = tempfile::tempdir().unwrap();
        let fake_usr_bin = root.path().join("usr").join("bin");
        let python_bin_name = if cfg!(windows) {
            "python3.exe"
        } else {
            "python3"
        };
        let shim = fake_usr_bin.join(python_bin_name);
        create_fake_executable(&shim);
        let canonical_shim = canonicalize(&shim).unwrap();

        let fw_dir = root.path().join("Python.framework");
        let py2_app = fw_dir
            .join("Versions")
            .join("2.7")
            .join(MACOS_FRAMEWORK_PYTHON_APP_REL);
        let py39_app = fw_dir
            .join("Versions")
            .join("3.9")
            .join(MACOS_FRAMEWORK_PYTHON_APP_REL);
        let py312_app = fw_dir
            .join("Versions")
            .join("3.12")
            .join(MACOS_FRAMEWORK_PYTHON_APP_REL);
        create_fake_executable(&py2_app);
        create_fake_executable(&py39_app);
        create_fake_executable(&py312_app);

        let skipped_count = std::cell::Cell::new(0usize);
        let resolved = resolve_interpreter_in_dirs(
            std::slice::from_ref(&fake_usr_bin),
            &[],
            &[fw_dir],
            |path| {
                if path == canonical_shim {
                    skipped_count.set(skipped_count.get().saturating_add(1));
                    true
                } else {
                    false
                }
            },
            EvalLanguage::Python,
        )
        .unwrap();
        assert_eq!(
            skipped_count.get(),
            1,
            "xcselect shim in trusted_dirs must be inspected and skipped"
        );
        assert_eq!(resolved, canonicalize(&py312_app).unwrap());

        // When only the xcselect shim exists in trusted or fallback dirs and no real framework or
        // PATH Python is present, discovery must fail closed with an explicit xcselect reason.
        for (trusted, fallback) in [
            (std::slice::from_ref(&fake_usr_bin), &[][..]),
            (&[][..], std::slice::from_ref(&fake_usr_bin)),
        ] {
            skipped_count.set(0);
            let shim_only = resolve_interpreter_in_dirs(
                trusted,
                fallback,
                &[],
                |path| {
                    if path == canonical_shim {
                        skipped_count.set(skipped_count.get().saturating_add(1));
                        true
                    } else {
                        false
                    }
                },
                EvalLanguage::Python,
            );
            assert_eq!(
                skipped_count.get(),
                1,
                "xcselect shim must be matched and skipped before failing closed"
            );
            match shim_only {
                Err(EvalError::InterpreterUnavailable {
                    language: EvalLanguage::Python,
                    reason,
                }) => {
                    assert!(
                        reason.contains("xcselect"),
                        "expected fail-closed xcselect reason, got: {reason}"
                    );
                    assert!(
                        reason.contains("posix_spawn"),
                        "expected fail-closed posix_spawn explanation, got: {reason}"
                    );
                }
                other => {
                    panic!("expected InterpreterUnavailable xcselect error, got: {other:?}");
                }
            }
        }
    }

    #[test]
    fn macos_framework_current_pointing_to_python2_falls_back_to_python3_version() {
        let root = tempfile::tempdir().unwrap();
        let fw_dir = root.path().join("Python.framework");
        let py2_dir = fw_dir.join("Versions").join("2.7");
        let py311_app = fw_dir
            .join("Versions")
            .join("3.11")
            .join(MACOS_FRAMEWORK_PYTHON_APP_REL);
        create_fake_executable(&py2_dir.join(MACOS_FRAMEWORK_PYTHON_APP_REL));
        create_fake_executable(&py311_app);
        #[cfg(unix)]
        std::os::unix::fs::symlink(&py2_dir, fw_dir.join("Versions").join("Current")).unwrap();

        let resolved = resolve_framework_app_binary(&fw_dir).unwrap();
        assert_eq!(resolved, canonicalize(&py311_app).unwrap());
    }
}
