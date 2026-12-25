use anyhow::{anyhow, Result};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

static CANCELLED: AtomicBool = AtomicBool::new(false);
static SIGNAL_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Custom error marker so `main()` can return POSIX exit code 130 (SIGINT) cleanly.
#[derive(Debug)]
pub struct CancelledError;

impl std::fmt::Display for CancelledError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Operation cancelled by user signal (SIGINT/SIGTERM)")
    }
}

impl std::error::Error for CancelledError {}

/// Installs async-signal-safe handlers for `SIGINT` (Ctrl+C) and `SIGTERM`.
/// - 1st signal: sets cooperative cancellation flag so active tasks flush SQLite cache,
///   clean up temporary files, and exit cleanly with code 130.
/// - 2nd signal: exits immediately with `_exit(130)` so the process can never hang.
#[cfg(unix)]
pub fn install_handlers() {
    extern "C" fn handle_signal(_sig: libc::c_int) {
        let prev = SIGNAL_COUNT.fetch_add(1, Ordering::SeqCst);
        CANCELLED.store(true, Ordering::SeqCst);
        if prev == 0 {
            let msg = b"\n[pdftrans] Interrupt received, stopping safely (press Ctrl+C again to force quit)...\n";
            unsafe {
                let _ = libc::write(libc::STDERR_FILENO, msg.as_ptr() as *const libc::c_void, msg.len());
            }
        } else {
            let msg = b"\n[pdftrans] Second interrupt received, forcing immediate exit.\n";
            unsafe {
                let _ = libc::write(libc::STDERR_FILENO, msg.as_ptr() as *const libc::c_void, msg.len());
                libc::_exit(130);
            }
        }
    }

    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handle_signal as *const () as usize;
        sa.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
    }
}

#[cfg(not(unix))]
pub fn install_handlers() {}

#[inline]
pub fn is_cancelled() -> bool {
    CANCELLED.load(Ordering::Relaxed)
}

#[inline]
pub fn check_cancelled() -> Result<()> {
    if is_cancelled() {
        Err(anyhow!(CancelledError))
    } else {
        Ok(())
    }
}

pub fn is_cancelled_err(err: &anyhow::Error) -> bool {
    err.downcast_ref::<CancelledError>().is_some()
}
