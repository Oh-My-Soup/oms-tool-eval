//! Session-scoped persistent kernel manager (`EvalKernelManager`) with bounded capacity and
//! deterministic teardown on `Drop`.

use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use oms_contracts::{BranchId, SessionId};
use oms_platform_user::canonicalize;
use oms_sdk::CancelSignal;
use tokio::sync::Mutex as AsyncMutex;

use crate::{
    confinement::probe_language_availability,
    error::EvalError,
    expr::{ExprSessionState, evaluate_expression_cell},
    kernel::{CellDispatch, ConfinedKernelProcess},
    types::{
        CellId, EvalConfig, EvalExecutionError, EvalExecutionStatus, EvalLanguage, EvalOutcome,
        EvalRequest, EvalSessionKey, KernelId, LanguageAvailability, MissingInterpreterPolicy,
    },
};

struct KernelSlot {
    process: AsyncMutex<Option<ConfinedKernelProcess>>,
    last_used_epoch: AtomicU64,
}

impl KernelSlot {
    fn new(touch_epoch: u64) -> Self {
        Self {
            process: AsyncMutex::new(None),
            last_used_epoch: AtomicU64::new(touch_epoch),
        }
    }

    fn touch(&self, epoch: u64) {
        self.last_used_epoch.store(epoch, Ordering::Relaxed);
    }

    fn last_used(&self) -> u64 {
        self.last_used_epoch.load(Ordering::Relaxed)
    }
}

/// Manages persistent confined Python/JavaScript kernels and pure-Rust expression sessions keyed by
/// `(SessionId, BranchId, EvalLanguage)`.
///
/// Dropping [`EvalKernelManager`] immediately terminates every active confined kernel process tree.
pub struct EvalKernelManager {
    config: EvalConfig,
    canonical_workspace: PathBuf,
    external_slots: Mutex<BTreeMap<EvalSessionKey, Arc<KernelSlot>>>,
    expr_sessions: Mutex<BTreeMap<(SessionId, BranchId), ExprSessionState>>,
    next_kernel_id: AtomicU64,
    next_cell_id: AtomicU64,
    lru_clock: AtomicU64,
}

impl EvalKernelManager {
    /// Create a new manager confined to `config.workspace_dir`.
    ///
    /// Fails closed if `config` is invalid or `workspace_dir` does not exist / is not a directory.
    pub fn new(config: EvalConfig) -> Result<Self, EvalError> {
        config.validate()?;
        let canonical_workspace = validate_workspace_dir(&config.workspace_dir)?;
        Ok(Self {
            config,
            canonical_workspace,
            external_slots: Mutex::new(BTreeMap::new()),
            expr_sessions: Mutex::new(BTreeMap::new()),
            next_kernel_id: AtomicU64::new(1),
            next_cell_id: AtomicU64::new(1),
            lru_clock: AtomicU64::new(1),
        })
    }

    /// Borrow the manager's configuration.
    pub const fn config(&self) -> &EvalConfig {
        &self.config
    }

    /// Canonical path to the confined workspace root.
    pub fn canonical_workspace(&self) -> &Path {
        &self.canonical_workspace
    }

    /// Probe availability of a runtime language on this host.
    pub fn probe_language(&self, language: EvalLanguage) -> LanguageAvailability {
        probe_language_availability(&self.config, language)
    }

    /// Count currently registered external kernel slots that hold a live confined subprocess.
    pub fn active_kernel_count(&self) -> usize {
        let slots: Vec<Arc<KernelSlot>> = lock_unpoisoned(&self.external_slots)
            .values()
            .cloned()
            .collect();
        slots
            .iter()
            .filter(|slot| {
                slot.process
                    .try_lock()
                    .is_ok_and(|guard| guard.as_ref().is_some_and(ConfinedKernelProcess::is_alive))
            })
            .count()
    }

    /// Returns `true` if a live external kernel subprocess currently exists for `(session_id, branch_id, language)`.
    pub fn has_live_kernel(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        language: EvalLanguage,
    ) -> bool {
        let key = EvalSessionKey::new(session_id, branch_id, language);
        let slot = lock_unpoisoned(&self.external_slots).get(&key).cloned();
        slot.is_some_and(|entry| {
            entry
                .process
                .try_lock()
                .is_ok_and(|guard| guard.as_ref().is_some_and(ConfinedKernelProcess::is_alive))
        })
    }

    /// Return the OS PID of a live confined kernel for diagnostics and process-cleanup verification.
    pub fn kernel_pid(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        language: EvalLanguage,
    ) -> Option<u32> {
        let key = EvalSessionKey::new(session_id, branch_id, language);
        let slot = lock_unpoisoned(&self.external_slots).get(&key).cloned()?;
        let guard = slot.process.try_lock().ok()?;
        guard.as_ref().and_then(ConfinedKernelProcess::child_pid)
    }

    /// Evaluate a single cell in the requested runtime, spawning or reusing a persistent session kernel.
    pub async fn execute(
        &self,
        request: EvalRequest,
        cancel: CancelSignal,
    ) -> Result<EvalOutcome, EvalError> {
        if cancel.is_cancelled() {
            return Err(EvalError::Cancelled(
                "eval request cancelled before execution".to_owned(),
            ));
        }
        if request.code.trim().is_empty() {
            return Err(EvalError::InvalidArgument(
                "eval code must not be empty".to_owned(),
            ));
        }
        if request.code.len() > self.config.limits.max_code_bytes {
            return Err(EvalError::ResourceLimitExceeded {
                reason: format!(
                    "code size {} bytes exceeds max_code_bytes ({})",
                    request.code.len(),
                    self.config.limits.max_code_bytes
                ),
            });
        }

        let timeout_ms = self.config.limits.resolve_timeout_ms(request.timeout_ms)?;
        let max_output_bytes = self
            .config
            .limits
            .resolve_output_bytes(request.max_output_bytes)?;

        if request.language == EvalLanguage::Expr {
            return self.execute_expr(&request, max_output_bytes);
        }

        match self
            .execute_external(&request, timeout_ms, max_output_bytes, cancel)
            .await
        {
            Ok(outcome) => Ok(outcome),
            Err(EvalError::InterpreterUnavailable { .. } | EvalError::ConfinementFailed { .. })
                if self.config.missing_interpreter_policy
                    == MissingInterpreterPolicy::FallbackToExpr =>
            {
                self.execute_expr(&request, max_output_bytes)
            }
            Err(error) => Err(error),
        }
    }

    /// Explicitly restart a session's kernel (terminating any existing confined subprocess or
    /// clearing pure-Rust expression bindings).
    pub async fn restart_kernel(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        language: EvalLanguage,
    ) -> Result<(), EvalError> {
        if language == EvalLanguage::Expr {
            let mut sessions = lock_unpoisoned(&self.expr_sessions);
            if let Some(state) = sessions.get_mut(&(session_id, branch_id)) {
                state.reset();
            }
            return Ok(());
        }

        let key = EvalSessionKey::new(session_id, branch_id, language);
        let slot = self.get_or_insert_slot(key)?;
        slot.touch(self.next_lru_tick());
        let mut guard = slot.process.lock().await;
        if let Some(mut existing) = guard.take() {
            existing.shutdown().await;
        }
        let kernel_id = match self.allocate_kernel_id() {
            Ok(id) => id,
            Err(error) => {
                self.remove_slot_if_same(key, &slot);
                return Err(error);
            }
        };
        match ConfinedKernelProcess::spawn(
            kernel_id,
            language,
            &self.config,
            &self.canonical_workspace,
        )
        .await
        {
            Ok(fresh) => {
                *guard = Some(fresh);
                Ok(())
            }
            Err(error) => {
                self.remove_slot_if_same(key, &slot);
                Err(error)
            }
        }
    }

    /// Gracefully shut down and remove one session's kernel. Returns `true` if a kernel existed.
    pub async fn shutdown_kernel(
        &self,
        session_id: SessionId,
        branch_id: BranchId,
        language: EvalLanguage,
    ) -> bool {
        if language == EvalLanguage::Expr {
            return lock_unpoisoned(&self.expr_sessions)
                .remove(&(session_id, branch_id))
                .is_some();
        }

        let key = EvalSessionKey::new(session_id, branch_id, language);
        let removed = lock_unpoisoned(&self.external_slots).remove(&key);
        let Some(slot) = removed else {
            return false;
        };
        let mut guard = slot.process.lock().await;
        if let Some(mut process) = guard.take() {
            process.shutdown().await;
            return true;
        }
        false
    }

    /// Shut down every active external kernel and clear all pure-Rust expression sessions.
    pub async fn shutdown_all(&self) {
        let drained: Vec<Arc<KernelSlot>> = {
            let mut map = lock_unpoisoned(&self.external_slots);
            let slots = map.values().cloned().collect();
            map.clear();
            slots
        };
        for slot in drained {
            let mut guard = slot.process.lock().await;
            if let Some(mut process) = guard.take() {
                process.shutdown().await;
            }
        }
        lock_unpoisoned(&self.expr_sessions).clear();
    }

    fn execute_expr(
        &self,
        request: &EvalRequest,
        max_output_bytes: usize,
    ) -> Result<EvalOutcome, EvalError> {
        let started = Instant::now();
        let cell_id = self.allocate_cell_id()?;
        let session_key = (request.session_id, request.branch_id);

        let mut sessions = lock_unpoisoned(&self.expr_sessions);
        let session = sessions.entry(session_key).or_default();
        let restarted = request.reset;
        if request.reset {
            session.reset();
        }

        let eval_res = evaluate_expression_cell(
            &request.code,
            session,
            Some(&self.canonical_workspace),
            request.bindings.as_ref(),
            &self.config.limits,
            max_output_bytes,
        );
        let execution_count = session.execution_count();
        drop(sessions);

        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        match eval_res {
            Ok(output) => {
                let result_repr =
                    Some(output.value.display_text_bounded(
                        max_output_bytes,
                        self.config.limits.expr_max_ast_depth,
                    ));
                let result_json = output.value.to_json()?;
                Ok(EvalOutcome {
                    language: EvalLanguage::Expr,
                    kernel_id: None,
                    cell_id,
                    execution_count: output.execution_count,
                    status: EvalExecutionStatus::Ok,
                    stdout: output.stdout,
                    stderr: String::new(),
                    result: Some(result_json),
                    result_repr,
                    truncated: output.truncated,
                    restarted,
                    duration_ms,
                    confinement_backend: Some("pure-rust-sandbox".to_owned()),
                    scrubbed_env_keys: Vec::new(),
                })
            }
            Err(
                EvalError::ExpressionError(message)
                | EvalError::ResourceLimitExceeded { reason: message }
                | EvalError::CapabilityDenied(message),
            ) => Ok(EvalOutcome {
                language: EvalLanguage::Expr,
                kernel_id: None,
                cell_id,
                execution_count,
                status: EvalExecutionStatus::RuntimeError(EvalExecutionError {
                    ename: "ExpressionError".to_owned(),
                    message,
                    traceback: Vec::new(),
                }),
                stdout: String::new(),
                stderr: String::new(),
                result: None,
                result_repr: None,
                truncated: false,
                restarted,
                duration_ms,
                confinement_backend: Some("pure-rust-sandbox".to_owned()),
                scrubbed_env_keys: Vec::new(),
            }),
            Err(other) => Err(other),
        }
    }

    async fn execute_external(
        &self,
        request: &EvalRequest,
        timeout_ms: u64,
        max_output_bytes: usize,
        cancel: CancelSignal,
    ) -> Result<EvalOutcome, EvalError> {
        let key = EvalSessionKey::new(request.session_id, request.branch_id, request.language);
        let slot = self.get_or_insert_slot(key)?;
        slot.touch(self.next_lru_tick());

        let mut guard = slot.process.lock().await;
        let mut restarted = false;

        if request.reset {
            if let Some(existing) = guard.as_mut() {
                if existing.is_alive() {
                    let reset_cell_id = self.allocate_cell_id()?;
                    if existing.reset(reset_cell_id, timeout_ms).await.is_err() {
                        *guard = None;
                    }
                    restarted = true;
                } else {
                    *guard = None;
                    restarted = true;
                }
            }
        }

        let needs_spawn = guard.as_ref().is_none_or(|process| !process.is_alive());
        if needs_spawn {
            if guard.is_some() {
                *guard = None;
                restarted = true;
            }
            let kernel_id = match self.allocate_kernel_id() {
                Ok(id) => id,
                Err(error) => {
                    self.remove_slot_if_same(key, &slot);
                    return Err(error);
                }
            };
            match ConfinedKernelProcess::spawn(
                kernel_id,
                request.language,
                &self.config,
                &self.canonical_workspace,
            )
            .await
            {
                Ok(fresh) => {
                    *guard = Some(fresh);
                }
                Err(error) => {
                    self.remove_slot_if_same(key, &slot);
                    return Err(error);
                }
            }
        }

        let cell_id = match self.allocate_cell_id() {
            Ok(id) => id,
            Err(error) => {
                if guard.as_ref().is_none_or(|process| !process.is_alive()) {
                    *guard = None;
                    self.remove_slot_if_same(key, &slot);
                }
                return Err(error);
            }
        };
        let outcome = {
            let Some(process) = guard.as_mut() else {
                self.remove_slot_if_same(key, &slot);
                return Err(EvalError::KernelStartFailed {
                    language: request.language,
                    reason: "kernel process slot unexpectedly empty after spawn".to_owned(),
                });
            };
            process
                .execute_cell(CellDispatch {
                    cell_id,
                    code: &request.code,
                    timeout_ms,
                    max_output_bytes,
                    bindings: request.bindings.as_ref(),
                    restarted,
                    cancel,
                })
                .await
        };

        let is_dead = guard.as_ref().is_none_or(|process| !process.is_alive());
        if is_dead {
            *guard = None;
            self.remove_slot_if_same(key, &slot);
        }
        outcome
    }

    fn remove_slot_if_same(&self, key: EvalSessionKey, slot: &Arc<KernelSlot>) {
        let mut slots = lock_unpoisoned(&self.external_slots);
        if slots
            .get(&key)
            .is_some_and(|existing| Arc::ptr_eq(existing, slot))
        {
            slots.remove(&key);
        }
    }

    fn get_or_insert_slot(&self, key: EvalSessionKey) -> Result<Arc<KernelSlot>, EvalError> {
        let mut slots = lock_unpoisoned(&self.external_slots);
        if let Some(existing) = slots.get(&key) {
            return Ok(Arc::clone(existing));
        }

        // First reclaim any unreferenced idle slots whose kernel subprocess is already dead/empty
        // so LRU eviction never kills an older live kernel while dead slots occupy capacity.
        // Requiring `Arc::strong_count(slot) == 1` prevents reclaiming a newly inserted slot before
        // its creator acquires `slot.process.lock().await`.
        let dead_keys: Vec<EvalSessionKey> = slots
            .iter()
            .filter_map(|(slot_key, slot)| {
                if Arc::strong_count(slot) != 1 {
                    return None;
                }
                let guard = slot.process.try_lock().ok()?;
                let is_dead = guard.as_ref().is_none_or(|process| !process.is_alive());
                is_dead.then_some(*slot_key)
            })
            .collect();
        for dead_key in dead_keys {
            slots.remove(&dead_key);
        }

        if slots.len() >= self.config.limits.max_active_kernels {
            let candidate_evict = slots
                .iter()
                .filter_map(|(slot_key, slot)| {
                    // Only evict idle unreferenced slots with no in-flight caller holding the Arc.
                    if Arc::strong_count(slot) != 1 {
                        return None;
                    }
                    slot.process
                        .try_lock()
                        .ok()
                        .map(|_| (*slot_key, slot.last_used()))
                })
                .min_by_key(|(_, last_used)| *last_used)
                .map(|(slot_key, _)| slot_key);

            if let Some(evict_key) = candidate_evict {
                // Dropping the removed `Arc<KernelSlot>` drops its `ConfinedKernelProcess` and
                // synchronously kills its confined process tree.
                slots.remove(&evict_key);
            } else {
                return Err(EvalError::ResourceLimitExceeded {
                    reason: format!(
                        "maximum active eval kernels ({}) are all busy",
                        self.config.limits.max_active_kernels
                    ),
                });
            }
        }

        let slot = Arc::new(KernelSlot::new(self.next_lru_tick()));
        slots.insert(key, Arc::clone(&slot));
        Ok(slot)
    }

    fn allocate_kernel_id(&self) -> Result<KernelId, EvalError> {
        let raw = self.next_kernel_id.fetch_add(1, Ordering::Relaxed);
        if raw == u64::MAX {
            return Err(EvalError::ResourceLimitExceeded {
                reason: "kernel identifier space exhausted".to_owned(),
            });
        }
        Ok(KernelId::new(raw))
    }

    fn allocate_cell_id(&self) -> Result<CellId, EvalError> {
        let raw = self.next_cell_id.fetch_add(1, Ordering::Relaxed);
        if raw == u64::MAX {
            return Err(EvalError::ResourceLimitExceeded {
                reason: "cell identifier space exhausted".to_owned(),
            });
        }
        Ok(CellId::new(raw))
    }

    fn next_lru_tick(&self) -> u64 {
        self.lru_clock.fetch_add(1, Ordering::Relaxed)
    }
}

impl Drop for EvalKernelManager {
    fn drop(&mut self) {
        let mut slots = lock_unpoisoned(&self.external_slots);
        slots.clear();
    }
}

impl fmt::Debug for EvalKernelManager {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let slot_count = lock_unpoisoned(&self.external_slots).len();
        let expr_count = lock_unpoisoned(&self.expr_sessions).len();
        formatter
            .debug_struct("EvalKernelManager")
            .field("config", &self.config)
            .field("canonical_workspace", &self.canonical_workspace)
            .field("external_slots", &slot_count)
            .field("expr_sessions", &expr_count)
            .finish_non_exhaustive()
    }
}

fn validate_workspace_dir(path: &Path) -> Result<PathBuf, EvalError> {
    if !path.is_dir() {
        return Err(EvalError::InvalidWorkspace {
            path: path.to_path_buf(),
            reason: "configured workspace_dir does not exist or is not a directory".to_owned(),
        });
    }
    canonicalize(path).map_err(|error| EvalError::InvalidWorkspace {
        path: path.to_path_buf(),
        reason: format!("failed canonicalizing workspace_dir: {error}"),
    })
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::EvalLimits;

    #[test]
    fn dead_slot_sweep_preserves_in_flight_empty_slot_until_caller_releases_arc() {
        let workspace = tempfile::tempdir().unwrap();
        let limits = EvalLimits {
            max_active_kernels: 2,
            ..EvalLimits::default()
        };
        let manager =
            EvalKernelManager::new(EvalConfig::new(workspace.path()).with_limits(limits)).unwrap();

        let key_first =
            EvalSessionKey::new(SessionId::new(1), BranchId::initial(), EvalLanguage::Python);
        let key_second =
            EvalSessionKey::new(SessionId::new(2), BranchId::initial(), EvalLanguage::Python);
        let key_third =
            EvalSessionKey::new(SessionId::new(3), BranchId::initial(), EvalLanguage::Python);

        // Hold `slot_first` without locking `slot_first.process` to exercise the pre-lock window.
        let slot_first = manager.get_or_insert_slot(key_first).unwrap();
        let slot_second = manager.get_or_insert_slot(key_second).unwrap();

        {
            let slots = lock_unpoisoned(&manager.external_slots);
            let stored_first = slots
                .get(&key_first)
                .expect("in-flight slot must not be reclaimed while caller holds Arc");
            assert!(Arc::ptr_eq(stored_first, &slot_first));
            let stored_second = slots
                .get(&key_second)
                .expect("second in-flight slot must remain registered");
            assert!(Arc::ptr_eq(stored_second, &slot_second));
        }

        // Once the first caller releases its Arc on an empty dead slot, a later sweep reclaims it
        // while preserving the still-held second slot.
        drop(slot_first);
        let slot_third = manager.get_or_insert_slot(key_third).unwrap();
        {
            let slots = lock_unpoisoned(&manager.external_slots);
            assert!(!slots.contains_key(&key_first));
            assert!(
                slots
                    .get(&key_second)
                    .is_some_and(|existing| Arc::ptr_eq(existing, &slot_second))
            );
            assert!(
                slots
                    .get(&key_third)
                    .is_some_and(|existing| Arc::ptr_eq(existing, &slot_third))
            );
        }
    }

    #[test]
    fn at_capacity_eviction_skips_in_flight_unlocked_slot_and_reports_busy() {
        let workspace = tempfile::tempdir().unwrap();
        let limits = EvalLimits {
            max_active_kernels: 1,
            ..EvalLimits::default()
        };
        let manager =
            EvalKernelManager::new(EvalConfig::new(workspace.path()).with_limits(limits)).unwrap();

        let key_first = EvalSessionKey::new(
            SessionId::new(10),
            BranchId::initial(),
            EvalLanguage::Python,
        );
        let key_second = EvalSessionKey::new(
            SessionId::new(20),
            BranchId::initial(),
            EvalLanguage::Python,
        );

        // Hold `slot_first` without locking `process` while capacity is 1.
        let slot_first = manager.get_or_insert_slot(key_first).unwrap();
        let busy_err = manager.get_or_insert_slot(key_second);
        assert!(matches!(
            busy_err,
            Err(EvalError::ResourceLimitExceeded { .. })
        ));
        assert!(
            lock_unpoisoned(&manager.external_slots)
                .get(&key_first)
                .is_some_and(|existing| Arc::ptr_eq(existing, &slot_first))
        );

        // After the first caller drops its handle, the empty slot can be reclaimed immediately.
        drop(slot_first);
        let slot_second = manager.get_or_insert_slot(key_second).unwrap();
        assert!(
            lock_unpoisoned(&manager.external_slots)
                .get(&key_second)
                .is_some_and(|existing| Arc::ptr_eq(existing, &slot_second))
        );
    }
}
