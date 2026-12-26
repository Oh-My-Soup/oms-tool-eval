//! Slot 3 `oms_sdk::Tool` implementation (`EvalTool`) backed by [`EvalKernelManager`].

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ConflictFootprint, ContentBlock, FsConstraints, MountMode,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SpeculationClass, ToolDescriptor,
    ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::Deserialize;

use crate::{
    error::EvalError,
    manager::EvalKernelManager,
    types::{
        EvalConfig, EvalExecutionStatus, EvalLanguage, EvalOutcome, EvalRequest,
        HARD_MAX_OUTPUT_BYTES, HARD_MAX_TIMEOUT_MS, NetworkAccessMode, WorkspaceAccessMode,
    },
};

/// Canonical OMS tool ID advertised by [`EvalTool`].
pub const EVAL_TOOL_ID: &str = "eval";

/// Logical capability handle for the workspace root filesystem.
pub const WORKSPACE_ROOT_HANDLE: &str = "workspace-root";

/// Handle under which hosts register the workspace. They rename [`WORKSPACE_ROOT_HANDLE`] to it in
/// the capabilities that they grant.
const HOST_WORKSPACE_HANDLE: &str = "workspace";

/// Logical capability program handle for the confined Python interpreter.
pub const EVAL_PYTHON_PROGRAM_HANDLE: &str = "eval-python";

/// Logical capability program handle for the confined Node.js interpreter.
pub const EVAL_NODE_PROGRAM_HANDLE: &str = "eval-node";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EvalToolInput {
    language: String,
    code: String,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    timeout_ms: Option<u64>,
    #[serde(default)]
    max_output_bytes: Option<usize>,
    #[serde(default)]
    reset: bool,
    #[serde(default)]
    bindings: Option<BTreeMap<String, serde_json::Value>>,
}

impl EvalToolInput {
    fn parse(raw: &serde_json::Value) -> Result<(Self, EvalLanguage), SdkError> {
        let parsed: Self = serde_json::from_value(raw.clone()).map_err(|error| {
            SdkError::InvalidArgument(format!("invalid eval arguments: {error}"))
        })?;
        if parsed.code.trim().is_empty() {
            return Err(SdkError::InvalidArgument(
                "eval `code` must be non-empty".to_owned(),
            ));
        }
        let language = EvalLanguage::parse_alias(&parsed.language)?;
        Ok((parsed, language))
    }
}

/// Slot 3 OMS tool (`oms_sdk::Tool`) exposing confined persistent Python/JavaScript kernels and
/// the always-available pure-Rust sandboxed expression evaluator (`expr`).
#[derive(Debug, Clone)]
pub struct EvalTool {
    manager: Arc<EvalKernelManager>,
}

impl EvalTool {
    /// Construct a new [`EvalTool`] owning a fresh [`EvalKernelManager`].
    pub fn new(config: EvalConfig) -> Result<Self, EvalError> {
        Ok(Self {
            manager: Arc::new(EvalKernelManager::new(config)?),
        })
    }

    /// Construct an [`EvalTool`] backed by a shared [`EvalKernelManager`].
    pub const fn with_manager(manager: Arc<EvalKernelManager>) -> Self {
        Self { manager }
    }

    /// Access the underlying [`EvalKernelManager`].
    pub const fn manager(&self) -> &Arc<EvalKernelManager> {
        &self.manager
    }

    fn capabilities_for_language(
        &self,
        language: Option<EvalLanguage>,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        let workspace = ResourceHandleId::new(WORKSPACE_ROOT_HANDLE)?;
        let allow_network = self.manager.config().network_access == NetworkAccessMode::Enabled;
        let mut caps = Vec::new();

        match language {
            None => {
                caps.push(CapabilitySpec::ProcessSpawn {
                    allowed_program_handles: vec![
                        ResourceHandleId::new(EVAL_PYTHON_PROGRAM_HANDLE)?,
                        ResourceHandleId::new(EVAL_NODE_PROGRAM_HANDLE)?,
                    ],
                    allow_network,
                });
            }
            Some(EvalLanguage::Python) => {
                caps.push(CapabilitySpec::ProcessSpawn {
                    allowed_program_handles: vec![ResourceHandleId::new(
                        EVAL_PYTHON_PROGRAM_HANDLE,
                    )?],
                    allow_network,
                });
            }
            Some(EvalLanguage::JavaScript) => {
                caps.push(CapabilitySpec::ProcessSpawn {
                    allowed_program_handles: vec![ResourceHandleId::new(EVAL_NODE_PROGRAM_HANDLE)?],
                    allow_network,
                });
            }
            Some(EvalLanguage::Expr) => {}
        }

        let max_read_bytes = if language == Some(EvalLanguage::Expr) {
            u64::try_from(self.manager.config().limits.max_read_file_bytes).ok()
        } else {
            None
        };
        caps.push(CapabilitySpec::FsRead {
            root_handle: workspace.clone(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes,
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        });

        if self.manager.config().workspace_access == WorkspaceAccessMode::ReadWrite
            && language != Some(EvalLanguage::Expr)
        {
            caps.push(CapabilitySpec::FsWrite {
                root_handle: workspace,
                subpath: None,
                max_write_bytes: Some(self.manager.config().limits.write_max_file_size_bytes),
            });
        }

        Ok(caps)
    }

    fn verify_granted_capabilities(
        &self,
        language: EvalLanguage,
        granted: &[CapabilitySpec],
    ) -> Result<(), SdkError> {
        let required = self.capabilities_for_language(Some(language))?;
        if granted.is_empty() {
            let detail = required.first().map_or_else(
                || "no capabilities were granted for eval invocation".to_owned(),
                describe_missing_capability,
            );
            return Err(SdkError::CapabilityDenied(detail));
        }

        for req in &required {
            let satisfied = granted
                .iter()
                .any(|candidate| capability_covers(candidate, req));
            if !satisfied {
                return Err(SdkError::CapabilityDenied(describe_missing_capability(req)));
            }
        }

        Ok(())
    }
}

fn capability_covers(granted: &CapabilitySpec, requested: &CapabilitySpec) -> bool {
    if granted == requested {
        return true;
    }

    match (granted, requested) {
        (
            CapabilitySpec::ProcessSpawn {
                allowed_program_handles: g_progs,
                allow_network: g_net,
            },
            CapabilitySpec::ProcessSpawn {
                allowed_program_handles: r_progs,
                allow_network: r_net,
            },
        ) => (!r_net || *g_net) && r_progs.iter().all(|handle| g_progs.contains(handle)),
        (
            CapabilitySpec::FsRead {
                root_handle: g_root,
                subpath: g_sub,
                constraints: g_constraints,
            },
            CapabilitySpec::FsRead {
                root_handle: r_root,
                subpath: r_sub,
                constraints: r_constraints,
            },
        ) => {
            if !root_covers(g_root, r_root) {
                return false;
            }
            if !subpath_covers(
                g_sub.as_ref(),
                r_sub.as_ref(),
                g_constraints.allow_subdirectories,
            ) {
                return false;
            }
            if let Some(g_max) = g_constraints.max_read_bytes {
                match r_constraints.max_read_bytes {
                    Some(r_max) if r_max <= g_max => {}
                    _ => return false,
                }
            }
            if r_constraints.allow_list_dir && !g_constraints.allow_list_dir {
                return false;
            }
            if r_constraints.allow_subdirectories && !g_constraints.allow_subdirectories {
                return false;
            }
            if !g_constraints.allowed_extensions.is_empty() {
                if r_constraints.allowed_extensions.is_empty() {
                    return false;
                }
                for ext in &r_constraints.allowed_extensions {
                    if !g_constraints
                        .allowed_extensions
                        .iter()
                        .any(|allowed| allowed.eq_ignore_ascii_case(ext))
                    {
                        return false;
                    }
                }
            }
            true
        }
        (
            CapabilitySpec::FsWrite {
                root_handle: g_root,
                subpath: g_sub,
                max_write_bytes: g_max,
            },
            CapabilitySpec::FsWrite {
                root_handle: r_root,
                subpath: r_sub,
                max_write_bytes: r_max,
            },
        ) => {
            if !root_covers(g_root, r_root) {
                return false;
            }
            if !subpath_covers(g_sub.as_ref(), r_sub.as_ref(), true) {
                return false;
            }
            if let Some(limit) = g_max {
                match r_max {
                    Some(req_lim) if req_lim <= limit => {}
                    _ => return false,
                }
            }
            true
        }
        _ => false,
    }
}

fn root_covers(granted: &ResourceHandleId, requested: &ResourceHandleId) -> bool {
    granted == requested
        || (requested.as_str() == WORKSPACE_ROOT_HANDLE
            && granted.as_str() == HOST_WORKSPACE_HANDLE)
}

fn subpath_covers(
    granted: Option<&RelativeResourcePath>,
    requested: Option<&RelativeResourcePath>,
    allow_subdirectories: bool,
) -> bool {
    match (granted, requested) {
        (None, None) => true,
        (None, Some(req_path)) => allow_subdirectories || req_path.is_root(),
        (Some(grant_path), None) => grant_path.is_root(),
        (Some(grant_path), Some(req_path)) => {
            if grant_path.is_root() {
                return allow_subdirectories || req_path.is_root();
            }
            if grant_path == req_path {
                return true;
            }
            if !allow_subdirectories {
                return false;
            }
            req_path
                .as_str()
                .strip_prefix(grant_path.as_str())
                .is_some_and(|rest| rest.starts_with('/'))
        }
    }
}

fn describe_missing_capability(required: &CapabilitySpec) -> String {
    match required {
        CapabilitySpec::ProcessSpawn {
            allowed_program_handles,
            allow_network,
        } => {
            let handles = allowed_program_handles
                .iter()
                .map(ResourceHandleId::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "ProcessSpawn capability for [{handles}] (allow_network={allow_network}) was not granted"
            )
        }
        CapabilitySpec::FsRead {
            root_handle,
            constraints,
            ..
        } => format!(
            "FsRead capability covering full workspace '{}' (max_read_bytes={:?}) was not granted or is too narrow",
            root_handle.as_str(),
            constraints.max_read_bytes
        ),
        CapabilitySpec::FsWrite {
            root_handle,
            max_write_bytes,
            ..
        } => format!(
            "FsWrite capability covering full workspace '{}' (max_write_bytes={max_write_bytes:?}) was not granted or is too narrow",
            root_handle.as_str()
        ),
        other => format!("required capability {other:?} was not granted"),
    }
}

#[async_trait]
impl Tool for EvalTool {
    fn descriptor(&self) -> ToolDescriptor {
        let required_capabilities = self.capabilities_for_language(None).unwrap_or_default();
        ToolDescriptor {
            tool_id: EVAL_TOOL_ID.to_owned(),
            description: "Execute code in a confined stateful Python or JavaScript kernel, or evaluate arithmetic, JSON, and string transforms in an always-available pure-Rust sandbox (`expr`). External kernels run under OS confinement with workspace-only filesystem visibility, network disabled by default, scrubbed secret environment variables, and bounded timeouts/output. Prelude helpers: `oms_read(path, offset?, limit?)`, `oms_json(path)`, `oms_truncate(text, max_bytes?)`, `oms_workspace()`.".to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "language": {
                        "type": "string",
                        "enum": ["py", "python", "js", "javascript", "node", "expr"],
                        "description": "Runtime kernel: 'python'/'py', 'javascript'/'js'/'node', or pure-Rust sandboxed 'expr'."
                    },
                    "code": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Code or expression to execute in the session's persistent kernel."
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional short label describing this cell in transcripts."
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": HARD_MAX_TIMEOUT_MS,
                        "description": "Optional per-cell execution timeout in milliseconds."
                    },
                    "max_output_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": HARD_MAX_OUTPUT_BYTES,
                        "description": "Optional maximum captured stdout/stderr bytes for this cell."
                    },
                    "reset": {
                        "type": "boolean",
                        "description": "When true, wipes this kernel's persistent state before running the cell."
                    },
                    "bindings": {
                        "type": "object",
                        "description": "Optional structured JSON bindings injected into the cell namespace (also accessible as `oms_input`)."
                    }
                },
                "required": ["language", "code"]
            }),
            scheduling_class: SchedulingClass::Exec,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::High,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities,
        }
    }

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        let (_, language) = EvalToolInput::parse(arguments)?;
        self.capabilities_for_language(Some(language))
    }

    fn invocation_footprint(&self, arguments: &serde_json::Value) -> Option<ConflictFootprint> {
        let (_, language) = EvalToolInput::parse(arguments).ok()?;
        let workspace = ResourceHandleId::new(WORKSPACE_ROOT_HANDLE).ok()?;
        let lock_key = format!("eval-kernel:{}", language.as_str());
        let writes = self.manager.config().workspace_access == WorkspaceAccessMode::ReadWrite
            && language.is_external_subprocess();

        Some(if writes {
            ConflictFootprint {
                read_resources: vec![workspace.clone()],
                write_resources: vec![workspace],
                exclusive_lock_keys: vec![lock_key],
            }
        } else {
            ConflictFootprint {
                read_resources: vec![workspace],
                write_resources: Vec::new(),
                exclusive_lock_keys: vec![lock_key],
            }
        })
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "eval tool call cancelled before execution".to_owned(),
            ));
        }
        if ctx.earlier_settled.is_settled() == Some(false) {
            ctx.earlier_settled.wait().await?;
        }

        let (input, language) = EvalToolInput::parse(&invocation.arguments_json)?;
        self.verify_granted_capabilities(language, &invocation.granted_capabilities)?;

        let label = input.title.as_deref().unwrap_or(language.as_str());
        ctx.progress
            .emit(format!("evaluating {label} cell"), None, None)
            .await?;

        let mut request = EvalRequest::new(
            invocation.session_id,
            invocation.branch_id,
            language,
            input.code,
        )
        .with_reset(input.reset);
        if let Some(timeout_ms) = input.timeout_ms {
            request = request.with_timeout_ms(timeout_ms);
        }
        if let Some(max_output_bytes) = input.max_output_bytes {
            request = request.with_max_output_bytes(max_output_bytes);
        }
        if let Some(bindings) = input.bindings {
            request = request.with_bindings(bindings);
        }

        let outcome = self.manager.execute(request, ctx.cancel).await?;
        Ok(format_tool_output(&outcome, input.title.as_deref()))
    }
}

fn format_tool_output(outcome: &EvalOutcome, title: Option<&str>) -> ToolOutput {
    let mut sections: Vec<String> = Vec::new();
    if !outcome.stdout.is_empty() {
        sections.push(outcome.stdout.trim_end_matches('\n').to_owned());
    }
    if !outcome.stderr.is_empty() {
        sections.push(format!(
            "[stderr]\n{}",
            outcome.stderr.trim_end_matches('\n')
        ));
    }

    match &outcome.status {
        EvalExecutionStatus::Ok => {
            if let Some(repr) = &outcome.result_repr {
                if !repr.is_empty() {
                    sections.push(repr.clone());
                }
            }
        }
        EvalExecutionStatus::RuntimeError(err) => {
            let mut msg = format!("{}: {}", err.ename, err.message);
            if !err.traceback.is_empty() {
                msg.push('\n');
                msg.push_str(&err.traceback.join("\n"));
            }
            sections.push(msg);
        }
        EvalExecutionStatus::TimedOut { timeout_ms } => {
            sections.push(format!(
                "eval cell timed out after {timeout_ms}ms; confined kernel process tree was terminated"
            ));
        }
    }

    let text = if sections.is_empty() {
        "(no output)".to_owned()
    } else {
        sections.join("\n\n")
    };

    let details_json = serde_json::json!({
        "language": outcome.language.as_str(),
        "title": title,
        "kernel_id": outcome.kernel_id.map(crate::types::KernelId::as_u64),
        "cell_id": outcome.cell_id.as_u64(),
        "execution_count": outcome.execution_count,
        "status": outcome.status,
        "stdout": outcome.stdout,
        "stderr": outcome.stderr,
        "result": outcome.result,
        "result_repr": outcome.result_repr,
        "truncated": outcome.truncated,
        "timed_out": outcome.timed_out(),
        "restarted": outcome.restarted,
        "duration_ms": outcome.duration_ms,
        "confinement_backend": outcome.confinement_backend,
        "scrubbed_env_keys": outcome.scrubbed_env_keys,
    });

    ToolOutput {
        content_blocks: vec![ContentBlock::Text { text }],
        details_json,
        is_error: outcome.is_error(),
        artifacts: Vec::new(),
    }
}
