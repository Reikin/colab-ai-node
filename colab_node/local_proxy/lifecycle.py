"""Colab lifecycle state machine: single-flight wake-up, idle watchdog and shutdown."""

# 1. Standard Library
import asyncio
import base64
import logging
import secrets
import time
from typing import Any

# 3. Local Application / Library
from colab_node.local_proxy.catalog import ProfileModel, profile_model_id
from colab_node.local_proxy.config import LocalProxyConfig, _redact_secrets
from colab_node.local_proxy.constants import (
    ClockFn,
    CommandRunner,
    KeyResolver,
    ModelProber,
    ProcessSpawner,
    SleepFn,
    STARTING_STATES,
    STATE_CREATING_SESSION,
    STATE_DEPLOYING_GATEWAY,
    STATE_ERROR,
    STATE_IDLE,
    STATE_LABELS,
    STATE_LOADING_MODEL,
    STATE_READY,
    STATE_STARTING_SSH,
    STATE_STOPPING,
)
from colab_node.local_proxy.remote import (
    _default_probe_upstream_admin_status,
    _default_probe_upstream_models,
    _default_run_command,
    _default_spawn_ssh,
    build_remote_bootstrap_script,
    build_ssh_forward_command,
    is_colab_ssh_404,
    resolve_ssh_key_pair,
    session_exists_in_output,
)


logger = logging.getLogger("colab_node.local_proxy")

# Exact `colab sessions` output when the server holds no assignments at all.
NO_SERVER_SESSIONS_LINE = "[colab] No active sessions found on server."
# Every assignment line printed by `colab sessions` contains this marker.
ASSIGNMENT_LINE_MARKER = "| Hardware:"


class ColabLifecycleManager:
    """Single-flight state machine managing Colab VM, Gateway bootstrap, SSH tunnel, and idle watchdog."""

    def __init__(
        self,
        config: LocalProxyConfig,
        run_command: CommandRunner | None = None,
        spawn_ssh: ProcessSpawner | None = None,
        probe_upstream_models: ModelProber | None = None,
        resolve_ssh_keys: KeyResolver | None = None,
        clock: ClockFn | None = None,
        sleep: SleepFn | None = None,
    ) -> None:
        self.config = config
        self._run_command = run_command or _default_run_command
        self._spawn_ssh = spawn_ssh or _default_spawn_ssh
        self._injected_prober = probe_upstream_models

        # Selectable profiles keyed by profile name; the configured one is always present.
        self.catalog: dict[str, ProfileModel] = {
            model.profile: model for model in config.model_catalog
        }
        configured = self.catalog.get(config.profile)
        self.catalog[config.profile] = ProfileModel(
            profile=config.profile,
            hf_repo=config.default_model_id,
            backend=configured.backend if configured else "",
            llm_enabled=config.llm_enabled,
            description=configured.description if configured else "",
        )
        self.active_profile: str = config.profile
        self.pending_profile: str | None = None
        self._switch_task: asyncio.Task[None] | None = None
        # Set when an explicit stop joins a running switch shutdown, so the final
        # status message reflects the stop rather than an upcoming reboot.
        self._shutdown_reason_override: str | None = None
        self._resolve_ssh_keys = resolve_ssh_keys or (
            lambda: resolve_ssh_key_pair(config.ssh_pubkey_path)
        )
        self._clock = clock or time.monotonic
        self._sleep = sleep or asyncio.sleep

        self._lock = asyncio.Lock()
        self.state: str = STATE_IDLE
        self.stage_message: str = "待命中，收到請求後將自動喚醒 Colab L4。"
        self.last_error: str | None = None
        self.previous_error: str | None = None
        self.error_since: float | None = None
        self.started_at: float | None = None
        self.last_activity_at: float | None = None
        self.active_requests: int = 0
        self.upstream_api_key: str = ""
        self.upstream_model_id: str | None = None
        self.ssh_process: Any | None = None

        self._startup_task: asyncio.Task[None] | None = None
        self._shutdown_task: asyncio.Task[dict[str, Any]] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None

    @property
    def is_ready(self) -> bool:
        return self.state == STATE_READY

    @property
    def active_model(self) -> ProfileModel:
        return self.catalog[self.active_profile]

    @property
    def is_switching(self) -> bool:
        return self._switch_task is not None and not self._switch_task.done()

    @property
    def is_serving(self) -> bool:
        """Ready and not about to be torn down by a pending model switch."""
        return self.is_ready and not self.is_switching

    @property
    def _probe_upstream_models(self) -> ModelProber:
        if self._injected_prober is not None:
            return self._injected_prober
        if self.active_model.llm_enabled:
            return _default_probe_upstream_models
        return _default_probe_upstream_admin_status

    @property
    def effective_model_id(self) -> str:
        return self.upstream_model_id or self.active_model.hf_repo

    def profile_for_model(self, requested_model: str | None) -> str | None:
        """Return the profile a requested model ID selects, or None for alias/unknown IDs."""
        if not requested_model or requested_model == self.config.model_alias:
            return None
        for model in self.catalog.values():
            if requested_model == model.model_id:
                return model.profile
        return None

    def _model_ids_of_active_profile(self) -> set[str]:
        return {
            self.config.model_alias,
            profile_model_id(self.active_profile),
            self.active_model.hf_repo,
        }

    def touch_activity(self) -> None:
        """Refresh last activity timestamp using the monotonic clock."""
        self.last_activity_at = self._clock()

    def begin_request(self) -> None:
        """Mark an active proxied request or WebSocket connection."""
        self.active_requests += 1
        self.touch_activity()

    def end_request(self) -> None:
        """Complete an active proxied request or WebSocket connection."""
        self.active_requests = max(0, self.active_requests - 1)
        if self.state == STATE_READY:
            self.touch_activity()

    def get_status_snapshot(self) -> dict[str, Any]:
        """Return detailed JSON-serializable proxy status snapshot."""
        now = self._clock()
        idle_seconds: float | None = None
        if self.state == STATE_READY and self.last_activity_at is not None:
            idle_seconds = round(max(0.0, now - self.last_activity_at), 2)

        startup_elapsed_seconds: float | None = None
        if self.state in STARTING_STATES and self.started_at is not None:
            startup_elapsed_seconds = round(max(0.0, now - self.started_at), 2)

        return {
            "state": self.state,
            "state_label": STATE_LABELS.get(self.state, self.state),
            "stage_message": self.stage_message,
            "session_name": self.config.session_name,
            "gpu": self.config.gpu,
            "profile": self.active_profile,
            "pending_profile": (
                self.pending_profile
                if self.is_switching or self.state == STATE_STOPPING
                else None
            ),
            "switching": self.is_switching,
            "available_profiles": [
                {
                    "profile": model.profile,
                    "model_id": model.model_id,
                    "hf_repo": model.hf_repo,
                    "backend": model.backend,
                    "description": model.description,
                }
                for model in self.catalog.values()
                if model.llm_enabled
            ],
            "idle_seconds": idle_seconds,
            "idle_timeout_seconds": self.config.idle_timeout_seconds,
            "startup_elapsed_seconds": startup_elapsed_seconds,
            "last_error": self.last_error,
            "previous_error": self.previous_error,
            "active_requests": self.active_requests,
            "model_id": self.effective_model_id,
            "model_alias": self.config.model_alias,
            "upstream_port": self.config.upstream_port,
        }

    def get_fallback_models_payload(self) -> dict[str, Any]:
        """Return valid OpenAI /v1/models payload even when Colab is offline."""
        created = int(time.time())
        ids: list[str] = [self.active_model.hf_repo]
        for extra in self.catalog_model_ids():
            if extra not in ids:
                ids.append(extra)
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": created,
                    "owned_by": "colab-ai-node",
                }
                for model_id in ids
            ],
        }

    def catalog_model_ids(self) -> list[str]:
        """Return the alias plus one selectable model ID per LLM-enabled profile."""
        ids: list[str] = []
        if self.config.model_alias:
            ids.append(self.config.model_alias)
        for model in self.catalog.values():
            if model.llm_enabled and model.model_id not in ids:
                ids.append(model.model_id)
        return ids

    def resolve_upstream_model(self, requested_model: str | None) -> str | None:
        """Map the alias or active profile's model IDs to the real upstream model ID."""
        if not requested_model:
            return self.upstream_model_id
        if (
            requested_model in self._model_ids_of_active_profile()
            and self.upstream_model_id
            and self.upstream_model_id != requested_model
        ):
            return self.upstream_model_id
        return requested_model

    async def request_profile(self, profile: str) -> str:
        """Select the profile serving the next requests.

        Returns "active" when it is already the active profile (the caller proceeds
        normally) or "switching" when a single-flight stop-then-start switch runs.
        The latest requested profile wins when several switches overlap.
        """
        if profile not in self.catalog:
            raise ValueError(f"未知的 profile：{profile}")
        async with self._lock:
            if self.is_switching:
                self.pending_profile = profile
                return "switching"
            if profile == self.active_profile:
                # Re-selecting the active profile cancels a retarget recorded while stopping.
                self.pending_profile = None
                return "active"
            self.pending_profile = profile
            if self.state == STATE_IDLE:
                # Nothing is running: just retarget, the caller wakes it up.
                self._apply_pending_profile()
                return "active"
            if self.state == STATE_STOPPING:
                # An explicit stop is in progress: remember the target and apply it
                # only after the stop succeeds; never boot from here.
                return "active"
            self.stage_message = (
                f"正在切換模型至 {profile_model_id(profile)}，"
                "將先關閉目前的 Colab 再以新設定重新開機..."
            )
            self._switch_task = asyncio.create_task(self._switch_flow())
            return "switching"

    async def _server_has_no_sessions(self) -> bool:
        """True only when `colab sessions` reports zero assignments on the server.

        Any listed assignment, including an unnamed `[?]` orphan left by an
        interrupted `colab new`, may still bill, so it never counts as stopped.
        """
        try:
            rc, out, _err = await self._run_command(["colab", "sessions"], 30.0)
        except Exception as exc:
            logger.debug("colab sessions check failed: %s", exc)
            return False
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        # Tolerate CLI noise (update banners, "Pruned N stale..."), but every
        # listed assignment, named or `[?]`, carries "| Hardware:".
        return (
            rc == 0
            and NO_SERVER_SESSIONS_LINE in lines
            and not any(ASSIGNMENT_LINE_MARKER in line for line in lines)
        )

    def _apply_pending_profile(self) -> None:
        if self.pending_profile and self.pending_profile in self.catalog:
            self.active_profile = self.pending_profile
        self.pending_profile = None
        self.upstream_model_id = None

    async def _switch_flow(self) -> None:
        try:
            snapshot = await self.shutdown_colab(reason="switch")
            async with self._lock:
                if snapshot.get("state") != STATE_IDLE:
                    # The old VM could not be stopped; never start a second one.
                    target = self.pending_profile
                    self.pending_profile = None
                    self.stage_message = (
                        f"切換至 {target} 前關閉 Colab 失敗，已取消切換，稍後將自動重試關機。"
                    )
                    return
                self._apply_pending_profile()
            await self.ensure_starting(from_switch=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Profile switch failed: %s", exc)
            async with self._lock:
                self.pending_profile = None
                self.last_error = f"切換模型失敗：{exc}"

    async def ensure_starting(self, from_switch: bool = False) -> bool:
        """Idempotently trigger the background Colab startup flow under single-flight lock."""
        async with self._lock:
            if self.state == STATE_READY:
                return False
            if self.is_switching and not from_switch:
                # The switch flow starts the new profile itself once shutdown completes.
                return False
            if (
                self.state in STARTING_STATES
                and self._startup_task is not None
                and not self._startup_task.done()
            ):
                return False
            if self.state == STATE_STOPPING or (
                self._shutdown_task is not None
                and not self._shutdown_task.done()
            ):
                return False

            if self.last_error:
                self.previous_error = self.last_error
            self.last_error = None
            self.error_since = None
            self.state = STATE_CREATING_SESSION
            self.stage_message = (
                f"正在檢查並建立 Colab {self.config.gpu} 執行階段"
                f"（{self.config.session_name}）..."
            )
            self.started_at = self._clock()
            self._startup_task = asyncio.create_task(self._startup_flow())
            return True

    async def _set_stage(self, new_state: str, message: str) -> None:
        async with self._lock:
            if self.state == STATE_STOPPING:
                raise asyncio.CancelledError("Shutdown requested")
            self.state = new_state
            self.stage_message = message

    async def _terminate_ssh_process(self) -> None:
        proc = self.ssh_process
        self.ssh_process = None
        if proc is None:
            return
        if getattr(proc, "returncode", None) is not None:
            return
        try:
            proc.terminate()
        except ProcessLookupError:
            return
        except Exception as exc:
            logger.debug("Error terminating SSH process: %s", exc)
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except Exception as exc:
                logger.debug("Error killing SSH process: %s", exc)
        except Exception as exc:
            logger.debug("Error waiting for SSH process termination: %s", exc)

    async def _create_colab_session(self) -> None:
        rc, out, err = await self._run_command(
            [
                "colab",
                "--logtostderr",
                "new",
                "-s",
                self.config.session_name,
                "--gpu",
                self.config.gpu,
            ],
            180.0,
        )
        if rc != 0:
            detail = (err or out).strip() or f"exit code {rc}"
            raise RuntimeError(f"colab new 建立失敗：{detail}")

    async def _test_colab_ssh(self, pubkey_path: str) -> tuple[int, str, str]:
        return await self._run_command(
            [
                "colab",
                "ssh",
                "-s",
                self.config.session_name,
                "-i",
                pubkey_path,
                "--",
                "true",
            ],
            60.0,
        )

    async def _startup_flow(self) -> None:
        """Execute the 5-step Colab provisioning, bootstrap, SSH tunnel, and readiness flow."""
        api_key = ""
        encoded_bootstrap = ""
        try:
            # Step 1: Resolve SSH keys and ensure Colab session exists
            pubkey_path, privkey_path = self._resolve_ssh_keys()
            rc_sess, out_sess, _ = await self._run_command(
                ["colab", "sessions"], 30.0
            )
            exists = rc_sess == 0 and session_exists_in_output(
                out_sess, self.config.session_name
            )
            if not exists:
                await self._set_stage(
                    STATE_CREATING_SESSION,
                    f"正在建立 Colab {self.config.gpu} 執行階段（{self.config.session_name}）...",
                )
                await self._create_colab_session()
            else:
                await self._set_stage(
                    STATE_CREATING_SESSION,
                    f"已偵測到執行中的 Session '{self.config.session_name}'，正在驗證 SSH 連線...",
                )

            # Step 2: Test colab ssh; auto stop + recreate once if HTTP 404
            rc_ssh, out_ssh, err_ssh = await self._test_colab_ssh(pubkey_path)
            if rc_ssh != 0 and is_colab_ssh_404(out_ssh, err_ssh):
                logger.warning(
                    "Detected HTTP 404 on colab ssh for '%s'; stopping and recreating once.",
                    self.config.session_name,
                )
                await self._set_stage(
                    STATE_CREATING_SESSION,
                    "偵測到 Colab SSH 回傳 HTTP 404（舊區域映像），正在自動重建執行階段...",
                )
                await self._run_command(
                    ["colab", "stop", "-s", self.config.session_name], 60.0
                )
                await self._create_colab_session()
                rc_ssh, out_ssh, err_ssh = await self._test_colab_ssh(
                    pubkey_path
                )

            if rc_ssh != 0:
                detail = (err_ssh or out_ssh).strip() or f"exit code {rc_ssh}"
                raise RuntimeError(f"colab ssh 連線驗證失敗：{detail}")

            # Step 3: Generate in-memory 24-byte NODE_API_KEY and deploy Gateway
            await self._set_stage(
                STATE_DEPLOYING_GATEWAY,
                f"正在遠端同步程式碼並啟動 Gateway（Profile: {self.active_profile}）...",
            )
            api_key = secrets.token_urlsafe(24)
            self.upstream_api_key = api_key
            remote_script = build_remote_bootstrap_script(
                repo_url=self.config.repo_url,
                profile=self.active_profile,
                auth_user=self.config.auth_user,
                api_key=api_key,
                hf_token=self.config.hf_token,
            )
            encoded_bootstrap = base64.b64encode(
                remote_script.encode("utf-8")
            ).decode("ascii")
            launcher = f"echo {encoded_bootstrap} | base64 -d | bash"
            rc_boot, out_boot, err_boot = await self._run_command(
                [
                    "colab",
                    "ssh",
                    "-s",
                    self.config.session_name,
                    "-i",
                    pubkey_path,
                    "--",
                    "bash",
                    "-lc",
                    launcher,
                ],
                300.0,
            )
            if rc_boot != 0:
                raw_detail = (
                    (err_boot or out_boot).strip() or f"exit code {rc_boot}"
                )
                safe_detail = _redact_secrets(
                    raw_detail,
                    [api_key, self.config.hf_token, encoded_bootstrap],
                )
                raise RuntimeError(f"遠端啟動 Gateway 失敗：{safe_detail}")

            # Step 4: Start OpenSSH Local Port Forwarding to internal upstream port
            await self._set_stage(
                STATE_STARTING_SSH,
                f"正在啟動本機 SSH Port Forwarding（{self.config.upstream_host_port} -> Colab :8000）...",
            )
            await self._terminate_ssh_process()
            ssh_cmd = build_ssh_forward_command(
                session_name=self.config.session_name,
                pubkey_path=pubkey_path,
                privkey_path=privkey_path,
                upstream_port=self.config.upstream_port,
                upstream_host=self.config.upstream_host,
            )
            self.ssh_process = await self._spawn_ssh(ssh_cmd)

            # Step 5: Poll upstream readiness until HTTP 200
            await self._set_stage(
                STATE_LOADING_MODEL,
                "SSH 通道已建立，正在等待遠端 Gateway 與預設模組／模型載入就緒...",
            )
            deadline = self._clock() + self.config.ready_timeout_seconds
            while True:
                if (
                    self.ssh_process is not None
                    and getattr(self.ssh_process, "returncode", None)
                    is not None
                ):
                    raise RuntimeError(
                        f"SSH 轉發程序提前退出（exit code: {self.ssh_process.returncode}）"
                    )

                ok, model_ids = await self._probe_upstream_models(
                    self.config.upstream_base_url,
                    self.upstream_api_key,
                )
                if ok:
                    async with self._lock:
                        if self.state == STATE_STOPPING:
                            raise asyncio.CancelledError("Shutdown requested")
                        self.upstream_model_id = (
                            model_ids[0]
                            if model_ids
                            else self.active_model.hf_repo
                        )
                        self.state = STATE_READY
                        self.stage_message = (
                            f"Colab {self.config.gpu} 已就緒（模型：{self.upstream_model_id}）"
                        )
                        self.last_activity_at = self._clock()
                        self.last_error = None
                        self.previous_error = None
                    logger.info(
                        "Colab AI Node ready on %s (model=%s)",
                        self.config.upstream_host_port,
                        self.upstream_model_id,
                    )
                    return

                if self._clock() >= deadline:
                    raise TimeoutError(
                        f"等待遠端 Gateway 就緒逾時（超過 {int(self.config.ready_timeout_seconds)} 秒）。"
                    )
                await self._sleep(self.config.ready_poll_interval_seconds)

        except asyncio.CancelledError:
            await self._terminate_ssh_process()
            raise
        except Exception as exc:
            safe_msg = _redact_secrets(
                str(exc),
                [api_key, self.config.hf_token, encoded_bootstrap],
            )
            logger.error("Colab auto-wakeup failed: %s", safe_msg)
            await self._terminate_ssh_process()
            async with self._lock:
                if self.state != STATE_STOPPING:
                    self.state = STATE_ERROR
                    self.error_since = self._clock()
                    self.last_error = safe_msg
                    self.previous_error = safe_msg
                    self.stage_message = f"自動喚醒失敗：{safe_msg}"
                    self.upstream_api_key = ""
                    self.upstream_model_id = None

    async def _shutdown_flow(
        self,
        reason: str,
        startup_task: asyncio.Task[None] | None,
    ) -> dict[str, Any]:
        if startup_task is not None:
            try:
                await startup_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        completed = False
        stop_error: str | None = None
        try:
            await self._terminate_ssh_process()
            rc, out, err = await self._run_command(
                ["colab", "stop", "-s", self.config.session_name], 60.0
            )
            if (
                rc != 0
                and "not found" in f"{out}\n{err}".lower()
                and await self._server_has_no_sessions()
            ):
                logger.info(
                    "colab stop -s %s returned %s but the session no longer exists; treating as stopped.",
                    self.config.session_name,
                    rc,
                )
            elif rc != 0:
                stop_error = (err or out).strip() or f"exit code {rc}"
                logger.warning(
                    "colab stop -s %s returned %s: %s",
                    self.config.session_name,
                    rc,
                    stop_error,
                )
            completed = True
        except Exception as exc:
            stop_error = str(exc)
            logger.warning("colab stop failed: %s", exc)
            completed = True
        finally:
            if not completed:
                # Cancelled mid-way: never leave the state machine stuck in STOPPING.
                self._startup_task = None
                self._shutdown_task = None
                # Keep it in ERROR so the watchdog retries `colab stop` later.
                self.state = STATE_ERROR
                self.error_since = self._clock()
                self.stage_message = "關機流程被中斷，稍後將自動重試關閉 Colab。"
                self.last_error = "關機流程被中斷"
                self._shutdown_reason_override = None
                if not self.is_switching:
                    self.pending_profile = None

        async with self._lock:
            self._startup_task = None
            self._shutdown_task = None
            effective_reason = self._shutdown_reason_override or reason
            self._shutdown_reason_override = None
            if stop_error:
                # `colab stop` failed: the VM may still bill, so let the watchdog retry.
                self.state = STATE_ERROR
                self.error_since = self._clock()
                self.stage_message = f"關閉 Colab 失敗，稍後將自動重試：{stop_error}"
                if not self.is_switching:
                    # F4: a retarget requested during this stop is dropped on failure.
                    self.pending_profile = None
            else:
                self.state = STATE_IDLE
                self.error_since = None
                if not self.is_switching and self.pending_profile:
                    # F4: apply a retarget requested while stopping only once stopped.
                    self._apply_pending_profile()
                if effective_reason == "idle_timeout":
                    self.stage_message = "已因閒置自動關機，收到下一次請求時將重新喚醒。"
                elif effective_reason == "switch":
                    self.stage_message = "已關閉舊的 Colab，正在以新模型設定重新開機..."
                else:
                    self.stage_message = "Colab 已關機，待命中。"
            self.last_error = stop_error
            self.started_at = None
            self.last_activity_at = None
            self.upstream_api_key = ""
            self.upstream_model_id = None
            return self.get_status_snapshot()

    async def shutdown_colab(self, reason: str = "manual") -> dict[str, Any]:
        """Single-flight shutdown: terminate SSH tunnel and stop Colab session."""
        existing_task: asyncio.Task[dict[str, Any]] | None = None
        new_task: asyncio.Task[dict[str, Any]] | None = None

        async with self._lock:
            if (
                reason != "switch"
                and self.is_switching
                and asyncio.current_task() is not self._switch_task
            ):
                # An explicit stop (e.g. manual) overrides a pending model switch:
                # the switch must not boot a new VM after the user asked to stop.
                assert self._switch_task is not None
                self._switch_task.cancel()
                self._switch_task = None
                self.pending_profile = None
                self._shutdown_reason_override = reason
            if (
                self._shutdown_task is not None
                and not self._shutdown_task.done()
            ):
                existing_task = self._shutdown_task
            else:
                self.state = STATE_STOPPING
                self.stage_message = (
                    "閒置逾時，正在自動關閉 Colab 以節省點數..."
                    if reason == "idle_timeout"
                    else "正在關閉 SSH 通道與 Colab 執行階段..."
                )
                startup_to_cancel: asyncio.Task[None] | None = None
                if (
                    self._startup_task is not None
                    and not self._startup_task.done()
                ):
                    startup_to_cancel = self._startup_task
                    startup_to_cancel.cancel()
                new_task = asyncio.create_task(
                    self._shutdown_flow(reason, startup_to_cancel)
                )
                self._shutdown_task = new_task

        if existing_task is not None:
            return await asyncio.shield(existing_task)
        assert new_task is not None
        return await asyncio.shield(new_task)

    async def mark_upstream_disconnected(self, error_detail: str) -> None:
        """Self-heal from stale ready state when upstream SSH/Colab transport fails."""
        should_clean = False
        async with self._lock:
            if self.state == STATE_READY:
                should_clean = True
                self.state = STATE_ERROR
                self.error_since = self._clock()
                self.last_error = f"上游連線中斷：{error_detail}"
                self.previous_error = self.last_error
                self.stage_message = (
                    "偵測到遠端 Colab 或 SSH 通道已斷線，已重設狀態，下次請求將自動重新喚醒。"
                )
                self.last_activity_at = None
                self.started_at = None
                self.upstream_api_key = ""
                self.upstream_model_id = None
        if should_clean:
            logger.warning(
                "Upstream disconnected while ready; resetting state: %s",
                error_detail,
            )
            await self._terminate_ssh_process()

    async def check_idle_and_shutdown(self) -> bool:
        """Atomically verify idle timeout under lock and trigger single-flight shutdown."""
        shutdown_task: asyncio.Task[dict[str, Any]] | None = None
        async with self._lock:
            now = self._clock()
            idle_ready = (
                self.state == STATE_READY
                and self.active_requests == 0
                and self.last_activity_at is not None
                and (now - self.last_activity_at)
                >= self.config.idle_timeout_seconds
            )
            # A failed wake-up or dropped tunnel may leave the remote VM billing:
            # stop it once the error state has persisted for the idle timeout.
            stale_error = (
                self.state == STATE_ERROR
                and self.active_requests == 0
                and self.error_since is not None
                and (now - self.error_since) >= self.config.idle_timeout_seconds
                and (self._startup_task is None or self._startup_task.done())
            )
            if (idle_ready or stale_error) and (
                self._shutdown_task is None or self._shutdown_task.done()
            ):
                self.state = STATE_STOPPING
                self.stage_message = "閒置逾時，正在自動關閉 Colab 以節省點數..."
                shutdown_task = asyncio.create_task(
                    self._shutdown_flow("idle_timeout", None)
                )
                self._shutdown_task = shutdown_task

        if shutdown_task is not None:
            logger.info(
                "Colab idle timeout reached (>= %.1fs); shutting down session '%s'.",
                self.config.idle_timeout_seconds,
                self.config.session_name,
            )
            await asyncio.shield(shutdown_task)
            return True
        return False

    async def _watchdog_loop(self) -> None:
        while True:
            await self._sleep(self.config.watchdog_interval_seconds)
            try:
                await self.check_idle_and_shutdown()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Idle watchdog iteration failed: %s", exc)

    def start_watchdog(self) -> None:
        """Start background periodic idle-shutdown watchdog."""
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def close_local_resources(self) -> None:
        """Stop background tasks and local SSH tunnel without stopping remote Colab VM."""
        if self._switch_task is not None and not self._switch_task.done():
            self._switch_task.cancel()
            try:
                await self._switch_task
            except asyncio.CancelledError:
                pass
            self._switch_task = None

        if self._watchdog_task is not None and not self._watchdog_task.done():
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None

        if self._startup_task is not None and not self._startup_task.done():
            self._startup_task.cancel()
            try:
                await self._startup_task
            except asyncio.CancelledError:
                pass
            self._startup_task = None

        await self._terminate_ssh_process()
