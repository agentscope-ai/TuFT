"""In-memory state containers backing the FastAPI endpoints."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Dict, TypeVar

from pydantic import BaseModel, Field
from tinker import types

from .auth import AuthenticationDB, User
from .checkpoints import CheckpointRecord
from .config import AppConfig, ModelCapability
from .exceptions import SessionNotFoundException, UserMismatchException
from .futures import FutureStore
from .persistence import get_redis_store, is_persistence_enabled, load_record, save_record
from .sampling_controller import SamplingController
from .training_controller import TrainingController, TrainingRunRecord


logger = logging.getLogger(__name__)


T = TypeVar("T")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class SessionRecord(BaseModel):
    """Session record with persistence support.

    Sessions are permanent records (no TTL) as they represent user sessions
    that may need to be accessed at any time.
    """

    session_id: str
    tags: list[str]
    user_metadata: dict[str, str] | None = None
    user_id: str
    sdk_version: str
    created_at: datetime = Field(default_factory=_now)
    last_heartbeat: datetime = Field(default_factory=_now)


class SessionManager:
    """Maintains session metadata and heartbeats so other controllers can enforce ownership."""

    REDIS_KEY_PREFIX = "session"

    def __init__(self) -> None:
        self._sessions: Dict[str, SessionRecord] = {}
        self._restore_from_redis()

    def _build_key(self, session_id: str) -> str:
        return get_redis_store().build_key(self.REDIS_KEY_PREFIX, session_id)

    def _restore_from_redis(self) -> None:
        if not is_persistence_enabled():
            return
        store = get_redis_store()
        pattern = store.build_key(self.REDIS_KEY_PREFIX, "*")
        for key in store.keys(pattern):
            record = load_record(key, SessionRecord)
            if record is not None:
                self._sessions[record.session_id] = record

    def _save_session(self, session_id: str) -> None:
        """Save session to Redis (no TTL - permanent record)."""
        if not is_persistence_enabled():
            return
        record = self._sessions.get(session_id)
        if record is not None:
            save_record(self._build_key(session_id), record)

    def _delete_session(self, session_id: str) -> None:
        if not is_persistence_enabled():
            return
        get_redis_store().delete(self._build_key(session_id))

    def create_session(self, request: types.CreateSessionRequest, user: User) -> SessionRecord:
        """Create a new session for the given user and request."""
        session_id = str(uuid.uuid4())
        record = SessionRecord(
            session_id=session_id,
            tags=request.tags,
            user_id=user.user_id,
            user_metadata=request.user_metadata,
            sdk_version=request.sdk_version,
        )
        self._sessions[session_id] = record
        self._save_session(session_id)
        return record

    def require(self, session_id: str) -> SessionRecord:
        record = self._sessions.get(session_id)
        if record is None:
            raise SessionNotFoundException(session_id)
        return record

    def heartbeat(self, session_id: str, user_id: str) -> None:
        record = self.require(session_id)
        if record.user_id != user_id:
            raise UserMismatchException()
        record.last_heartbeat = _now()
        self._save_session(session_id)

    def list_sessions(self, user_id: str) -> list[str]:
        return [k for k, v in self._sessions.items() if v.user_id == user_id]


class SupportedModelInfo(types.SupportedModel):
    """``SupportedModel`` extended with TuFT's per-model capability roles.

    tinker's ``SupportedModel`` ignores unknown JSON keys, so existing SDK
    clients parse this response unchanged while capability-aware clients (and
    plain HTTP callers) can read ``capabilities`` to avoid unsupported calls.
    """

    capabilities: list[ModelCapability]


class ServerCapabilitiesResponse(types.GetServerCapabilitiesResponse):
    """Server capabilities response carrying per-model capability roles."""

    supported_models: list[SupportedModelInfo]  # type: ignore[assignment]


class ServerState:
    """Application-wide container that wires controllers together
    and exposes a simple façade to FastAPI.
    """

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.config.ensure_directories()
        self.config.check_validity()
        self.sessions = SessionManager()
        self.training = TrainingController(self.config)
        self.sampling = SamplingController(self.config)
        from .backends.fsdp_training_backend import FSDPTrainingBackend
        from .backends.sampling_backend import DPSamplingBackend
        from .backends.training_backend import HFTrainingBackend

        for model in self.config.supported_models:
            if model.sampling.borrowing.enabled:
                training_backend = self.training.training_backends[model.model_name]
                sampling_backend = self.sampling._base_backends[model.model_name]
                # CPU dummy factories intentionally do not allocate the GPU pool.
                if isinstance(sampling_backend, DPSamplingBackend) and isinstance(
                    training_backend, (HFTrainingBackend, FSDPTrainingBackend)
                ):
                    training_backend.scheduler = sampling_backend.scheduler
        self.auth_db = AuthenticationDB(self.config.authorized_users)
        self.future_store = FutureStore()

    async def async_init(self) -> None:
        """Put any async initialization logic here"""
        from .backends.fsdp_training_backend import FSDPTrainingBackend
        from .backends.sampling_backend import DPSamplingBackend
        from .backends.training_backend import HFTrainingBackend

        for model in self.config.supported_models:
            if model.sampling.borrowing.enabled:
                training = self.training.training_backends[model.model_name]
                sampling = self.sampling._base_backends[model.model_name]
                if isinstance(training, FSDPTrainingBackend) and isinstance(
                    sampling, DPSamplingBackend
                ):
                    await training.async_init()
                    assignments = await asyncio.gather(
                        *(actor.get_device_assignment.remote() for actor in training._actors)
                    )
                    sampling.borrowed_sampler.configure_fsdp_placement(assignments)
                    descriptors = await asyncio.gather(
                        *(actor.export_shared_base_weights.remote() for actor in training._actors)
                    )
                    await sampling.borrowed_sampler.engine.configure_shared_weights.remote(
                        descriptors
                    )
                if isinstance(training, HFTrainingBackend) and isinstance(
                    sampling, DPSamplingBackend
                ):
                    trainer_device = await training.model.get_device_assignment.remote()
                    sampling.borrowed_sampler.configure_shared_placement([trainer_device])
                    sampler_device = (
                        await sampling.borrowed_sampler.engine.get_device_assignment.remote()
                    )
                    if not trainer_device["gpus"] or trainer_device != sampler_device:
                        raise RuntimeError(
                            "Shared-weight borrowing requires trainer and flex sampler "
                            "on the same GPU; "
                            f"got {trainer_device} and {sampler_device}. "
                            "Use an otherwise idle Ray cluster with the configured GPU count."
                        )
                    engine = sampling.borrowed_sampler.engine
                    descriptors = await training.model.export_shared_base_weights.remote()
                    await engine.configure_shared_weights.remote(descriptors)

                if isinstance(sampling, DPSamplingBackend):
                    engine = sampling.borrowed_sampler.engine

                    async def transition(
                        training_phase: bool, target=engine, trainer=training
                    ) -> None:
                        if isinstance(trainer, FSDPTrainingBackend):
                            trainer.check_execution_health()
                        await target.set_training_phase.remote(training_phase)

                    assert sampling.scheduler is not None
                    sampling.scheduler.set_phase_transition(transition)
        await self.sampling.async_init()
        await self._restore_from_checkpoints()

    async def shutdown(self) -> None:
        """Shut down all backends and release resources (Ray actors, GPU memory)."""
        # Drain shared-GPU reservations before either side's actors are killed.
        for backend in self.sampling._base_backends.values():
            scheduler = getattr(backend, "scheduler", None)
            if scheduler is not None:
                await scheduler.close()
        try:
            # CUDA IPC consumers must release their aliases before the trainer
            # that owns the underlying allocations exits.
            await self.sampling.shutdown()
        except Exception:
            logger.exception("Failed to shut down sampling backends")
        try:
            await self.training.shutdown()
        except Exception:
            logger.exception("Failed to shut down training backends")

    async def _restore_from_checkpoints(self) -> None:
        """Restore server state from checkpoints after Redis restore.

        This method handles checkpoint-based recovery:
        1. For each training run restored from Redis, create adapter and load latest checkpoint
        2. Mark ALL futures created after checkpoint's future_id as failed
        3. For training runs without checkpoints, mark all futures as failed
        4. Mark all pending sample futures as failed
        """
        self.future_store.mark_pending_sample_futures_failed()

        # Restore training runs (adapter + checkpoint)
        for model_id, record in self.training.training_runs.items():
            if record.corrupted:
                # A corrupted run cannot restore an adapter, so none of its
                # pending operations can ever complete. Fail them explicitly
                # instead of leaving clients polling TryAgainResponse forever.
                self.future_store.mark_model_pending_futures_failed(
                    model_id=model_id,
                    error_message=(
                        f"Training run {model_id} is corrupted and could not be restored; "
                        "the pending operation cannot complete."
                    ),
                )
                continue
            if record.backend is None:
                # Known model restored with its training capability disabled:
                # its pending operations can never complete on this server, so
                # fail them deterministically instead of leaving clients
                # polling forever. The run itself stays.
                self.future_store.mark_model_pending_futures_failed(
                    model_id=model_id,
                    error_message=(
                        f"Training capability for model {record.base_model} is "
                        "disabled on this server; the pending operation cannot "
                        "complete. Re-enable the capability and retry."
                    ),
                )
                continue
            latest_ckpt = await self.training.restore_from_checkpoint(model_id)

            if latest_ckpt is None:
                self.future_store.mark_futures_failed_after_checkpoint(
                    model_id=model_id,
                    checkpoint_future_id=None,
                    error_message=f"No checkpoint found for model {model_id}. Please retry.",
                )
            else:
                self.future_store.mark_futures_failed_after_checkpoint(
                    model_id=model_id,
                    checkpoint_future_id=latest_ckpt.future_id,
                    error_message=(
                        f"Server restored from checkpoint {latest_ckpt.checkpoint_id}. "
                        "Operations after this checkpoint need to be retried."
                    ),
                )

    def create_session(self, request: types.CreateSessionRequest, user: User) -> SessionRecord:
        return self.sessions.create_session(request, user)

    def heartbeat(self, session_id: str, user_id: str) -> None:
        self.sessions.heartbeat(session_id, user_id)

    async def create_model(
        self,
        session_id: str,
        base_model: str,
        lora_config: types.LoraConfig,
        model_owner: str,
        user_metadata: dict[str, str] | None,
    ) -> TrainingRunRecord:
        self.sessions.require(session_id)
        return await self.training.create_model(
            session_id=session_id,
            base_model=base_model,
            lora_config=lora_config,
            model_owner=model_owner,
            user_metadata=user_metadata,
        )

    def build_supported_models(self) -> list[SupportedModelInfo]:
        """Common supported-model metadata, built from configuration.

        Deliberately not routed through a controller: either side may be
        disabled for a model, but the model itself is still part of the
        service's advertised surface.
        """
        return [
            SupportedModelInfo(
                model_name=model.model_name,
                max_context_length=model.max_model_len,
                capabilities=model.capabilities,
            )
            for model in self.config.supported_models
        ]

    def get_user(self, api_key: str) -> User | None:
        return self.auth_db.authenticate(api_key)

    async def run_forward(
        self,
        model_id: str,
        user_id: str,
        data: list[types.Datum],
        loss_fn: types.LossFnType,
        loss_fn_config: dict[str, float] | None,
        seq_id: int | None,
        *,
        backward: bool,
    ) -> types.ForwardBackwardOutput:
        return await self.training.run_forward(
            model_id=model_id,
            user_id=user_id,
            data=data,
            loss_fn=loss_fn,
            loss_fn_config=loss_fn_config,
            seq_id=seq_id,
            backward=backward,
        )

    async def run_optim_step(
        self, model_id: str, user_id: str, params: types.AdamParams, seq_id: int | None
    ) -> types.OptimStepResponse:
        return await self.training.run_optim_step(
            model_id=model_id, user_id=user_id, params=params, seq_id=seq_id
        )

    async def create_sampling_session(
        self,
        session_id: str,
        base_model: str | None,
        model_path: str | None,
        user_id: str,
        *,
        session_seq_id: int,
    ) -> str:
        self.sessions.require(session_id)
        return await self.sampling.create_sampling_session(
            session_id=session_id,
            user_id=user_id,
            base_model=base_model,
            model_path=model_path,
            session_seq_id=session_seq_id,
        )

    async def run_sample(self, request: types.SampleRequest, user_id: str) -> types.SampleResponse:
        return await self.sampling.run_sample(request, user_id=user_id)

    async def save_checkpoint(
        self,
        model_id: str,
        user_id: str,
        name: str | None,
        checkpoint_type: types.CheckpointType,
        seq_id: int | None = None,
    ) -> CheckpointRecord:
        current_future_id = self.future_store.get_current_future_id()
        return await self.training.save_checkpoint(
            model_id=model_id,
            user_id=user_id,
            name=name,
            checkpoint_type=checkpoint_type,
            future_id=current_future_id,
            seq_id=seq_id,
        )

    async def load_checkpoint(
        self, model_id: str, user_id: str, path: str, optimizer: bool, seq_id: int | None = None
    ) -> None:
        # Stamp the seeded checkpoint with this operation's future_id so that, on
        # restart, futures are failed relative to the load itself and the completed
        # load_weights future is preserved (see _restore_from_checkpoints).
        current_future_id = self.future_store.get_current_future_id()
        return await self.training.load_checkpoint(
            model_id=model_id,
            user_id=user_id,
            path=path,
            optimizer=optimizer,
            seq_id=seq_id,
            future_id=current_future_id,
        )

    def delete_checkpoint(self, model_id: str, user_id: str, checkpoint_id: str) -> None:
        self.training.delete_checkpoint(model_id, user_id, checkpoint_id)

    def list_checkpoints(self, model_id: str, user_id: str) -> list[types.Checkpoint]:
        return self.training.list_checkpoints(model_id, user_id)

    def list_user_checkpoints(self, user_id: str) -> list[types.Checkpoint]:
        return self.training.list_user_checkpoints(user_id)

    def set_checkpoint_visibility(
        self,
        model_id: str,
        user_id: str,
        checkpoint_id: str,
        *,
        public: bool,
    ) -> None:
        self.training.set_visibility(
            model_id=model_id,
            user_id=user_id,
            checkpoint_id=checkpoint_id,
            public=public,
        )

    def get_weights_info(self, tinker_path: str, user_id: str) -> types.WeightsInfoResponse:
        parsed = types.ParsedCheckpointTinkerPath.from_tinker_path(tinker_path)
        return self.training.get_weights_info(parsed.training_run_id, user_id)

    def build_archive_url(
        self,
        model_id: str,
        user_id: str,
        checkpoint_id: str,
    ) -> types.CheckpointArchiveUrlResponse:
        return self.training.build_archive_url(model_id, user_id, checkpoint_id)

    def list_training_runs(
        self, *, user_id: str, limit: int | None = None, offset: int = 0
    ) -> types.TrainingRunsResponse:
        return self.training.list_training_runs(user_id=user_id, limit=limit, offset=offset)

    def get_training_run_view(self, model_id: str, user_id: str) -> types.TrainingRun:
        return self.training.get_training_run_view(model_id, user_id)

    def get_training_run_record(self, model_id: str, user_id: str):
        """Get the training run record directly (not the view)."""
        return self.training.get_run_record(model_id, user_id)

    def get_model_info(self, model_id: str, user_id: str) -> types.GetInfoResponse:
        return self.training.get_model_info(model_id, user_id=user_id)

    async def unload_model(self, model_id: str, user_id: str) -> None:
        await self.training.unload_model(model_id, user_id=user_id)
        await self.sampling.evict_model(model_id, user_id=user_id)

    def get_session_overview(self, session_id: str, user_id: str) -> types.GetSessionResponse:
        record = self.sessions.require(session_id)
        if record.user_id != user_id:
            raise UserMismatchException()
        training_run_ids = [
            run_id
            for run_id, run in self.training.training_runs.items()
            if run.session_id == session_id
        ]
        sampler_ids = [
            sid
            for sid, record in self.sampling.sampling_sessions.items()
            if record.session_id == session_id
        ]
        return types.GetSessionResponse(training_run_ids=training_run_ids, sampler_ids=sampler_ids)

    def list_sessions(
        self, user_id: str, *, limit: int | None = None, offset: int = 0
    ) -> types.ListSessionsResponse:
        sessions = self.sessions.list_sessions(user_id=user_id)
        total = len(sessions)
        start = min(offset, total)
        if limit is None:
            subset = sessions[start:]
        else:
            subset = sessions[start : min(start + limit, total)]
        return types.ListSessionsResponse(sessions=subset)

    def get_sampler_info(self, sampler_id: str, user_id: str) -> types.GetSamplerResponse:
        return self.sampling.get_sampler_info(
            sampler_id=sampler_id,
            user_id=user_id,
            default_base_model=self.config.supported_models[0].model_name,
        )
