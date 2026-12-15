"""Selectable LLM catalog: one OpenAI model ID per LLM-enabled profile."""

# 1. Standard Library
from dataclasses import dataclass
import logging
from pathlib import Path

# 3. Local Application / Library
from colab_node.config import DEFAULT_LLM_MODEL_HF_REPO, PROFILES_DIR, load_config


logger = logging.getLogger("colab_node.local_proxy")

PROFILE_MODEL_PREFIX = "colab-"


@dataclass(frozen=True)
class ProfileModel:
    """An LLM the proxy can wake up, identified by the profile that serves it."""

    profile: str
    hf_repo: str
    backend: str
    llm_enabled: bool = True
    description: str = ""

    @property
    def model_id(self) -> str:
        return profile_model_id(self.profile)


def profile_model_id(profile: str) -> str:
    """Return the public model ID (e.g. `colab-vllm-moe`) for a profile."""
    return f"{PROFILE_MODEL_PREFIX}{profile}"


def _read_profile_model(profile: str) -> ProfileModel:
    node_cfg = load_config(
        profile=profile,
        env={"NODE_API_KEY": "local-proxy-profile-lookup"},
    )
    return ProfileModel(
        profile=profile,
        hf_repo=node_cfg.llm.model_hf_repo or DEFAULT_LLM_MODEL_HF_REPO,
        backend=str(node_cfg.llm.backend),
        llm_enabled=bool(node_cfg.llm.enabled),
        description=str(node_cfg.description or ""),
    )


def load_profile_model(profile: str) -> ProfileModel:
    """Load one profile's LLM metadata, falling back to defaults when unreadable."""
    try:
        return _read_profile_model(profile)
    except Exception as exc:
        logger.warning("Unable to load profile '%s' metadata: %s", profile, exc)
    return ProfileModel(
        profile=profile,
        hf_repo=DEFAULT_LLM_MODEL_HF_REPO,
        backend="llama_server",
    )


def discover_profile_models(
    profiles_dir: Path = PROFILES_DIR,
) -> tuple[ProfileModel, ...]:
    """Return every LLM-enabled profile under `profiles_dir`, sorted by name."""
    if not profiles_dir.is_dir():
        return ()
    names = sorted(
        {p.stem for p in profiles_dir.iterdir() if p.suffix in {".yaml", ".yml"}}
    )
    models: list[ProfileModel] = []
    for name in names:
        try:
            model = _read_profile_model(name)
        except Exception as exc:
            # A broken profile must not appear as a selectable model.
            logger.warning("Skipping unreadable profile '%s': %s", name, exc)
            continue
        if model.llm_enabled:
            models.append(model)
    return tuple(models)
