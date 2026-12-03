"""Environment-driven configuration for the Spinal CT Web Hybrid Demo backend."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = Path(__file__).resolve().with_name('.env')
DEFAULT_SAMPLES_FILE = Path(__file__).resolve().with_name('demo_samples.local.json')


def _load_dotenv_file(env_path: Path) -> None:
    """Populate unset os.environ keys from a local .env file without extra deps."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, val = line.split('=', 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


def _resolve_path(raw: str | None, default: Path, root: Path = REPO_ROOT) -> Path:
    if not raw or not raw.strip():
        return default
    candidate = Path(raw.strip())
    return candidate if candidate.is_absolute() else (root / candidate)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ('1', 'true', 'yes', 'on'):
        return True
    if val in ('0', 'false', 'no', 'off'):
        return False
    return default


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return [
            'http://localhost:5173',
            'http://127.0.0.1:5173',
            'http://localhost:3000',
            'http://127.0.0.1:3000',
        ]
    origins = [item.strip() for item in raw.split(',') if item.strip()]
    return origins or ['http://localhost:5173']


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the FastAPI web backend."""

    repo_root: Path
    totalseg_bin: Path
    python_bin: Path
    storage_dir: Path
    model_cache_dir: Path
    demo_samples_file: Path
    cors_origins: list[str]
    demo_api_key: str | None
    job_ttl_hours: float
    totalseg_fast: bool = True
    totalseg_device: str = 'cpu'
    totalseg_timeout_sec: int = 900
    frontend_dist_dir: Path | None = None

    @property
    def resolved_frontend_dist_dir(self) -> Path:
        return self.frontend_dist_dir if self.frontend_dist_dir is not None else (self.repo_root / 'web/frontend/dist')

    @classmethod
    def from_env(cls, env_file: Path | None = DEFAULT_ENV_FILE) -> 'Settings':
        """Build settings from environment variables and optional local .env file."""
        if env_file is not None:
            _load_dotenv_file(env_file)

        totalseg_bin = _resolve_path(
            os.environ.get('TOTALSEG_BIN'),
            REPO_ROOT / '.venv-model/Scripts/TotalSegmentator.exe',
        )
        python_bin = _resolve_path(
            os.environ.get('PYTHON_BIN'),
            REPO_ROOT / '.venv/Scripts/python.exe',
        )
        storage_dir = _resolve_path(
            os.environ.get('STORAGE_DIR'),
            REPO_ROOT / 'storage/jobs',
        )
        model_cache_dir = _resolve_path(
            os.environ.get('TOTALSEG_MODEL_CACHE'),
            REPO_ROOT / '.tmp/totalsegmentator',
        )
        demo_samples_file = _resolve_path(
            os.environ.get('DEMO_SAMPLES_FILE'),
            DEFAULT_SAMPLES_FILE,
        )
        frontend_dist_raw = os.environ.get('FRONTEND_DIST_DIR')
        frontend_dist_dir = _resolve_path(
            frontend_dist_raw,
            REPO_ROOT / 'web/frontend/dist',
        ) if frontend_dist_raw and frontend_dist_raw.strip() else None
        cors_origins = _parse_cors_origins(os.environ.get('CORS_ORIGINS'))
        raw_api_key = (os.environ.get('DEMO_API_KEY') or '').strip()
        demo_api_key = raw_api_key or None

        try:
            job_ttl_hours = float(os.environ.get('JOB_TTL_HOURS', '2'))
        except ValueError:
            job_ttl_hours = 2.0

        totalseg_fast = _parse_bool(os.environ.get('TOTALSEG_FAST'), True)
        device = (os.environ.get('TOTALSEG_DEVICE') or 'cpu').strip().lower()
        if device not in ('cpu', 'gpu', 'mps'):
            device = 'cpu'

        try:
            timeout_sec = max(30, int(os.environ.get('TOTALSEG_TIMEOUT_SEC', '900')))
        except ValueError:
            timeout_sec = 900

        return cls(
            repo_root=REPO_ROOT,
            totalseg_bin=totalseg_bin,
            python_bin=python_bin,
            storage_dir=storage_dir,
            model_cache_dir=model_cache_dir,
            demo_samples_file=demo_samples_file,
            cors_origins=cors_origins,
            demo_api_key=demo_api_key,
            job_ttl_hours=job_ttl_hours,
            totalseg_fast=totalseg_fast,
            totalseg_device=device,
            totalseg_timeout_sec=timeout_sec,
            frontend_dist_dir=frontend_dist_dir,
        )


def get_settings() -> Settings:
    """Return current Settings resolved from process environment."""
    return Settings.from_env()
