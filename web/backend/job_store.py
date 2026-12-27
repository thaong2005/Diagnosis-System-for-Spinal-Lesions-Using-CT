"""SQLite-backed job state store with TTL cleanup for background CT pipelines."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any

JOB_STATUSES = (
    'queued',
    'reading_ct',
    'segmenting',
    'classifying',
    'completed',
    'failed',
    'cancelled',
)
_VALID_STATUS_SET = frozenset(JOB_STATUSES)
_UNSET = object()


class JobStore:
    """Thread-safe SQLite store for diagnosis job lifecycle state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        progress_pct INTEGER NOT NULL DEFAULT 0,
                        message TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        result_path TEXT,
                        error TEXT,
                        case_label TEXT NOT NULL DEFAULT '',
                        patient_name TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
                cols = {r['name'] for r in conn.execute('PRAGMA table_info(jobs)').fetchall()}
                if 'case_label' not in cols:
                    conn.execute("ALTER TABLE jobs ADD COLUMN case_label TEXT NOT NULL DEFAULT ''")
                if 'patient_name' not in cols:
                    conn.execute("ALTER TABLE jobs ADD COLUMN patient_name TEXT NOT NULL DEFAULT ''")
                conn.commit()
            finally:
                conn.close()

    @staticmethod
    def _validate_status(status: str) -> str:
        if status not in _VALID_STATUS_SET:
            raise ValueError(f'Invalid job status: {status!r}. Allowed: {JOB_STATUSES}')
        return status

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            'job_id': row['job_id'],
            'status': row['status'],
            'progress_pct': int(row['progress_pct']),
            'message': row['message'],
            'created_at': row['created_at'],
            'result_path': row['result_path'],
            'error': row['error'],
            'case_label': row['case_label'] or f"Ca CT #{str(row['job_id'])[:8]}",
            'patient_name': row['patient_name'] or None,
        }

    def create_job(
        self,
        job_id: str,
        *,
        status: str = 'queued',
        progress_pct: int = 0,
        message: str = 'Đang xếp hàng xử lý...',
        created_at: str | None = None,
        case_label: str = '',
        patient_name: str = '',
    ) -> dict[str, Any]:
        """Insert a new job row and return its dictionary representation."""
        status = self._validate_status(status)
        pct = max(0, min(100, int(progress_pct)))
        ts = created_at or datetime.now(timezone.utc).isoformat()
        safe_label = (case_label or '').strip()[:80]
        safe_patient_name = (patient_name or '').strip()[:120]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO jobs (job_id, status, progress_pct, message, created_at, result_path, error, case_label, patient_name)
                    VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                    """,
                    (job_id, status, pct, message, ts, safe_label, safe_patient_name),
                )
                conn.commit()
                row = conn.execute(
                    'SELECT * FROM jobs WHERE job_id = ?',
                    (job_id,),
                ).fetchone()
                assert row is not None
                return self._row_to_dict(row)
            finally:
                conn.close()

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress_pct: int | None = None,
        message: str | None = None,
        result_path: Any = _UNSET,
        error: Any = _UNSET,
        case_label: str | None = None,
        patient_name: str | None = None,
    ) -> dict[str, Any]:
        """Update selected fields on an existing job and return the updated row."""
        fields: list[str] = []
        params: list[Any] = []
        if status is not None:
            fields.append('status = ?')
            params.append(self._validate_status(status))
        if progress_pct is not None:
            fields.append('progress_pct = ?')
            params.append(max(0, min(100, int(progress_pct))))
        if message is not None:
            fields.append('message = ?')
            params.append(str(message))
        if result_path is not _UNSET:
            fields.append('result_path = ?')
            params.append(None if result_path is None else str(result_path))
        if error is not _UNSET:
            fields.append('error = ?')
            params.append(None if error is None else str(error))
        if case_label is not None:
            fields.append('case_label = ?')
            params.append(case_label.strip()[:80])
        if patient_name is not None:
            fields.append('patient_name = ?')
            params.append(patient_name.strip()[:120])

        if not fields:
            existing = self.get_job(job_id)
            if existing is None:
                raise KeyError(f'Unknown job_id: {job_id}')
            return existing

        params.append(job_id)
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?",
                    params,
                )
                if cur.rowcount == 0:
                    raise KeyError(f'Unknown job_id: {job_id}')
                conn.commit()
                row = conn.execute(
                    'SELECT * FROM jobs WHERE job_id = ?',
                    (job_id,),
                ).fetchone()
                assert row is not None
                return self._row_to_dict(row)
            finally:
                conn.close()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Fetch a single job record or None if not found."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    'SELECT * FROM jobs WHERE job_id = ?',
                    (job_id,),
                ).fetchone()
                return self._row_to_dict(row) if row is not None else None
            finally:
                conn.close()

    def list_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        """List recent jobs ordered newest first."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    'SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?',
                    (max(1, int(limit)),),
                ).fetchall()
                return [self._row_to_dict(row) for row in rows]
            finally:
                conn.close()

    def delete_job(self, job_id: str) -> bool:
        """Delete a job row by id."""
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute('DELETE FROM jobs WHERE job_id = ?', (job_id,))
                conn.commit()
                return cur.rowcount > 0
            finally:
                conn.close()

    def cleanup_expired_jobs(
        self,
        ttl_hours: float,
        storage_dir: Path | None = None,
    ) -> int:
        """Delete expired job records and their local working directories."""
        if ttl_hours <= 0:
            return 0
        cutoff = datetime.now(timezone.utc) - timedelta(hours=float(ttl_hours))
        removed_ids: list[str] = []

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute('SELECT job_id, created_at FROM jobs').fetchall()
                for row in rows:
                    try:
                        created_dt = datetime.fromisoformat(str(row['created_at']))
                        if created_dt.tzinfo is None:
                            created_dt = created_dt.replace(tzinfo=timezone.utc)
                    except ValueError:
                        continue
                    if created_dt < cutoff:
                        removed_ids.append(str(row['job_id']))

                if removed_ids:
                    placeholders = ','.join('?' for _ in removed_ids)
                    conn.execute(
                        f'DELETE FROM jobs WHERE job_id IN ({placeholders})',
                        removed_ids,
                    )
                    conn.commit()
            finally:
                conn.close()

        if storage_dir is not None:
            base = Path(storage_dir)
            for jid in removed_ids:
                job_dir = base / jid
                if job_dir.is_dir():
                    shutil.rmtree(job_dir, ignore_errors=True)
            uploads_root = base / '_uploads'
            if uploads_root.is_dir():
                cutoff_ts = cutoff.timestamp()
                for upload_dir in uploads_root.iterdir():
                    if upload_dir.is_dir():
                        try:
                            if upload_dir.stat().st_mtime < cutoff_ts:
                                shutil.rmtree(upload_dir, ignore_errors=True)
                        except OSError:
                            pass

        return len(removed_ids)
