"""Symlink- and hard-link-safe atomic file persistence helpers."""
from __future__ import annotations

import contextlib
import errno
import os
import stat
import tempfile
from pathlib import Path


def _check_existing_target(path: Path, *, reject_symlink: bool, max_target_links: int | None) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        if exc.errno == errno.ENOTDIR:
            raise
        return
    if reject_symlink and stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing to overwrite symlink target: {path}")
    if stat.S_ISDIR(st.st_mode):
        raise IsADirectoryError(f"Refusing to overwrite directory target: {path}")
    if max_target_links is not None and stat.S_ISREG(st.st_mode) and st.st_nlink > max_target_links:
        raise ValueError(f"Refusing to overwrite hard-linked target ({st.st_nlink} links): {path}")


def _fsync_parent_dir(parent: Path) -> None:
    dir_fd = -1
    try:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        dir_fd = os.open(str(parent), flags)
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        if dir_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(dir_fd)


def atomic_write_bytes(
    path: str | Path,
    payload: bytes,
    *,
    mode: int = 0o600,
    reject_symlink: bool = True,
    max_target_links: int | None = 1,
) -> Path:
    """Atomically write bytes with strict permissions applied before any data is written.

    Creates an unpredictable temporary file in ``path.parent``, applies ``fchmod(fd, mode)``
    before writing, calls ``fsync``, verifies the target is neither a symlink nor hard-linked
    beyond ``max_target_links``, and replaces atomically via ``os.replace``.
    """
    target = Path(path)
    if reject_symlink and target.parent.is_symlink():
        raise ValueError(f"Refusing to write inside symlink directory: {target.parent}")
    target.parent.mkdir(parents=True, exist_ok=True)
    _check_existing_target(target, reject_symlink=reject_symlink, max_target_links=max_target_links)

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    closed = False
    try:
        os.fchmod(fd, mode)
        view = memoryview(payload)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write while writing temporary file")
            written += n
        os.fsync(fd)
        os.close(fd)
        closed = True
        # Re-check target immediately prior to replace to shrink TOCTOU window.
        _check_existing_target(target, reject_symlink=reject_symlink, max_target_links=max_target_links)
        os.replace(tmp_path, target)
        _fsync_parent_dir(target.parent)
        return target
    except Exception:
        if not closed:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    mode: int = 0o600,
    reject_symlink: bool = True,
    max_target_links: int | None = 1,
) -> Path:
    """Atomically write UTF-8 text using :func:`atomic_write_bytes`."""
    return atomic_write_bytes(
        path,
        text.encode(encoding),
        mode=mode,
        reject_symlink=reject_symlink,
        max_target_links=max_target_links,
    )
