"""Read-only process checks and exclusive training-run locks on Windows/Linux."""
import json
import os
import socket
import sys


def _windows_process_is_running(pid):
    # os.kill(pid, 0) terminates a Windows process. Never use it on Windows.
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
    if not handle:
        error = ctypes.get_last_error()
        if error in (87, 1168):  # invalid PID / not found
            return False
        if error == 5:  # access denied: conservatively treat as running
            return True
        raise OSError(error, 'Could not inspect the process owning RUNNING.lock.')
    try:
        status = kernel.WaitForSingleObject(handle, 0)  # nonblocking, no signal
        if status == 258:  # WAIT_TIMEOUT: not yet exited
            return True
        if status == 0:  # WAIT_OBJECT_0: process exited
            return False
        raise OSError(ctypes.get_last_error(), 'Could not query the process owning RUNNING.lock.')
    finally:
        kernel.CloseHandle(handle)


def process_is_running(pid):
    if isinstance(pid, bool) or not isinstance(pid, int) or not 0 < pid <= 0xffffffff:
        raise ValueError('RUNNING.lock contains an invalid process ID.')
    if sys.platform == 'win32':
        return _windows_process_is_running(pid)
    try:
        os.kill(pid, 0)  # POSIX only: existence query, not a signal
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim_lock(folder, resume):
    path = folder / 'RUNNING.lock'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old.get('host') != socket.gethostname():
            raise RuntimeError('Run lock belongs to another machine; check it before removing RUNNING.lock.')
        try:
            alive = process_is_running(old['pid'])
        except OSError as error:
            raise RuntimeError('Cannot inspect the old run. Check that it stopped before removing RUNNING.lock.') from error
        if alive:
            raise RuntimeError('Another process is using this run folder.')
        if not resume:
            raise RuntimeError('Interrupted run found; resume it explicitly.')
        path.unlink()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        json.dump(dict(host=socket.gethostname(), pid=os.getpid()), stream)
    return path
