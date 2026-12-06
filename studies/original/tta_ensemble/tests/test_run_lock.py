"""Exercise real local locks and mock the read-only Windows process APIs."""
import ctypes
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import run_lock


class RunLockTests(unittest.TestCase):
    def test_running_local_process_is_not_reclaimed(self):
        self.assertTrue(run_lock.process_is_running(os.getpid()))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            lock = run_lock.claim_lock(folder, False)
            with self.assertRaisesRegex(RuntimeError, 'Another process'):
                run_lock.claim_lock(folder, True)
            self.assertEqual(json.loads(lock.read_text())['pid'], os.getpid())

    def test_stale_lock_requires_resume_and_foreign_host_is_not_reclaimed(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp);lock = folder/'RUNNING.lock'
            lock.write_text(json.dumps(dict(host=socket.gethostname(), pid=99999)))
            with patch.object(run_lock, 'process_is_running', return_value=False):
                with self.assertRaisesRegex(RuntimeError, 'resume'):
                    run_lock.claim_lock(folder, False)
                self.assertTrue(lock.exists())
                run_lock.claim_lock(folder, True)
                self.assertEqual(json.loads(lock.read_text())['pid'], os.getpid())
            lock.write_text(json.dumps(dict(host='different-host', pid=99999)))
            with self.assertRaisesRegex(RuntimeError, 'another machine'):
                run_lock.claim_lock(folder, True)

    def test_windows_uses_read_only_nonblocking_api_and_closes_handle(self):
        kernel = MagicMock();kernel.OpenProcess.return_value = 123
        with patch.object(run_lock.sys, 'platform', 'win32'), \
             patch.object(ctypes, 'WinDLL', return_value=kernel, create=True), \
             patch.object(run_lock.os, 'kill', side_effect=AssertionError('Windows must never signal a process')):
            for wait, expected in [(258, True), (0, False)]:
                kernel.WaitForSingleObject.return_value = wait
                self.assertEqual(run_lock.process_is_running(555), expected)
                kernel.OpenProcess.assert_called_with(0x00100000, False, 555)
                kernel.WaitForSingleObject.assert_called_with(123, 0)
            self.assertEqual(kernel.CloseHandle.call_count, 2)

    def test_windows_missing_and_inaccessible_processes(self):
        kernel = MagicMock();kernel.OpenProcess.return_value = None
        with patch.object(run_lock.sys, 'platform', 'win32'), \
             patch.object(ctypes, 'WinDLL', return_value=kernel, create=True):
            for code, expected in [(87, False), (1168, False), (5, True)]:
                with patch.object(ctypes, 'get_last_error', return_value=code, create=True):
                    self.assertEqual(run_lock.process_is_running(555), expected)
            with patch.object(ctypes, 'get_last_error', return_value=1234, create=True):
                with self.assertRaises(OSError):run_lock.process_is_running(555)

    def test_failed_windows_query_closes_handle(self):
        kernel = MagicMock();kernel.OpenProcess.return_value = 123
        kernel.WaitForSingleObject.return_value = 0xffffffff
        with patch.object(ctypes, 'WinDLL', return_value=kernel, create=True), \
             patch.object(ctypes, 'get_last_error', return_value=6, create=True):
            with self.assertRaises(OSError):run_lock._windows_process_is_running(555)
        kernel.CloseHandle.assert_called_once_with(123)

    def test_invalid_pid_is_rejected_without_signalling(self):
        with patch.object(run_lock.os, 'kill', side_effect=AssertionError('Invalid PID must not be queried')):
            for pid in [0, -1, True, '12', 0x100000000]:
                with self.assertRaises(ValueError):run_lock.process_is_running(pid)


if __name__ == '__main__':unittest.main()
