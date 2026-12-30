"""No weights, network or real wardrobe needed."""
import os
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from backend import scan_startup
from backend import scanqueue


class ScanStartup(TestCase):
    def setUp(self):
        self.stop = Event()
        self.pending = Event()
        mem = patch.object(scan_startup,"memory_available",return_value=True)
        self.available = mem.start()
        self.addCleanup(mem.stop)
        env = patch.dict(os.environ, DS_ML_LOCK="")
        env.start()
        self.addCleanup(env.stop)

    def test_pending_job_wins(self):
        self.pending.set()
        with patch.object(scan_startup,"stages") as stages:
            stages.return_value = iter([Mock()])
            scan_startup.preload(self.stop,self.pending)
            next(stages.return_value).assert_not_called()

    def test_upload_during_preparation_stops_next_stage(self):
        second = Mock()
        with patch.object(scan_startup,"stages",return_value=iter([self.pending.set,second])):
            scan_startup.preload(self.stop,self.pending)
        self.assertTrue(self.pending.is_set())
        second.assert_not_called()

    def test_no_memory_no_imports(self):
        self.available.return_value = False
        with patch.object(scan_startup,"stages") as stages:
            scan_startup.preload(self.stop,self.pending)
        stages.assert_not_called()

    def test_failure_preserves_lazy_scan(self):
        from backend import wardrobe
        fail = Mock(side_effect=RuntimeError("missing optional model"))
        with patch.dict(os.environ,DS_PRELOAD_SCANNER="1"), patch.object(scanqueue,"wake",self.pending), \
             patch.object(scan_startup,"stages",return_value=iter([fail])), \
             patch.object(scanqueue,"run") as worker, self.assertLogs("backend.scan_startup",level="WARNING"):
            wardrobe.desktop_scanner(self.stop)
        worker.assert_called_once_with(wardrobe.compute_scan,self.stop)

    def test_opt_out_and_memory_locked_worker(self):
        from backend import wardrobe
        for enabled, lock in (("0",""),("1","shared.lock")):
            with patch.dict(os.environ,DS_PRELOAD_SCANNER=enabled,DS_ML_LOCK=lock), \
                 patch.object(scan_startup,"preload") as load,patch.object(scanqueue,"run") as worker:
                wardrobe.desktop_scanner(self.stop)
            load.assert_not_called()
            worker.assert_called_once()

    def test_local_queue_notifications_are_after_commit(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from backend import accounts
        with TemporaryDirectory() as tmp, patch.object(accounts,"HOME",Path(tmp)), \
             patch.object(accounts,"uid",return_value="test"), \
             patch.object(scanqueue.vault,"seal",return_value=b"test"), \
             patch.object(scanqueue,"wake") as event:
            event.set.side_effect = lambda: self.assertIsNotNone(scanqueue.claim())
            scanqueue.enqueue(b"test","Auto",None,False)
            event.set.assert_called_once()
