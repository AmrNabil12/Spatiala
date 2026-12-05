import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from runpod.device_memory import DeviceMemory, BUDGET

class DeviceMemoryTests(unittest.TestCase):
    def test_budget_evidence_and_rejection(self):
        for used in (40_000_000_000, 46_000_000_000):
            with tempfile.TemporaryDirectory() as root:
                cuda = Mock()
                total = 48*1024**3
                cuda.mem_get_info.return_value = (total-used,total)
                path = Path(root)/"device-memory.json"
                def run():
                    with DeviceMemory(path,cuda,interval=10) as monitor:
                        monitor.mark("decode")
                if used>BUDGET:
                    with self.assertRaisesRegex(RuntimeError,"budget"):
                        run()
                else:
                    run()
                report = json.loads(path.read_text())
                self.assertEqual(report["peak_device_used_bytes"],used)
                self.assertEqual(report["stage_peaks_bytes"]["decode"],used)
                self.assertEqual(report["observed_within_budget"],used<=BUDGET)
                cuda.set_per_process_memory_fraction.assert_called_once()
