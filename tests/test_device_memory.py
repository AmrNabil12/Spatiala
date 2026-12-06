import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from runpod.device_memory import DeviceMemory, BUDGET, mark_profile_stage

class DeviceMemoryTests(unittest.TestCase):
    def test_budget_evidence_and_rejection(self):
        for used in (46_000_000_000, 49_000_000_000):
            with tempfile.TemporaryDirectory() as root:
                cuda = Mock()
                total = 48*1024**3
                cuda.mem_get_info.return_value = (total-used,total)
                path = Path(root)/"device-memory.json"
                def run():
                    with DeviceMemory(path,cuda,interval=10) as monitor:
                        monitor.mark("decode")
                        mark_profile_stage("decoder.shape.3.2")
                if used>BUDGET:
                    with self.assertRaisesRegex(RuntimeError,"budget"):
                        run()
                else:
                    run()
                report = json.loads(path.read_text())
                self.assertEqual(report["peak_device_used_bytes"],used)
                self.assertEqual(report["stage_peaks_bytes"]["decode"],used)
                self.assertEqual(report["stage_peaks_bytes"]["decoder.shape.3.2"],used)
                self.assertEqual(report["peak_stage"],"initializing")
                self.assertIsNotNone(report["peak_stage"])
                mark_profile_stage("no_active_monitor")
                self.assertEqual(report["observed_within_budget"],used<=BUDGET)
                cuda.set_per_process_memory_fraction.assert_called_once()

    def test_standard_budget_limits_allocator(self):
        with tempfile.TemporaryDirectory() as root:
            cuda = Mock()
            total = 24 * 1024**3
            cuda.mem_get_info.return_value = (total - 20_000_000_000, total)
            with DeviceMemory(Path(root) / "device-memory.json", cuda, interval=10,
                              budget_bytes=23_000_000_000) as monitor:
                monitor.mark("decode")
            self.assertEqual(monitor.report["budget_bytes"], 23_000_000_000)
            self.assertLess(cuda.set_per_process_memory_fraction.call_args.args[0], 1)


    def test_reference_monitor_records_production_comparison_without_allocator_cap(self):
        with tempfile.TemporaryDirectory() as root:
            cuda = Mock()
            total = 95 * 1024**3
            used = 65_000_000_000
            cuda.mem_get_info.return_value = (total-used,total)
            with DeviceMemory(Path(root) / "device-memory.json", cuda, interval=10,
                              budget_bytes=total, reference_validation=True) as monitor:
                monitor.mark("decode")
            cuda.set_per_process_memory_fraction.assert_not_called()
            self.assertTrue(monitor.report["reference_validation"])
            self.assertTrue(monitor.report["observed_within_budget"])
            self.assertFalse(monitor.report["observed_within_48gb"])
