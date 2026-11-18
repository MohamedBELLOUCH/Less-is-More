"""Opt-in native packet regression; no experiments or learners are started."""
import json
import os
from pathlib import Path
import unittest

from ns3_backend.client import check_runtime
from ns3_backend.handover_check import run_handover_check


@unittest.skipUnless(os.environ.get('LIM_NATIVE_TESTS') == '1', 'Set LIM_NATIVE_TESTS=1 for the installed ns-3 worker')
class NativeHandoverTests(unittest.TestCase):
    def test_queued_packets_across_same_and_different_channel_handovers(self):
        root = Path(__file__).resolve().parents[1]
        params = json.loads((root/'Experiment 2/simulation_parameters.json').read_text(encoding='utf-8'))
        check_runtime(params)
        for channels in ((38,46), (38,38)):
            with self.subTest(channels=channels):
                result = run_handover_check(params['ns3']['command'], channels=channels)
                self.assertEqual(result['handovers_per_sta'], 15)
                self.assertTrue(all(value > 0 for value in result['transmitter_delivered_bytes']))


if __name__ == '__main__':
    unittest.main()
