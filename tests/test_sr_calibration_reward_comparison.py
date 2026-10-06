"""SR notebook comparison checks without running WLAN training."""
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

class SRComparisonTests(unittest.TestCase):
    def test_saved_rounds_ap_selection_and_single_overlay(self):
        notebook = json.loads((ROOT / "Model calibration/SR.ipynb").read_text(encoding="utf-8"))
        cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
        rapsova = json.loads((ROOT / "Model calibration/RAPSOVA.ipynb").read_text(encoding="utf-8"))
        helper = next("".join(c["source"]) for c in rapsova["cells"] if c.get("id") == "rapsova-comparison-simulation")
        self.assertEqual(cells["sr-comparison-simulation"], helper)
        rounds = [{"X": [0, 0, 5, 5], "ap_ids": [7, 9],
                   "episode_rewards": np.array([np.arange(length)+90., np.arange(length)+120.])}
                  for length in (4, 6, 5)]
        rounds[1]['episode_rewards'][1] = 0.
        rounds[1]['ou_exclusions'] = {9: {'reason': 'constant_episode_rewards'}}
        xi = np.zeros((4, 4))
        xi[2] = np.r_[np.log([.4, 100., 2.]), 60.] / 5.
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)/"Model calibration/Results/SR/channel_38/fixture"
            directory.mkdir(parents=True)
            np.savez(directory/"calibration.npz", Xi=xi,
                     X=[r["X"] for r in rounds for ap in r["ap_ids"]
                        if ap not in r.get('ou_exclusions', {})],
                     row_ids=[[0, q, ap] for q,r in enumerate(rounds) for ap in r["ap_ids"]
                              if ap not in r.get('ou_exclusions', {})])
            metadata = {"schema": "sr_episode_log_ou_no_intercept_v1", "channel": "38",
                        "signature": "fixture", "parameters": {"calibration": {"parameter_pairs": [[5,5]]}}}
            (directory/"metadata.json").write_text(json.dumps(metadata))
            with (directory/"checkpoint.pkl").open("wb") as f:
                pickle.dump({"signature": "fixture", "branches": [{"rounds": rounds}]}, f)
            ns = dict(Path=Path, PROJECT_ROOT=Path(temp), np=np, pd=pd, plt=plt,
                      pickle=pickle, display=lambda *args: None)
            for name in ("controls", "simulation", "load"):
                exec(cells["sr-comparison-"+name], ns)
            self.assertEqual(ns["comparison_ap"], 7)
            ns["COMPARISON_AP_ID"] = 9
            exec(cells["sr-comparison-load"], ns)
            exec(cells["sr-comparison-data"], ns)
            self.assertEqual(ns['reward_comparison_table']['Used for Xi fit'].tolist(), [True, False, True])
            with patch.object(plt, "show"):
                exec(cells["sr-comparison-plots"], ns)
            ax = plt.gcf().axes[0]
            self.assertEqual(len(ax.lines), 2)
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), np.concatenate([r["episode_rewards"][1] for r in rounds]))
            np.testing.assert_array_equal(ax.lines[1].get_ydata()[[0,4,10]], [60.,60.,60.])
            self.assertEqual(len(ax.lines[1].get_ydata()), 15)
            ns["COMPARISON_AP_ID"] = 99
            with self.assertRaisesRegex(ValueError, "COMPARISON_AP_ID"):
                exec(cells["sr-comparison-load"], ns)
            ns["COMPARISON_RESULT_DIR"] = directory
            ns["COMPARISON_CHANNEL"] = "46"
            with self.assertRaisesRegex(ValueError, "COMPARISON_CHANNEL"):
                exec(cells["sr-comparison-load"], ns)
        plt.close("all")

if __name__ == "__main__":
    unittest.main()
