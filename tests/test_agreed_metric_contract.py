"""Prevent silent changes to the agreed metric and frozen-evaluation protocol."""

import ast
import hashlib
import json
from pathlib import Path
import unittest


class AgreedMetricContractTests(unittest.TestCase):
    def test_metrics_and_protocol_match_saved_pre_integration_commit(self):
        root = Path(__file__).resolve().parents[1]
        contract = json.loads((root / 'tests/fixtures/agreed_metrics.json').read_text(encoding='utf-8'))
        for filename, functions in contract['functions'].items():
            tree = ast.parse((root / "src" / filename).read_text(encoding='utf-8'))
            for qualified_name, expected in functions.items():
                with self.subTest(file=filename, function=qualified_name):
                    node = tree
                    for name in qualified_name.split('.'):
                        node = next(item for item in node.body if getattr(item, 'name', None) == name)
                    if qualified_name == 'Cluster_Environment._get_link_sinrs_db':
                        # The user later approved ns-3-matched Python radio.
                        # Check that exact opt-in dispatch, then retain the original
                        # hash for the legacy path and all throughput/fairness formulas.
                        dispatch = ast.parse("""if getattr(self.aps[0], 'python_radio_config', None) is not None:
    return matched_link_snrs_db(self.stas, self.aps, t)
""").body[0]
                        self.assertEqual(ast.dump(node.body[1]), ast.dump(dispatch))
                        node.body.pop(1)
                        node.body[0].value.value = """Return the shared radio model's AP-by-STA ratios in dB.

        This preserves the state model: no inter-AP interference or shadowing,
        and the first AP's radio parameters are used for all links.
        No demand sampling or association changes occur here.
        """
                    actual = hashlib.sha256(ast.dump(node, include_attributes=False).encode('utf-8')).hexdigest()
                    self.assertEqual(actual, expected,
                        'The agreed metric/protocol differs from commit ' + contract['commit'] +
                        '. Do not change this contract without explicit user authorization.')


if __name__ == '__main__':
    unittest.main()
