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
            tree = ast.parse((root / filename).read_text(encoding='utf-8'))
            for qualified_name, expected in functions.items():
                with self.subTest(file=filename, function=qualified_name):
                    node = tree
                    for name in qualified_name.split('.'):
                        node = next(item for item in node.body if getattr(item, 'name', None) == name)
                    actual = hashlib.sha256(ast.dump(node, include_attributes=False).encode('utf-8')).hexdigest()
                    self.assertEqual(actual, expected,
                        'The agreed metric/protocol differs from commit ' + contract['commit'] +
                        '. Do not change this contract without explicit user authorization.')


if __name__ == '__main__':
    unittest.main()
