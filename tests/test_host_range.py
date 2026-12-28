"""Run with python tests/test_host_range.py, including outside the CI stub."""

import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


class HostRangeTest(unittest.TestCase):
    def test_supported_releases_and_policy_copies(self):
        contract = json.loads((ROOT / 'dependency-contract.json').read_bytes())
        policy = contract['supported_versions']['hermes_agent']
        match = re.fullmatch(r'>=(\d+)\.(\d+),<(\d+)', policy)
        self.assertIsNotNone(match)
        major, minor, limit = map(int, match.groups())
        for release, expected in [('0.15.9', False), ('0.16.0', True),
                                  ('1.1.1', True), ('2.0.0', False)]:
            with self.subTest(release=release):
                version = tuple(map(int, release.split('.')))
                self.assertEqual((major, minor, 0) <= version < (limit, 0, 0), expected)
        for module in ('agent', 'hermes_cli', 'gateway'):
            description = contract['external_imports'][module]['version_policy']
            self.assertEqual(description.split(';')[0], 'Hermes Agent ' + policy)
        doc = (ROOT / 'docs/dependency-assurance.md').read_text(encoding='utf-8')
        self.assertIn(f'Hermes Agent `{policy}`', doc)
        self.assertIn(f"`{contract['contract_version']}` supports:", doc)


if __name__ == '__main__':
    unittest.main()
