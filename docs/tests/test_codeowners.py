# Copyright 2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run with python -m unittest discover -s docs/tests."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from docs._ext.codeowners import coverage_snapshot


class CoverageSnapshotTest(unittest.TestCase):
    rules = b"# Docs.\n/docs/ @alice\n"

    def snapshot(self, committed, checkout):
        source = Mock(spec=Path)
        source.read_bytes.return_value = checkout
        tree = b"100644 blob " + b"b" * 40 + b"\tCODEOWNERS\0"
        responses = [b"\n", b"a" * 40 + b"\n", committed, tree]
        with patch("subprocess.check_output", side_effect=responses):
            return coverage_snapshot(Path("."), source)

    def test_checkout_line_endings_preserve_committed_rules(self):
        lf = self.rules
        crlf = lf.replace(b"\n", b"\r\n")
        for committed, checkout in [(lf, lf), (lf, crlf), (crlf, lf)]:
            with self.subTest(committed=committed, checkout=checkout):
                html = self.snapshot(committed, checkout)
                self.assertIn('id="co-snapshot"', html)
                data = json.loads(html.split(">", 1)[1].removesuffix("</script>"))
                self.assertEqual(data["source"], committed.decode())

    def test_local_edits_still_disable_snapshot(self):
        for checkout in [b"# Docs.\r\n/docs/ @bob\r\n", self.rules.rstrip(b"\n")]:
            with self.subTest(checkout=checkout):
                self.assertEqual(self.snapshot(self.rules, checkout), "")

    def test_missing_git_keeps_static_fallback(self):
        with patch("subprocess.check_output", side_effect=FileNotFoundError):
            self.assertEqual(coverage_snapshot(Path("."), Path("CODEOWNERS")), "")
