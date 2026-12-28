"""The real raw files are the ones the manifest names. Changes nothing.

Runs in a box job, where ``CVML_ROOT`` is set; without it the test is skipped.
"""

import os

import pytest

from cvml.data.manifest import default_dir, load_manifest, verify


@pytest.mark.skipif(not os.environ.get("CVML_ROOT"), reason="CVML_ROOT is not set")
def test_C01_raw_files_match_the_manifest_and_are_read_only() -> None:
    files = load_manifest()
    verify(files.values(), default_dir())
    for file in files.values():
        print(f"\n{file.sha256}  {file.size}  {file.path}")
