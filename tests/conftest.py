"""Fixtures shared by the ComfyUI tests."""

import pytest


@pytest.fixture
def output(tmp_path):
    """ComfyUI's output folder, set to a temporary directory."""
    import folder_paths  # importable once a test module has added ComfyUI to the path

    folder_paths.set_output_directory(str(tmp_path))
    return tmp_path
