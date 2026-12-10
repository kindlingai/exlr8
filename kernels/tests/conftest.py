import os
from pathlib import Path

import pytest
import torch

REPO_ID = "kindlingai/exlr8"


def load_kernel():
    """The kernel under test: EXLR8_KERNEL_PACKAGE (a directory holding an importable `exlr8`, for development
    builds), else EXLR8_KERNEL_DIR (a local build-and-copy output), else the Hub build."""
    package = os.environ.get("EXLR8_KERNEL_PACKAGE")
    if package:
        import importlib
        import sys

        sys.path.insert(0, package)
        return importlib.import_module("exlr8")

    import kernels

    local = os.environ.get("EXLR8_KERNEL_DIR")
    if local:
        return kernels.get_local_kernel(Path(local), trust_remote_code=[REPO_ID])
    return kernels.get_kernel(REPO_ID, version=1, trust_remote_code=[REPO_ID])


def pytest_configure(config):
    config.addinivalue_line("markers", "kernels_ci: run in the kernels CI")


@pytest.fixture(scope="session")
def device() -> torch.device:
    if (torch.version.cuda is None and torch.version.hip is None) or not torch.cuda.is_available():
        pytest.skip("the exlr8 kernels need a CUDA or ROCm device")
    return torch.device("cuda")
