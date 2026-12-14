import pytest


@pytest.fixture(autouse=True)
def _deterministic_threads():
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(1)
