"""CUDA wheel layouts must not break Evo2's FP8 training kernels."""

from types import SimpleNamespace

import pytest

from reporter.models import evo2


def header_tree(root):
    for name in ("cuda_runtime.h", "crt/host_defines.h", "crt/device_functions.h"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return root


@pytest.fixture
def cuda_layout(tmp_path, monkeypatch):
    for key in ("CUDA_HOME", "CUDA_PATH", "NVTE_CUDA_INCLUDE_DIR", "NVTE_DISABLE_NVRTC"):
        monkeypatch.delenv(key, raising=False)
    package = tmp_path / "triton"
    monkeypatch.setattr(evo2.importlib.util, "find_spec",
                        lambda _: SimpleNamespace(origin=str(package / "__init__.py")))
    return tmp_path, package / "backends/nvidia/include"


def test_falls_back_from_nvrtc_wheel_to_complete_triton_headers(cuda_layout, monkeypatch):
    root, triton = cuda_layout
    monkeypatch.setenv("CUDA_HOME", str(root / "cuda_nvrtc"))
    header_tree(triton)
    evo2._configure_nvrtc_headers()
    assert evo2.os.environ["NVTE_CUDA_INCLUDE_DIR"] == str(triton)


def test_prefers_complete_toolkit(cuda_layout, monkeypatch):
    root, triton = cuda_layout
    toolkit = header_tree(root / "cuda/include")
    header_tree(triton)
    monkeypatch.setenv("CUDA_HOME", str(toolkit.parent))
    evo2._configure_nvrtc_headers()
    assert evo2.os.environ["NVTE_CUDA_INCLUDE_DIR"] == str(toolkit)


def test_rejects_incomplete_runtime_header_tree(cuda_layout, monkeypatch):
    root, triton = cuda_layout
    runtime = root / "cuda_runtime/include"
    runtime.mkdir(parents=True)
    (runtime / "cuda_runtime.h").touch()
    monkeypatch.setenv("CUDA_HOME", str(runtime.parent))
    evo2._configure_nvrtc_headers()
    assert "NVTE_CUDA_INCLUDE_DIR" not in evo2.os.environ


@pytest.mark.parametrize("key,value", [("NVTE_CUDA_INCLUDE_DIR", "/explicit/headers"),
                                     ("NVTE_DISABLE_NVRTC", "1")])
def test_preserves_explicit_transformer_engine_settings(cuda_layout, monkeypatch, key, value):
    _, triton = cuda_layout
    header_tree(triton)
    monkeypatch.setenv(key, value)
    evo2._configure_nvrtc_headers()
    assert evo2.os.environ[key] == value
    if key == "NVTE_DISABLE_NVRTC":
        assert "NVTE_CUDA_INCLUDE_DIR" not in evo2.os.environ
