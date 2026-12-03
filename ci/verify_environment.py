"""Reject a release toolchain that differs from the selected wheel stack."""

import os
import platform
import re
import subprocess
import sys

import torch
from torch.utils import cpp_extension


def main():
    print(f"Python: {sys.version}\nExecutable: {sys.executable}")
    print(f"Torch: {torch.__version__}\nTorch CUDA: {torch.version.cuda}")
    print(f"CUDA_HOME: {cpp_extension.CUDA_HOME}", flush=True)
    assert platform.system() == "Linux" and platform.machine() == "x86_64"
    assert f"{sys.version_info.major}.{sys.version_info.minor}" == os.environ["BUILD_PYTHON"]
    assert torch.__version__ == os.environ["CUMESH_BUILD_TORCH"]
    assert torch.version.cuda == os.environ["BUILD_CUDA"]
    assert cpp_extension.CUDA_HOME, "No CUDA development toolkit found"
    nvcc = os.path.join(cpp_extension.CUDA_HOME, "bin", "nvcc")
    output = subprocess.check_output([nvcc, "--version"], text=True)
    print(output, flush=True)
    assert re.search(r"release " + re.escape(os.environ["BUILD_CUDA"]) + r"\b", output)
    supported = subprocess.check_output([nvcc, "--list-gpu-code"], text=True).split()
    for arch in os.environ["TORCH_CUDA_ARCH_LIST"].split(";"):
        assert "sm_" + arch.removesuffix("+PTX").replace(".", "") in supported, arch


if __name__ == "__main__":
    main()
