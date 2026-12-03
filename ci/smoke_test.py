"""Import the installed wheel without source-tree or JIT compilation fallbacks."""

import importlib
from importlib.metadata import version
import os
from pathlib import Path
import sysconfig

import torch
from torch.utils import cpp_extension


def forbid_compilation(*args, **kwargs):
    raise AssertionError("An installed wheel must not JIT compile")


def main():
    assert torch.__version__ == os.environ["CUMESH_BUILD_TORCH"]
    assert torch.version.cuda == os.environ["BUILD_CUDA"]
    cpp_extension.load = forbid_compilation
    cpp_extension.load_inline = forbid_compilation
    site_packages = Path(sysconfig.get_paths()["platlib"]).resolve()
    for name in ("cumesh", "cumesh._C", "cumesh._cubvh", "cumesh._cumesh_xatlas"):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        assert path.is_relative_to(site_packages), path
        print(f"Imported {name}: {path}")
    print(f"CuMesh {version('cumesh')}: installed-wheel imports passed; GPU execution requires a CUDA host.")


if __name__ == "__main__":
    main()
