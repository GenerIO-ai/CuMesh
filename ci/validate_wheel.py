"""Check release wheel tags, ABI dependencies and all three native modules."""

import argparse
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import zipfile

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 release build.
    import tomli as tomllib

from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename


def inspect_wheel(path, python, torch, cuda, project):
    name, version, build, tags = parse_wheel_filename(path.name)
    tag = "cp" + python.replace(".", "")
    expected_tag = f"{tag}-{tag}-linux_x86_64"
    assert name == project["name"] and str(version) == project["version"]
    assert not build and {str(t) for t in tags} == {expected_tag}
    prefix = f"cumesh-{version}.dist-info/"
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        metadata = BytesParser().parsebytes(archive.read(prefix + "METADATA"))
        wheel = BytesParser().parsebytes(archive.read(prefix + "WHEEL"))
        assert metadata["Name"] == name and metadata["Version"] == str(version)
        assert metadata["Requires-Python"] == project["requires-python"]
        requirements = [Requirement(r) for r in metadata.get_all("Requires-Dist", [])]
        runtime = [str(r) for r in requirements if r.marker is None]
        assert sorted(runtime) == sorted(["numpy>=1.24", "scipy>=1.14.1", "tqdm", f"torch=={torch}"])
        assert wheel["Root-Is-Purelib"] == "false"
        assert wheel.get_all("Tag") == [expected_tag]
        for module in ("_C", "_cubvh", "_cumesh_xatlas"):
            binaries = [n for n in archive.namelist() if n.startswith(f"cumesh/{module}.") and n.endswith(".so")]
            assert len(binaries) == 1, (module, binaries)
            assert f"cpython-{python.replace('.', '')}-" in binaries[0], binaries[0]
        assert not any(n.startswith(("torch/", "venv/", ".venv/")) for n in archive.namelist())
    print(f"Validated {path.name}: Torch {torch}, CUDA {cuda}")
    return {
        "filename": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "version": str(version), "python": python, "torch": torch,
        "cuda_toolkit": cuda, "platform": "linux_x86_64", "tag": expected_tag,
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        "validation": "Wheel metadata inspected; CI also checks clean-install imports. GPU execution is separate.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path)
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
    wheels = list(args.dist.glob("*.whl"))
    assert len(wheels) == 1, f"Expected one wheel, found {wheels}"
    result = inspect_wheel(wheels[0], os.environ["BUILD_PYTHON"], os.environ["CUMESH_BUILD_TORCH"], os.environ["BUILD_CUDA"], project)
    if args.write_manifest:
        wheels[0].with_suffix(".stack.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
