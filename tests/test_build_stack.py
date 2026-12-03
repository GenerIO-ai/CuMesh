"""Packaging regressions without CUDA compilation; run this file separately."""

from contextlib import redirect_stdout
from email.parser import BytesParser
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from packaging.requirements import Requirement
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ci"))
from validate_wheel import inspect_wheel

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
STACKS = [("3.10", "2.5.1+cu124", "12.4"), ("3.11", "2.5.1+cu124", "12.4"), ("3.12", "2.12.1+cu130", "13.0")]


class BuildStackTests(unittest.TestCase):
    def test_existing_stacks_preserved_and_new_stack_separate(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/main.yml").read_text())
        builds = workflow["jobs"]["build-wheels"]["strategy"]["matrix"]["include"]
        self.assertEqual([(b["python"], b["torch"], b["cuda"]) for b in builds], STACKS)
        self.assertEqual([b["target"] for b in builds], ["linux_310", "linux_311", "linux_312_torch2121_cu130"])
        for build in builds[:2]:
            self.assertEqual(build["image"], "nvidia/cuda:12.4.1-devel-ubuntu22.04")
            self.assertEqual(build["arch"], "8.0;8.6;8.9;9.0+PTX")
        self.assertEqual(builds[2]["image"], "pytorch/pytorch:2.12.1-cuda13.0-cudnn9-devel")
        self.assertEqual(builds[2]["arch"], "8.6;8.9")
        for build in builds:
            self.assertEqual(build["index"], "https://download.pytorch.org/whl/" + build["torch"].split("+")[1])
        self.assertEqual(workflow["jobs"]["release"]["if"], "startsWith(github.ref, 'refs/tags/')")
        uploads = [s for s in workflow["jobs"]["build-wheels"]["steps"] if s.get("uses", "").startswith("actions/upload-artifact@")]
        self.assertEqual(uploads[0]["with"]["name"], "wheel-${{ matrix.target }}")
        self.assertIn("dist/cumesh*.stack.json", uploads[0]["with"]["path"])

    def metadata(self, build_torch=None, installed_torch="2.5.1+cu124"):
        # Exercise real PEP 517/setuptools metadata, stubbing only native build
        # objects so this check does not need Torch, a compiler or CUDA.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("pyproject.toml", "setup.py", "README.md", "LICENSE"):
                shutil.copyfile(ROOT / name, root / name)
            (root / "cumesh").mkdir()
            (root / "cumesh/__init__.py").touch()
            (root / "eigen/Eigen").mkdir(parents=True)
            (root / "metadata").mkdir()
            script = """
import sys, types
import setuptools
from setuptools.command.build_ext import build_ext
from setuptools.build_meta import prepare_metadata_for_build_wheel
torch = types.ModuleType('torch')
torch.__version__ = sys.argv[1]
extension = types.ModuleType('torch.utils.cpp_extension')
extension.BuildExtension = build_ext
extension.CUDAExtension = extension.CppExtension = setuptools.Extension
extension.IS_HIP_EXTENSION = False
extension.include_paths = lambda: []
sys.modules.update({'torch': torch, 'torch.utils': types.ModuleType('torch.utils'), 'torch.utils.cpp_extension': extension})
prepare_metadata_for_build_wheel('metadata')
"""
            env = dict(os.environ, EIGEN3_INCLUDE_DIR=str(root / "eigen"))
            env.pop("CUMESH_BUILD_TORCH", None)
            env.pop("BUILD_TARGET", None)
            if build_torch:
                env["CUMESH_BUILD_TORCH"] = build_torch
            result = subprocess.run([sys.executable, "-c", script, installed_torch], cwd=root, env=env, text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            return BytesParser().parsebytes(next((root / "metadata").glob("*.dist-info/METADATA")).read_bytes())

    def test_source_dependencies_and_each_release_abi(self):
        for target in (None, "2.5.1+cu124", "2.12.1+cu130"):
            with self.subTest(target=target):
                metadata = self.metadata(target, target or "2.5.1+cu124")
                self.assertEqual(metadata["Version"], PROJECT["version"])
                self.assertEqual(metadata["Requires-Python"], PROJECT["requires-python"])
                requirements = [Requirement(r) for r in metadata.get_all("Requires-Dist")]
                runtime = [str(r) for r in requirements if r.marker is None]
                self.assertEqual(sorted(runtime), sorted(["numpy>=1.24", "scipy>=1.14.1", "tqdm", f"torch=={target}" if target else "torch>=2.5.1"]))
                self.assertEqual({r.name for r in requirements if r.marker}, {"pillow", "trimesh", "requests"})

    def test_reject_wrong_build_torch_including_cuda_variant(self):
        for installed in ("2.5.1+cu124", "2.12.1+cu128", "2.12.1"):
            with self.subTest(installed=installed), self.assertRaisesRegex(RuntimeError, "Requested Torch 2.12.1\\+cu130"):
                self.metadata("2.12.1+cu130", installed)

    def synthetic_wheel(self, root, python, torch, *, dependency=None, internal_tag=None, version=None, missing=None, binary_python=None, bundle_torch=False):
        version = version or PROJECT["version"]
        tag = "cp" + python.replace(".", "")
        path = root / f"cumesh-{version}-{tag}-{tag}-linux_x86_64.whl"
        prefix = f"cumesh-{version}.dist-info/"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(prefix + "METADATA", f"Metadata-Version: 2.2\nName: cumesh\nVersion: {version}\nRequires-Python: {PROJECT['requires-python']}\nRequires-Dist: numpy>=1.24\nRequires-Dist: scipy>=1.14.1\nRequires-Dist: tqdm\nRequires-Dist: {dependency or f'torch=={torch}'}\n")
            archive.writestr(prefix + "WHEEL", f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {internal_tag or f'{tag}-{tag}-linux_x86_64'}\n")
            for module in ("_C", "_cubvh", "_cumesh_xatlas"):
                if module != missing:
                    # Fake bytes test archive validation, not native imports.
                    archive.writestr(f"cumesh/{module}.cpython-{(binary_python or python).replace('.', '')}-x86_64-linux-gnu.so", b"synthetic")
            if bundle_torch:
                archive.writestr("torch/__init__.py", "")
        return path

    def test_all_wheel_tags_dependencies_extensions_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            for python, torch, cuda in STACKS:
                with self.subTest(python=python):
                    path = self.synthetic_wheel(Path(tmp), python, torch)
                    manifest = inspect_wheel(path, python, torch, cuda, PROJECT)
                    self.assertEqual(manifest["torch"], torch)
                    self.assertEqual(manifest["cuda_toolkit"], cuda)
                    self.assertEqual(manifest["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_reject_mismatched_metadata_or_incomplete_wheel(self):
        changes = [
            {"dependency": "torch>=2.5.1"},
            {"dependency": "torch==2.12.1"},
            {"dependency": "torch==2.5.1+cu124"},
            {"internal_tag": "cp311-cp311-linux_x86_64"},
            {"version": "0.0.0"},
            {"binary_python": "3.11"},
            {"bundle_torch": True},
            *({"missing": module} for module in ("_C", "_cubvh", "_cumesh_xatlas")),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for change in changes:
                with self.subTest(change=change):
                    path = self.synthetic_wheel(Path(tmp), "3.12", "2.12.1+cu130", **change)
                    with self.assertRaises(AssertionError):
                        inspect_wheel(path, "3.12", "2.12.1+cu130", "13.0", PROJECT)


if __name__ == "__main__":
    unittest.main()
