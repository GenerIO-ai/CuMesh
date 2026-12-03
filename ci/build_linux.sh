#!/usr/bin/env bash
set -euo pipefail

: "${BUILD_PYTHON:?}" "${CUMESH_BUILD_TORCH:?}" "${BUILD_CUDA:?}"
: "${TORCH_CUDA_ARCH_LIST:?}" "${TORCH_INDEX:?}"
export DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
unset PYTHONPATH

if [[ "$BUILD_PYTHON" =~ ^3\.(10|11)$ && "$CUMESH_BUILD_TORCH" == 2.5.1+cu124 && "$BUILD_CUDA" == 12.4 ]]; then
    apt-get update
    apt-get install -y --no-install-recommends \
        ca-certificates curl software-properties-common git build-essential ninja-build cmake libeigen3-dev
    add-apt-repository -y ppa:deadsnakes/ppa
    apt-get update
    apt-get install -y --no-install-recommends \
        "python${BUILD_PYTHON}" "python${BUILD_PYTHON}-dev" \
        "python${BUILD_PYTHON}-venv" "python${BUILD_PYTHON}-distutils"
    build_python="python${BUILD_PYTHON}"
elif [[ "$BUILD_PYTHON" == 3.12 && "$CUMESH_BUILD_TORCH" == 2.12.1+cu130 && "$BUILD_CUDA" == 13.0 ]]; then
    # As in nvdiffrast, reject a development image with an unexpected base stack.
    python /src/ci/verify_environment.py
    apt-get update
    apt-get install -y --no-install-recommends \
        git build-essential ninja-build cmake libeigen3-dev python3.12-dev python3.12-venv
    build_python=python
else
    echo "Unsupported release build combination" >&2
    exit 1
fi

# Stage a fresh source tree: never reuse objects or metadata from another stack,
# and leave the mounted checkout's local build state untouched.
source_dir=$(mktemp -d /tmp/cumesh-source.XXXXXX)
tar -C /src --exclude=.git --exclude=build --exclude=dist --exclude='*.egg-info' \
    --exclude=.eggs --exclude='.venv*' --exclude=venv --exclude=__pycache__ \
    --exclude='*.so' --exclude='*.pyd' -cf - . | tar -C "$source_dir" -xf -
cd "$source_dir"

"$build_python" -m venv /tmp/cumesh-build
export PATH="/tmp/cumesh-build/bin:$PATH"
python -m pip install --upgrade pip 'setuptools>=64' wheel ninja packaging 'tomli; python_version < "3.11"'
python -m pip install "torch==$CUMESH_BUILD_TORCH" --index-url "$TORCH_INDEX"
python /src/ci/verify_environment.py
export EIGEN3_INCLUDE_DIR=/usr/include/eigen3
test -f "$EIGEN3_INCLUDE_DIR/Eigen/Core"
python -m pip wheel . --no-build-isolation --no-deps -w dist -v
python /src/ci/validate_wheel.py dist --write-manifest

# Import all three installed extensions outside the source/build trees.
"$build_python" -m venv /tmp/cumesh-check
check_python=/tmp/cumesh-check/bin/python
"$check_python" -m pip install --upgrade pip
"$check_python" -m pip install "torch==$CUMESH_BUILD_TORCH" --index-url "$TORCH_INDEX"
"$check_python" -m pip install 'numpy>=1.24' 'scipy>=1.14.1' tqdm
wheel=("$source_dir"/dist/*.whl)
test "${#wheel[@]}" -eq 1
"$check_python" -m pip install --no-index --no-deps --only-binary=:all: "${wheel[0]}"
cd /tmp
"$check_python" -m pip check
"$check_python" /src/ci/smoke_test.py

# Publish only after all checks pass; one distinct wheel and manifest per job.
cp "$source_dir"/dist/*.whl "$source_dir"/dist/*.stack.json /src/dist/
