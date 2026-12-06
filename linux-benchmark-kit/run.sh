#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -x .venv/bin/python ]]; then
    "${PYTHON:-python3}" -m venv --without-pip .venv
fi
if ! .venv/bin/python -c 'import numpy, openvino, PIL; assert openvino.__version__.startswith("2026.5.0")' >/dev/null 2>&1; then
    pip_wheel="$PWD/wheels/pip-26.1.2-py3-none-any.whl"
    if PYTHONPATH="$pip_wheel" .venv/bin/python -m pip install --no-index --find-links wheels -r requirements.txt; then
        :
    else
        PYTHONPATH="$pip_wheel" .venv/bin/python -m pip install -r requirements.txt
    fi
fi
exec .venv/bin/python benchmark.py "$@"
