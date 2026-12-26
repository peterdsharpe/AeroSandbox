#!/bin/bash
# Installs the AeroSandbox with which the pages run: .github/install-for-docs.sh [more packages]
#
# - Before the site goes online ($publish is "true"): what readers get from PyPI. This must be the version here, so that
#   no site of an unreleased or old version replaces the one online. After a release, PyPI takes a few minutes.
# - To check changes: the version here from PyPI, or, if that is not released yet, the code here.
set -e
export UV_TORCH_BACKEND=cpu  # The guide on gradients needs PyTorch, but not its gigabytes for graphics cards
version=$(uv version --short)
uv venv --python 3.13

if [ "$publish" = true ]; then
  for _ in $(seq 40); do  # 20 minutes
    if uv pip install --upgrade --refresh "$@" "aerosandbox[full]"; then
      installed=$(uv pip show aerosandbox | sed -n 's/^Version: //p')
      [ "$installed" = "$version" ] && exit 0
    fi
    sleep 30
  done
  echo "::error::PyPI gives AeroSandbox ${installed:-nothing}, but this is $version. So this site does not go online."
  exit 1
fi

uv pip install "$@" "aerosandbox[full]==$version" || uv pip install "$@" ".[full]"
