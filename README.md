# EZ Bayesian hierarchical drift diffusion model

This repository accompanies a paper.  Materials are collected on the Open Science Framework: [osf.io/bzkpn](https://osf.io/bzkpn/).

## Python environment

The tested environment is Python 3.12 on Ubuntu Linux x86_64. The Wiener
diffusion simulator also requires a C compiler and JAGS 4.3 or later. For
example, on Ubuntu:

```sh
sudo apt-get install build-essential jags libjpeg-dev zlib1g-dev libfreetype6-dev
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-build.txt
python -m pip install --require-hashes --no-build-isolation -r requirements.txt
python -m pip check
```

Compile the simulator and run the existing unit tests from `src/`:

```sh
cd src
gcc -fPIC -shared -o c/wdm.so c/wdm.c -lm
python test.py
python check_pillow.py
python check_replay.py
```

Launch the notebooks from the repository's `notebooks/` directory with
`jupyter notebook`. The simulation notebooks expect the repository's `src/`
directory and, for plotting existing simulations, trusted cache files in
`cache/`.

The pinned dependency file can be regenerated for Python 3.12 on Linux x86_64
with uv 0.13.15. Review changes before replacing either lock.

```sh
uv pip compile --generate-hashes --no-header --no-annotate requirements-build.in -o requirements-build.txt
uv pip compile --generate-hashes --python-version 3.12 \
  --python-platform x86_64-unknown-linux-gnu \
  requirements.in --output-file requirements.txt
```

The historical dependency snapshot is available at commit
`dae8b6a81b4afc971ceab1d6eb4988fce996af63`:
`git show dae8b6a81b4afc971ceab1d6eb4988fce996af63:requirements.txt`.
Research caches use Python pickle serialization and must only be loaded when
they come from a trusted source; loading an untrusted pickle can execute code.

## Reproduction scope

For the full tree before the dependency update, use a separate worktree
(`git worktree add --detach ../ezbhddm-before-update dae8b6a81b4afc971ceab1d6eb4988fce996af63`).
That snapshot includes an external editable dependency and old packages with
known vulnerabilities. It does not establish the exact publication environment.

The replay test seeds NumPy, the C simulator, and JAGS only inside the test.
For each of drift, bound, and nondt, it compares two runs of 20 participants
and 40 trials per participant. It prints a digest of the response times,
accuracy and posterior draws for comparison across environments. Run on
the same OS, architecture, Python and native toolchain for byte comparisons.
The test does not reconstruct the original random states or certify that
the published tables and figures have been reproduced.

## Temporary Pillow source pin

Pillow 13.0.0 has an outstanding [ImageMath advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
The lock uses [upstream fix 10641](https://github.com/python-pillow/Pillow/pull/10641)
at its exact merge commit, verified by archive SHA-256. This development
build reports 13.1.0.dev0. Install the pinned build tools first in a fresh
environment with Python development headers. The source build may have
different optional codecs from a binary wheel. The project tests PNG plotting.

PyPI's audit service skips unpublished builds. CI uses OSV version checks
and separately exercises both corrected ImageMath operations. Version checks
alone cannot certify an unreleased commit. When a fixed release is available,
replace the URL in requirements.in, regenerate the lock, rerun the tests and
remove the temporary build steps and release reminder.
