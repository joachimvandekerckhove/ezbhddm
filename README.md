# EZ Bayesian hierarchical drift diffusion model

This repository accompanies a paper.  Materials are collected on the Open Science Framework: [osf.io/bzkpn](https://osf.io/bzkpn/).

## Python environment

The tested environment is Python 3.12 on Ubuntu Linux x86_64. The Wiener
diffusion simulator also requires a C compiler and JAGS 4.3 or later with its
development headers. For example, on Ubuntu:

```sh
sudo apt-get install gcc jags libjags-dev
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Compile the simulator and run the existing unit tests from `src/`:

```sh
cd src
gcc -fPIC -shared -o c/wdm.so c/wdm.c -lm
python test.py
```

Launch the notebooks from the repository's `notebooks/` directory with
`jupyter notebook`. The simulation notebooks expect the repository's `src/`
directory and, for plotting existing simulations, trusted cache files in
`cache/`.

The pinned dependency file can be regenerated for Python 3.12 on Linux x86_64
with:

```sh
uv pip compile --generate-hashes --python-version 3.12 \
  --python-platform x86_64-unknown-linux-gnu \
  requirements.in --output-file requirements.txt
```

The historical dependency snapshot is available at commit
`dae8b6a81b4afc971ceab1d6eb4988fce996af63`:
`git show dae8b6a81b4afc971ceab1d6eb4988fce996af63:requirements.txt`.
Research caches use Python pickle serialization and must only be loaded when
they come from a trusted source; loading an untrusted pickle can execute code.

## Known dependency advisory

The current Pillow release (13.0.0) is affected by
[CVE-2026-137940](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9), which
concerns integer division and modulo in Pillow's `ImageMath` module. No patched
Pillow release is available at the time of this update. Pillow is required by
Matplotlib; this project uses Matplotlib for plots but does not call
`ImageMath` or otherwise use Pillow directly. The affected operations are not
reached by the repository's plotting or notebook code paths. The dependency
audit intentionally continues to report this advisory so CI can detect and
surface a future fix.
