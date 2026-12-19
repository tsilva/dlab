<p align="center">
  <img src="https://raw.githubusercontent.com/tsilva/dlab/main/logo.png" alt="dlab" width="256" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🧪 Run reproducible deep learning experiments locally and in cloud 🧪</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/dlab/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/dlab/ci.yml?branch=main&amp;label=CI" alt="CI workflow status on main" /></a>
  <a href="https://github.com/tsilva/dlab/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12-blue" alt="Python 3.12" /></a>
  <a href="https://github.com/tsilva/dlab/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT license" /></a>
</p>

dlab runs controlled deep-learning experiments from Hydra configs. It includes
PyTorch Lightning recipes for classifiers and autoencoders on MNIST,
Fashion-MNIST, and CIFAR-10.

## Quickstart

Install the locked environment and run a local MNIST debug pass:

```bash
git clone https://github.com/tsilva/dlab.git
cd dlab
uv sync --locked --no-config --exclude-newer '24 hours' --extra dev
```

```bash
uv run python train.py experiment=mnist_mlp trainer=debug dataset.num_workers=0
```

The debug configuration exercises the training loop before longer runs.
The guide covers research tracks, sweeps, remote launchers, and where results
are stored.

[Read the dlab experiment guide](https://github.com/tsilva/dlab/blob/main/docs/dlab-guide.md) for the full reference.

## License

[MIT License](LICENSE).
