# Image Colorizer

**Research demo · Experimental** · Source under review

Experiment with a pre-alpha PyTorch baseline that estimates color from grayscale images.

[Current scope](docs/STATUS.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## Try a small example

Start with [`model_parts/unet.py`](model_parts/unet.py).

Check the single-channel input and predicted color output. Record the training data rights, seed, checkpoint and held-out metric. The repository does not supply a trained checkpoint.

## Scope and data

The baseline requires Python 3.12. Training data and learned weights are separate inputs. Predicted colors are estimates.

Use fictional inputs in a separate workspace. Keep credentials, personal data, exports and backups outside the checkout.

## Check the source

Use a dedicated Python environment that meets the [project requirements](pyproject.toml). Install the Python `build` frontend in that environment before building a wheel. Start in a clean checkout at the repository root.

```sh
python -m build --wheel
```

Use a clean Python 3.12 environment. A wheel contains the software, while data and learned weights require independent provenance.

These checks cover selected components. See [validation boundaries](docs/STATUS.md) before using the results to assess a release.

## License

[Source-available evaluation](LICENSE) applies to the original project material. Third-party components retain their own terms.
