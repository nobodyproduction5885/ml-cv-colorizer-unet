# Image Colorizer · Current scope

Experiment with a pre-alpha PyTorch baseline that estimates color from grayscale images.

The baseline requires Python 3.12. Training data and learned weights are separate inputs. Predicted colors are estimates.

## Validation boundaries

Start with the [source instructions](../README.md) and the [example or implementation](../model_parts/unet.py). Compare the observed result with the expected behavior before relying on it.

Use a clean Python 3.12 environment. A wheel contains the software, while data and learned weights require independent provenance.

Run `python scripts/check-public-source.py` with Python 3.10 or later for an offline link and inventory check. It does not install dependencies, start a service or validate application behavior.

## Test references

- [`tests/test_cli.py`](../tests/test_cli.py)
- [`tests/test_configuration.py`](../tests/test_configuration.py)
- [`tests/test_data_preparation.py`](../tests/test_data_preparation.py)

## Reporting results

Record the commit, operating system, tool versions, exact command and observed output. Distinguish source checks from interactive use, installation and release qualification. Mark checks that require unavailable inputs as unverified.
