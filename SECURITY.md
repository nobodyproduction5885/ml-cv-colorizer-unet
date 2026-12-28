# Security policy for Image Colorizer

## Reporting a problem

Use [GitHub private reporting](https://github.com/nobodyproduction5885/ml-cv-colorizer-unet/security/advisories/new) if the repository offers it. If the form is unavailable, open an issue asking only for a private contact. Keep technical details private until a channel is agreed.

Include the affected commit, operating system, dependency versions, impact and a minimal example using fictional data. Remove credentials, identifying details, logs containing personal paths and private project files. Never post sensitive material in a public issue.

## Review scope

Reports about the current default branch are useful for this source edition. No release support window or response time is guaranteed. See the [project limits](docs/STATUS.md).

The baseline requires Python 3.12. Training data and learned weights are separate inputs. Predicted colors are estimates.

Use an isolated copy for evaluation. Inspect installation scripts and dependencies before enabling them. Keep local listeners on loopback unless you have reviewed authentication and network access. Protect backups independently from the checkout.

## Image processing

Keep Pillow up to date. Use trusted samples for local tests. Avoid passing user input to Pillow’s `ImageMath` evaluators. Isolate any workflow that accepts external images and apply file size, pixel count and processing time limits before using it with real data.
