# Repository Guidelines

## Design Principle

Optimize inference speed and concurrency while preserving the model's long-context capability and accuracy as far as possible. Treat long context and accuracy as constraints on any tuning decision, not as quantities to trade against throughput.


## Runtime Environment

The service runs from `.venv` in this repository, a Python 3.11 virtual environment that git ignores and no checkout reproduces. Every entry script runs `.venv/bin/python`, and `pyrightconfig.json` points type checking at the same environment.

Use that interpreter for the service, the tests, and every validation command, so that what is checked is what runs. Locally tuned kernel configuration files live in its `site-packages` and are not package content: rebuilding or reinstalling the environment discards them, and they must be restored afterwards.
