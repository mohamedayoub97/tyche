# Contributing to Tyché

Thank you for your interest. Bug reports, tests, documentation and focused improvements are welcome.

## Set up

```bash
git clone https://github.com/mohamedayoub97/tyche.git && cd tyche
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest -q
```

## Guidelines

- **Be honest in code and docs.** Never fake a result; a component that cannot work must be excluded and reported. Do not add accuracy numbers that were not measured, and say what data a number comes from.
- Keep the layers separate: `vision` (pixels), `physics` (estimators), `models`/`learn` (networks and training), `gui` (Qt), `storage`. Heavy work never runs on the GUI thread.
- Cite the source of any equation in the docstring and add it to `tyche/refs.py`.
- Add a test for every behaviour change; run `python -m pytest -q` and `python -m pyflakes tyche scripts tests main.py` before opening a pull request.
- Do not commit personal footage, databases, `data/` contents or model files you trained on private data.
- Regenerate documentation assets with `python -m scripts.make_docs_assets <favicon|gif|screens>` if the interface changes.

## Commit messages

Imperative mood and a short scope, for example: `vision: relax colour range for shadowed coins`, `docs: explain coin view setting`, `tests: cover aliasing flag`.

## Pull requests

Describe what changed and how you verified it (command output, screenshots). State anything you could not test.
