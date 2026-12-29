# Contributing

Thanks for helping. This library is small on purpose, so the bar for a change is clarity and correctness.

## Setup

```bash
git clone https://github.com/peymanhc/crypto-indicators.git
cd crypto-indicators
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,charts]"
pytest && ruff check .
```

## Adding an indicator

1. Put the function in the module that fits (`trend`, `momentum`, `volatility`, `volume`) and export it in `__init__.py`.
2. Take pandas Series, return a Series or a DataFrame with named columns on the same index. Use `check_period` and `as_series` for validation.
3. Leave the warm-up as NaN. Never use `shift(-n)` or any other access to later rows in a value meant for signals.
4. Add the formula and its source to `docs/indicators.md`.
5. Add a test in `tests/test_reference.py` that recomputes the value with an independent, simple implementation, and add the function to `all_outputs` in `tests/test_properties.py` so the no-future-data test covers it.

## Reporting a wrong number

Open an issue with the input values, the output you got, the output you expected and the definition you compared against. Different platforms use different conventions (seeding, smoothing, sample or population deviation), so naming the convention matters.

## Style

`ruff check .` must pass. Keep functions pure and typed. No new runtime dependencies.
