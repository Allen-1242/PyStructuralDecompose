# PyStructuralDecompose

Python version of the R package [StructuralDecompose](https://github.com/Allen-1242/StructuralDecompose).

StructuralDecompose splits a time series into trend, seasonality and remainder. It is built for series with significant level shifts: it finds the breakpoints first, then smooths each level separately. It also returns the anomalies it detects.

The method is described in https://arxiv.org/pdf/2510.04974

## Installation

``` sh
pip install git+https://github.com/Allen-1242/PyStructuralDecompose
```

To use `plot=True`, install matplotlib as well.

## Example

``` python
import numpy as np
from structuraldecompose import StructuralDecompose

rng = np.random.default_rng(0)
data = np.concatenate([rng.normal(10, 1, 60), rng.normal(30, 1, 60)])

result = StructuralDecompose(data, frequency=12)
result["breakpoints"]  # array([  0,  60, 120])
```

The breakpoints include the start (0) and the end of the series. Any value in between is a level shift.

## Differences from the R package

The functions have the same names and defaults, and return the same fields. The breakpoints come from the [ruptures](https://centre-borelli.github.io/ruptures-docs/) library instead of the R packages, so results can differ on some series. The notes at the top of `src/structuraldecompose/decompose.py` list the differences.

## Running the tests

``` sh
pip install -e ".[test]"
pytest
```

## License

MIT
