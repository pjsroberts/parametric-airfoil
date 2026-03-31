# parametric-airfoil

automated airfoil analysis pipeline. give it an airfoil and flight
conditions, get back polars, comparisons, and data — in one command.

## The Problem

Running an airfoil trade study means manually setting up each case,
running it, exporting data, and building comparison plots. for a
3-airfoil comparison across 4 Reynolds numbers, that's 12 manual runs.

This tool does it in one line.

## Example Output

### Airfoil Comparison

![comparison](images/comparison.png)
*NACA 0012 vs 2412 vs 4412 at Re = 10⁶*

### Single Airfoil Polar

![polar](images/polar.png)
*NACA 2412 at Re = 5×10⁵*

### Reynolds Number Sweep

![reynolds sweep](images/reynolds_sweep.png)
*NACA 2412 across Re = 10⁵ to 5×10⁶*

## Quick Start

```bash
git clone git@github.com:YOUR_USERNAME/parametric-airfoil.git
cd parametric-airfoil
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. python analyze.py --compare naca0012 naca2412 naca4412 --re 1e6
```

## Usage

### Command Line

```bash
# single airfoil
PYTHONPATH=. python analyze.py --airfoil naca2412 --re 500000 --aoa -5:15:1

# compare airfoils
PYTHONPATH=. python analyze.py --compare naca0012 naca2412 naca4412 --re 1e6

# reynolds number sweep
PYTHONPATH=. python analyze.py --airfoil naca2412 --re-sweep 1e5 5e5 1e6 5e6
```

### As a Library

```python
from src.analysis import analyze_airfoil, compare_airfoils, FlightCondition
from src.plots import plot_polar

condition = FlightCondition(reynolds=1e6, alpha_start=-5, alpha_end=15, alpha_step=0.5)
results = compare_airfoils(["naca0012", "naca2412", "naca4412"], condition)
plot_polar(results, output="comparison.png")

for r in results:
    print(r.summary())
```

## Features

- NACA 4-digit airfoil analysis via AeroSandbox/NeuralFoil
- angle of attack sweeps with configurable range
- multi-airfoil comparison plots
- Reynolds number sensitivity studies
- CSV data export for further analysis
- publication-quality 4-panel polar plots

## Stack

python · numpy · scipy · matplotlib · pandas · aerosandbox

## License

MIT
