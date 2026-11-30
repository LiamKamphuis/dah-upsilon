# Upsilon mass fits: DAH Project F1

Extended maximum-likelihood fits of the Υ(1S), Υ(2S), Υ(3S) peaks in LHCb 2015
dimuon data (brief: `docs/project_F1_description.md`). Analysis techniques inspired by:

The LHCb collaboration., Aaij, R., Beteta, C.A. et al. Production of J/ψ and mesons in pp collisions at $\sqrt{s} = 8$
 TeV. J. High Energ. Phys. 2013, 64 (2013). https://doi.org/10.1007/JHEP06(2013)064

## Setup

```bash
uv sync                 # creates .venv (Python 3.12) with numpy, scipy, iminuit, matplotlib, mplhep
```

## API

The API is intended to be fairly intuitive and flexible, allowing for simple model building, fitting, and viewing and comparison. 

Here is an example usage:

```python
import upsilon as ups

events = ups.load("small")                              # structured array: mass, pt, eta, p, pt1, pt2
model  = ups.build_model(("1S",), window=(9.0, 9.9))    # Gaussian + exponential
result = ups.fit(model, events["mass"])                 # extended unbinned ML (binned=True for binned)
print(result.summary())                                 # values, HESSE errors; minos=True for MINOS
ups.plotting.plot_fit(result, save="fit_1S.png")        # data, model, components, pulls
```
