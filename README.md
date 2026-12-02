# Coastal Service-Life Estimator

A free, open-source tool that estimates how long reinforced concrete near the sea will last before its reinforcing steel starts to corrode, and how that changes with the concrete mix and the depth of cover.

It has three parts:

1. **Simulation** – a chloride-diffusion model gives the number of years until chloride at the steel reaches the level at which corrosion starts.
2. **Uncertainty** – a Monte Carlo analysis varies the uncertain inputs and reports a range of years and the probability that corrosion starts before the design life.
3. **Machine-learning surrogate** – a model trained on thousands of simulations reproduces the simulator almost instantly, so that many design options can be compared at once.

> **Status: prototype, version 0.1.** This is research software. It has not been checked against measurements from real structures and must not be used to design or assess a structure. See [Limitations](#limitations).

This is the third tool in a set. The [Sustainable Materials Selector](https://github.com/mdshahajalal118/sustainable-materials-selector) ranks candidate mixes on strength, carbon and cost, and the [Concrete Acceptance Checker](https://github.com/mdshahajalal118/concrete-acceptance-checker) checks strength test results. This tool adds durability, which the other two do not cover.

## Example

```
python -m servicelife.cli simulate --wcm 0.40 --slag 35 --fly-ash 20 --cover 65 --zone within_800m --temp 21 --design-life 75
```

```
Best estimate: corrosion starts after 68.0 years; first repair after about 74.0 years
With uncertainty (2000 samples): 10th percentile 41.4 years, median 70.9, 90th percentile 119.8
Probability that corrosion starts before 75 years: 55.5%
```

Comparing seven options in the marine spray zone at 21 °C (`python -m servicelife.cli screen examples/options.csv --zone marine_spray --temp 21`):

| Option | w/cm | Slag % | Fly ash % | Cover (mm) | Years to start of corrosion (simulated) | Surrogate estimate |
|---|---|---|---|---|---|---|
| G: slag and fly ash | 0.40 | 35 | 20 | 65 | 47.5 | 58.1 |
| F: 30% slag, low w/cm | 0.38 | 30 | 0 | 65 | 18.9 | 16.9 |
| D: 50% slag | 0.45 | 50 | 0 | 50 | 12.9 | 13.1 |
| E: 25% fly ash | 0.45 | 0 | 25 | 50 | 9.3 | 11.1 |
| B: plain cement, more cover | 0.45 | 0 | 0 | 75 | 9.2 | 8.5 |
| C: 30% slag | 0.45 | 30 | 0 | 50 | 8.5 | 8.6 |
| A: plain cement | 0.45 | 0 | 0 | 50 | 5.2 | 5.3 |

In this model, replacing cement with slag and fly ash does more for durability than adding 25 mm of cover to a plain-cement mix.

## How good is the surrogate?

The surrogate was trained on 2,400 simulated designs and tested on 600 it had not seen:

| Measure | Result |
|---|---|
| R² (on the logarithm of years) | 0.99 |
| Typical difference from the simulator | 7% |
| 9 designs in 10 are within | 22% |

The surrogate copies the simulator. These figures say how well it copies; they say nothing about how well the simulator matches real structures. For any option that matters, run the simulation itself: the `screen` command reports both numbers side by side.

The numerical solution is checked against the exact error-function solution of the diffusion equation (constant diffusion, constant surface chloride) and agrees within 3%.

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
python -m servicelife.cli train
python -m unittest discover tests
```

Training simulates 3,000 designs and takes about three minutes.

## Inputs

| Input | Meaning |
|---|---|
| `--wcm` | water-cementitious ratio (supported range 0.30 to 0.60) |
| `--slag`, `--fly-ash` | percentage of the cementitious material (slag up to 70, fly ash up to 50) |
| `--cover` | concrete cover to the reinforcement, mm (25 to 100) |
| `--zone` | exposure zone: `marine_splash`, `marine_spray`, `within_800m`, `within_1500m` |
| `--temp` | mean annual temperature, °C (10 to 30) |
| `--design-life` | years, for the probability calculation |

## Parameters

All model parameters are in `config/parameters.yaml`. **They follow the published description of the Life-365 service-life model as the author understands it and have not been checked line by line against a cited edition. The uncertainty values used in the Monte Carlo analysis are the author's own assumptions.** Check and replace every value before any real use.

## Method in brief

- **Diffusion.** Fick's second law in one dimension, solved by an explicit finite-difference scheme.
- **Diffusion coefficient.** Depends on the water-cementitious ratio; falls with age, faster with slag and fly ash; rises with temperature (Arrhenius relation).
- **Surface chloride.** Rises linearly to a maximum that depends on the exposure zone.
- **Corrosion start.** When chloride at the cover depth reaches a threshold. A fixed propagation period is added to estimate the first repair.
- **Uncertainty.** Monte Carlo sampling of the diffusion coefficient, its decline with age, the cover, the surface chloride and the threshold.
- **Surrogate.** Gradient-boosting regression (scikit-learn `HistGradientBoostingRegressor`) on the logarithm of simulated years.

More detail is in [docs/METHOD.md](docs/METHOD.md).

## Limitations

- **Not validated against real structures.** No field or laboratory durability data is used anywhere in this tool.
- **Chloride only.** Flooding, wave and storm loading, carbonation, sulfate attack, freeze-thaw and cracking are not modelled. Cracks in particular let chloride in far faster than diffusion.
- **Initiation, not failure.** The result is the start of corrosion, plus a fixed allowance to first repair. It is not the life of the structure.
- **Uncoated steel only.** Corrosion inhibitors, coated or stainless bars, membranes and sealers are not included.
- **Unverified parameters and assumed uncertainty**, as stated above.
- **One-dimensional.** Corners and edges, where chloride enters from two faces, are not modelled.

## Roadmap

- Check the parameters against cited sources and record the source of each.
- Compare predictions with published chloride profiles from real structures.
- Add corrosion inhibitors and alternative reinforcement.
- Add cracking and two-dimensional ingress at corners.
- Link the mix inputs to the Sustainable Materials Selector so that one mix description serves all three tools.

## Author

Mohammad Shahjalal, doctoral student in Industrial Engineering, Lamar University.

The first version of this code was written with AI coding assistance. The author is responsible for reviewing, testing and maintaining it.

## Licence

MIT Licence (see [LICENSE](LICENSE)).

## References

- Life-365 Consortium. *Life-365 Service Life Prediction Model and Computer Program for Predicting the Service Life and Life-Cycle Cost of Reinforced Concrete Exposed to Chlorides*, user's manual. Consult the current edition.
- Crank, J. (1975). *The Mathematics of Diffusion*, 2nd ed. Oxford University Press.
- Thomas, M. D. A., and Bamforth, P. B. (1999). Modelling chloride diffusion in concrete: effect of fly ash and slag. *Cement and Concrete Research*, 29(4), 487–495.
