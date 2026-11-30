"""Brief task 6: choose a selection that improves the signal purity.

1. 2D plots of each observable against mass.
2. Fit-free sideband estimate: which variable separates signal from background at all
3. Cut scan on that variable, one three-peak fit per cut: purity, S/sqrt(S+B) and, what the
   measurement needs, the statistical error on each mass.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

import upsilon as ups
from upsilon.io import MIN_MUON_PT, output_subdir
from upsilon.models import BASELINE_SIGNAL, share_tails

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset", default="small")
args = parser.parse_args()

events = ups.load(args.dataset)
for name, sample in ((args.dataset, events), ("mc", ups.load("mc"))):
    print(f"{name}: {len(ups.select_muons(sample))} of {len(sample)} events pass soft muon pT >= {MIN_MUON_PT} GeV")
# Step 1: each observable against mass
# pt1 is muon 1 of the pair
# ranges as in the variables plot of 01_measure_masses.py
ups.plotting.plot_vs_mass(events, ("eta", "p", "pt", "pt1"),
                          ranges={"eta": (1.5, 5.5), "p": (0, 500), "pt": (0, 30), "pt1": (0, 20)},
                          save=f"{output_subdir(args.dataset)}/variables_vs_mass.png")

# Step 2, fit-free. Count events in the 1S window and sidebands either side; for a background
# linear in mass, the sidebands (0.4 GeV in total) predict the background under the 0.2 GeV window.
WINDOW, SIDEBANDS = (9.36, 9.56), ((9.0, 9.2), (9.7, 9.9))
mass = events["mass"]
pt_min = np.minimum(events["pt1"], events["pt2"])
S0, _ = ups.sideband_subtract(mass, WINDOW, SIDEBANDS)
sideband = {}
for label, var, cuts in [("soft muon pT", pt_min, (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)),
                         ("dimuon pT", events["pt"], (0, 1, 2, 3, 5, 8)),
                         ("dimuon eta", events["eta"], (0, 2.5, 3.0, 3.5))]:
    sideband[label] = []
    for c in cuts:
        s, b = ups.sideband_subtract(mass[var >= c], WINDOW, SIDEBANDS)
        sideband[label].append({"cut": c, "eff": s / S0, "purity": s / (s + b), "signif": s / np.sqrt(s + b)})
        print(f"sideband: {label} >= {c}: signal kept {s / S0:.2f}, purity {s / (s + b):.3f}, "
              f"S/sqrt(S+B) {s / np.sqrt(s + b):.0f}")

fig, ax = plt.subplots(figsize=(12, 9))
for label, rows in sideband.items():
    ax.plot([r["eff"] for r in rows], [r["purity"] for r in rows], "o-", label=label)
ax.set(xlabel=r"$\Upsilon(1S)$ signal kept by the cut", ylabel=r"Purity $S/(S+B)$ in 9.36-9.56 GeV",
       title="Sideband estimate: purity against signal kept")
ax.margins(0.05)  # the LHCb style sets zero margins, which puts end points on the frame
ax.legend()
ups.plotting.save_figure(fig, f"{output_subdir(args.dataset)}/sideband_purity.png")

# Step 3, with fits. Purity scan: cut on the softer muon's pT (combinatorial background seems to be
# mostly a soft muon paired with anything; dimuon pT and eta barely separate signal from background).
# Each cut gets one three-peak baseline fit, which gives both figures of merit:
#   - S, B in mu +- 2 sigma per peak -> purity S/(S+B) and S/sqrt(S+B)
#   - the HESSE error on each mass, most impactful on a mass measurement.
CUTS = np.round(np.arange(1.0, 4.01, 0.25), 2)  # GeV; 1.0 = no cut
PEAKS = ("1S", "2S", "3S")
model = ups.build_model(signal=BASELINE_SIGNAL, share=share_tails(BASELINE_SIGNAL), tie_widths=True)
# Every cut starts from the no-cut fit: from the default start, MIGRAD sometimes
# lands in a false minimum where the double CB collapses to one CB (ratio -> 1), with
# -2 ln L worse by ~650 but a minimum Minuit still calls valid.
reference = ups.fit(model, events["mass"], binned=True, progress=False).values

scan = []
for cut in CUTS:
    r = ups.fit(model, events["mass"][pt_min >= cut], binned=True, start=reference, progress=False)
    row = {"cut": cut, "valid": r.valid}
    for p in PEAKS:
        mu, sigma = r.values[f"mu_{p}"], r.model.sigma(p, r.values)
        counts = r.model.component_counts([mu - 2 * sigma, mu + 2 * sigma], r.values)
        s, b = counts[p][0], sum(c[0] for k, c in counts.items() if k != p)  # other peaks count as background
        row[p] = {"mu": mu, "err": r.errors[f"mu_{p}"], "S": s, "B": b,
                  "purity": s / (s + b), "signif": s / np.sqrt(s + b)}
    scan.append(row)
    print(f"min muon pT >= {cut:.2f} GeV  valid={r.valid}  " + "  ".join(
        f"{p}: P={row[p]['purity']:.3f} S/sqrt(S+B)={row[p]['signif']:.0f} "
        f"err={1e3 * row[p]['err']:.3f} MeV" for p in PEAKS))

ups.save_json({"sideband": sideband, "cuts": scan}, "selection.json", args.dataset)

# One figure per figure of merit, for side-by-side panels in the report
cuts = np.array(CUTS)
CUT_LABEL = r"Soft muon $p_\perp$ cut [GeV/$c$]"
panels = {"purity": (lambda p: get(p, "purity"), r"$S/(S+B)$ in $\mu\pm2\sigma$", "Signal purity"),
          "significance": (lambda p: get(p, "signif") / get(p, "signif")[0], r"$S/\sqrt{S+B}$ / (no cut)",
                           r"Signal significance $S/\sqrt{S+B}$"),
          "stat_error": (lambda p: get(p, "err") / get(p, "err")[0], r"$\delta\mu_\mathrm{stat}$ / (no cut)",
                         r"Statistical uncertainty on $\mu$")}


def get(p, key):
    return np.array([row[p][key] for row in scan])


for name, (values, ylabel, title) in panels.items():
    fig, ax = plt.subplots(figsize=(12, 9))
    for p in PEAKS:
        ax.plot(cuts, values(p), "o-", label=rf"$\Upsilon({p})$")
    ax.set(xlabel=CUT_LABEL, ylabel=ylabel, title=title)
    ax.margins(0.05)
    ax.legend()
    ups.plotting.save_figure(fig, f"{output_subdir(args.dataset)}/selection_{name}.png")
