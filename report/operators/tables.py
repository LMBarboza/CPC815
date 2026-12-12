"""Write the LaTeX tables of the operator report from the JSON-lines results.

Run from the repository root: ``uv run python report/operators/tables.py``. Every table is written to
``report/operators/tables/<name>.tex`` and holds seed-averaged errors in percent (mean, with the seed standard
deviation as a subscript).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from oplab import average_seeds, load_results, study_datasets

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "tables"
FNO = ROOT / "results" / "operators_fno.jsonl"
DON = ROOT / "results" / "operators_deeponet.jsonl"


def runs(path, tag):
    return average_seeds(load_results(path, tag=tag))


def pct(r, best=False) -> str:
    """``mean_{std}`` in percent, bold when ``best``."""
    mean, std = 100 * r.final_error, 100 * float(np.std(r.seed_errors))
    digits = 2 if mean < 10 else 1
    value = f"{mean:.{digits}f}"
    return (rf"$\mathbf{{{value}}}" if best else f"${value}") + rf"_{{\pm{std:.{digits}f}}}$"


def find(results, **conds):
    """The single run whose config (or dataset label, with ``dataset=``) matches ``conds``."""
    def ok(r):
        return all((r.config.data.label if k == "dataset" else getattr(r.config, k)) == v for k, v in conds.items())
    matches = [r for r in results if ok(r)]
    assert len(matches) == 1, (conds, len(matches))
    return matches[0]


def tex(label: str) -> str:
    """Dataset label for LaTeX: ``binary 6x3`` becomes ``binary 6$\\times$3``."""
    return label.replace("x", r"$\times$")


def tabular(spec: str, header: list[str], rows: list[list[str]], groups: list[int] = ()) -> str:
    """A booktabs tabular; a midrule is drawn before every row index in ``groups``."""
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for i, row in enumerate(rows):
        if i in groups:
            lines.append(r"\midrule")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main_table():
    fno = runs(FNO, "baseline")
    don = runs(DON, "baseline")
    rows, groups, n = [], [], 0
    for name, specs in study_datasets().items():
        groups.append(n)
        for s in specs:
            rs = [find(fno, dataset=s.label), find(don, dataset=s.label, branch="mlp"),
                  find(don, dataset=s.label, branch="cnn")]
            best = int(np.argmin([r.final_error for r in rs]))
            rows.append([tex(s.label)] + [pct(r, i == best) for i, r in enumerate(rs)])
            n += 1
    return tabular("lccc", ["dataset", "FNO", "DeepONet (MLP)", "DeepONet (CNN)"], rows, groups[1:])


def modes_pad_table():
    rs = runs(FNO, "modes_pad")
    labels = ["binary 6x6", "lognormal 6x6", "burgers 6x6"]
    pads = [0.0, 0.125, 0.25]
    header = ["modes"] + [rf"\multicolumn{{3}}{{c}}{{{tex(lab)}}}" for lab in labels]
    sub = [""] + [f"pad {p:g}" for _ in labels for p in pads]
    rows = [sub]
    for m in [4, 8, 12, 16]:
        row = [str(m)]
        for lab in labels:
            cells = [find(rs, dataset=lab, modes=m, pad_frac=p) for p in pads]
            row += [f"{100 * r.final_error:.2f}" for r in cells]
        rows.append(row)
    time = ["time (s)"]
    for lab in labels:
        time += [f"{np.mean([find(rs, dataset=lab, modes=m, pad_frac=p).history.wall_time for m in [4, 8, 12, 16]]):.0f}"
                 for p in pads]
    rows.append(time)
    return tabular("l" + "ccc" * 3, header, rows, [1, 5])


def fno_arch_table():
    wd = runs(FNO, "width_depth") + runs(FNO, "baseline")
    nc = runs(FNO, "no_coords")
    labels = ["binary 6x6", "lognormal 6x6", "burgers 6x6"]
    settings = [("width 16", dict(width=16, num_layers=4)), ("width 32 (base)", dict(width=32, num_layers=4)),
                ("width 64", dict(width=64, num_layers=4)), ("2 layers", dict(width=32, num_layers=2)),
                ("6 layers", dict(width=32, num_layers=6))]
    rows = []
    for name, kw in settings:
        cells = []
        for lab in labels:
            pad = 0.0 if lab.startswith("burgers") else 0.125
            cells.append(pct(find(wd, dataset=lab, pad_frac=pad, modes=12, coord_features=True, **kw)))
        n_params = find(wd, dataset="binary 6x6", modes=12, coord_features=True, pad_frac=0.125, **kw).n_params
        rows.append([name] + cells + [f"{n_params / 1e6:.2f} M"])
    rows.append(["no $(x, y)$ input"] + [pct(find(nc, dataset=lab)) for lab in labels] + [""])
    return tabular("lcccr", ["FNO"] + [tex(lab) for lab in labels] + ["parameters"], rows, [5])


def deeponet_table():
    base = runs(DON, "baseline")
    sens = runs(DON, "sensors") + base
    lat = runs(DON, "latent") + base
    labels = ["binary 6x6", "lognormal 6x6", "burgers 6x6"]
    header = ["setting"] + [rf"\multicolumn{{2}}{{c}}{{{tex(lab)}}}" for lab in labels]
    rows = [[""] + ["MLP", "CNN"] * 3]
    for n in [8, 16, 32]:
        rows.append([f"{n} $\\times$ {n} sensors"] + [f"{100 * find(sens, dataset=lab, branch=b, n_sensors=n, latent_dim=64).final_error:.1f}"
                                                      for lab in labels for b in ("mlp", "cnn")])
    for p in [16, 32, 64, 128, 256]:
        rows.append([f"$p = {p}$"] + [f"{100 * find(lat, dataset=lab, branch=b, latent_dim=p, n_sensors=16).final_error:.1f}"
                                      for lab in labels for b in ("mlp", "cnn")])
    return tabular("l" + "cc" * 3, header, rows, [1, 4])


def sizes_table():
    rs = runs(DON, "sizes") + [r for r in runs(DON, "baseline") if r.config.branch == "mlp"]
    labels = ["binary 6x6", "lognormal 6x6", "burgers 6x6"]
    rows = []
    for name, kw in [("branch 64", dict(branch_size=64, trunk_size=128)), ("base (128, 128)", dict(branch_size=128, trunk_size=128)),
                     ("branch 256", dict(branch_size=256, trunk_size=128)), ("trunk 64", dict(branch_size=128, trunk_size=64)),
                     ("trunk 256", dict(branch_size=128, trunk_size=256))]:
        sel = [find(rs, dataset=lab, **kw) for lab in labels]
        rows.append([name] + [pct(r) for r in sel] + [f"{sel[0].history.wall_time:.0f}"])
    return tabular("lcccr", ["MLP branch, widths"] + [tex(lab) for lab in labels] + ["time (s)"], rows)


def harmonics_table():
    rs = runs(DON, "harmonics") + [r for r in runs(DON, "baseline") if r.config.data.problem == "burgers"]
    rows = []
    for s in study_datasets()["burgers"]:
        rows.append([tex(s.label)] + [pct(find(rs, dataset=s.label, branch=b, trunk_harmonics=k))
                                 for b in ("mlp", "cnn") for k in (0, 4)])
    header = ["dataset", r"MLP, $(x, y)$", "MLP, $K = 4$", r"CNN, $(x, y)$", "CNN, $K = 4$"]
    return tabular("lcccc", header, rows)


def cost_table():
    fno = runs(FNO, "baseline")
    don = runs(DON, "baseline")
    models = [("FNO", fno, 5000), ("DeepONet (MLP)", [r for r in don if r.config.branch == "mlp"], 20000),
              ("DeepONet (CNN)", [r for r in don if r.config.branch == "cnn"], 20000)]
    rows = []
    for name, rs, steps in models:
        ela = [r for r in rs if r.config.data.problem == "elasticity"]
        wall = np.mean([r.history.wall_time for r in rs])
        rows.append([name, f"{ela[0].n_params:,}".replace(",", r"\,"), f"{steps:,}".replace(",", r"\,"),
                     f"{wall:.1f}", f"{1e3 * wall / steps:.2f}",
                     f"{np.mean([1e3 * r.inference_time for r in rs]):.1f}"])
    header = ["model", "parameters", "steps", "train (s)", "ms / step", "inference (ms)"]
    return tabular("lrrrrr", header, rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, fn in [("main", main_table), ("modes_pad", modes_pad_table), ("fno_arch", fno_arch_table),
                     ("deeponet", deeponet_table), ("sizes", sizes_table),
                     ("cost", cost_table), ("harmonics", harmonics_table)]:
        (OUT / f"{name}.tex").write_text(fn())
        print(f"wrote {name}.tex")
