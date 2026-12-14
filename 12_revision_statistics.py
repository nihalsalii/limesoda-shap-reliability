"""Revision step 12 - statistics reported in the revised manuscript and the
Supporting Information (Tables 3 and S2-S6).

Reads only results/ (steps 06-11). Writes
  results/revision_statistics.txt     all numbers quoted in Sections 3.1-3.5
  results/revision_tables/*.csv       Tables 3, S2, S3, S4, S5 and S6
Run:  python 12_revision_statistics.py
"""
import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import revision_data as D

W = D.WIDTHS
OUT = os.path.join(D.RES, "revision_tables")


def wil(x):
    """Two-sided Wilcoxon signed-rank test of median(x) = 0, with r = |Z|/sqrt(n)."""
    x = np.asarray(x, float)
    n = len(x)
    res = stats.wilcoxon(x)
    z = (res.statistic - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    return f"n={n} median={np.median(x):.3f} V={res.statistic:.0f} p={res.pvalue:.2g} r={abs(z) / np.sqrt(n):.2f} positive={(x > 0).sum()}"


def sp(x, y):
    r, p = stats.spearmanr(x, y)
    return f"rho={r:.2f} p={p:.2g}"


def mixed(formula, data, group):
    m = smf.mixedlm(formula, data, groups=data[group]).fit(reml=True)
    return " ".join(f"{k}={m.params[k]:.3f}(p={m.pvalues[k]:.2g})" for k in m.params.index if k != "Group Var")


def q(s):
    return f"{s.median():.2f} ({s.quantile(.25):.2f}–{s.quantile(.75):.2f})"


def main():
    os.makedirs(OUT, exist_ok=True)
    R = D.stability("raw"); T = D.task_means(R)
    r0 = R[R.rep == 0].set_index(["dataset", "target"])
    pre = {p: D.stability(p).set_index(["dataset", "target"]) for p in ["snv", "sg1"]}
    A = D.agreement("raw"); Ap = {p: D.agreement(p).set_index(["dataset", "target"]) for p in ["snv", "sg1"]}
    O = D.ossl(); PA = D.alignment(); acc, tshap = D.tabpfn()
    accI = acc.set_index(["dataset", "target"])

    print("=== 3.1 Predictive performance (raw: means over 10 repetitions)")
    for m in ["r2_cat", "r2_cnn"]:
        print(m, f"median={T[m].median():.2f} range={T[m].min():.2f}..{T[m].max():.2f}")
    sdT = R.groupby(["dataset", "target"])[["r2_cat", "r2_cnn"]].std()
    print("mean SD across repetitions", sdT.mean().round(3).to_dict())
    print("CatBoost - CNN", wil(T.r2_cat - T.r2_cnn), "| |diff| < 0.10:", int((abs(T.r2_cat - T.r2_cnn) < 0.1).sum()))
    print("by property", T.groupby("prop")[["r2_cat", "r2_cnn"]].median().round(2).to_dict())
    for p in pre:
        print(p, "CatBoost vs raw (rep 0)", wil(pre[p].r2_cat - r0.r2_cat), "| CNN", wil(pre[p].r2_cnn - r0.r2_cnn))
    j = accI.join(r0[["r2_cat", "r2_cnn"]])
    print("TabPFN", f"median={acc.r2_tabpfn.median():.2f} range={acc.r2_tabpfn.min():.2f}..{acc.r2_tabpfn.max():.2f}")
    print("TabPFN - CatBoost", wil(j.r2_tabpfn - j.r2_cat), "| TabPFN - CNN", wil(j.r2_tabpfn - j.r2_cnn))

    print("\n=== 3.2 RQ1 spectral scale")
    print(f"band stability mean={T.raw_stability.mean():.2f} median={T.raw_stability.median():.2f} range={T.raw_stability.min():.2f}..{T.raw_stability.max():.2f}")
    print(f"zero-importance share mean={T.zero_frac.mean():.2f}", T.groupby("dom").zero_frac.mean().round(2).to_dict())
    print(f"band stability, used bands only: mean={T.raw_stability_nonzero.mean():.2f} median={T.raw_stability_nonzero.median():.2f}")
    for w in W:
        print(f"{w:>3} units: S mean={T[f'stab_{w}'].mean():.2f} random mean={T[f'null_{w}'].mean():.2f} "
              f"S>band in {(T[f'stab_{w}'] > T.raw_stability).sum()} tasks | gain {wil(T[f'gain_{w}'])}")
    print("gain100 dataset level", wil(T.groupby("dataset").gain_100.mean()))
    print(f"gain100 > 0 in {(R.gain_100 > 0).mean():.3f} of task-repetitions; in every repetition for "
          f"{int(R.groupby(['dataset', 'target']).gain_100.apply(lambda s: (s > 0).all()).sum())} tasks")
    sdS = R.groupby(["dataset", "target"])[["raw_stability", "stab_100", "gain_100"]].std().mean()
    print("mean SD across repetitions", sdS.round(3).to_dict())

    def minw(row, th):
        for w in W:
            if row[f"stab_{w}"] >= th:
                return str(w)
        return "not reached"
    for th in [0.7, 0.8]:
        R[f"mw{th}"] = R.apply(lambda row: minw(row, th), axis=1)
        print(f"smallest width with S >= {th}:", T.apply(lambda row: minw(row, th), axis=1).value_counts().to_dict(),
              "| tasks whose width varies across repetitions:",
              int(R.groupby(["dataset", "target"])[f"mw{th}"].nunique().gt(1).sum()))
    for p in pre:
        g = pre[p].stab_100 - pre[p].null_100
        print(p, f"band median={pre[p].raw_stability.median():.2f} (raw rep0 {r0.raw_stability.median():.2f})",
              "| band vs raw", wil(pre[p].raw_stability - r0.raw_stability),
              f"| S100 median={pre[p].stab_100.median():.2f}", "| gain100", wil(g),
              "| gain change vs raw", wil(g - (r0.stab_100 - r0.null_100)))

    print("\n=== 3.3 RQ2 drivers")
    for v in ["lratio", "lp", "ln", "zero_frac", "r2_cat"]:
        print(f"{v}: band {sp(T[v], T.raw_stability)} | region100 {sp(T[v], T.stab_100)}")
    print("bands vs unused share", sp(T.lp, T.zero_frac))
    Dm = T.groupby("dataset")[["raw_stability", "lratio", "lp", "ln", "zero_frac", "r2_cat"]].mean()
    for v in ["lratio", "lp", "ln", "zero_frac", "r2_cat"]:
        print("dataset level", v, sp(Dm[v], Dm.raw_stability))
    for f in ["raw_stability ~ lratio", "raw_stability ~ lp + ln", "raw_stability ~ lp + ln + r2_cat",
              "stab_100 ~ lp + ln", "stab_100 ~ lp + ln + r2_cat"]:
        print("mixed (dataset intercept)", f, "|", mixed(f, T, "dataset"))
    for d, g in T.groupby("dom"):
        print(d, "band vs R2", sp(g.r2_cat, g.raw_stability), "| band vs samples", sp(g.ln, g.raw_stability))
    print("OSSL medians by n:", O.groupby("n")[["raw_stability", "stab_100", "r2_cat"]].median().round(2).to_dict())
    for y in ["raw_stability", "stab_100", "r2_cat"]:
        print("OSSL mixed", y, "~ ln |", mixed(f"{y} ~ ln", O, "grp"))
    print("OSSL mixed raw_stability ~ ln + r2_cat |", mixed("raw_stability ~ ln + r2_cat", O, "grp"))
    lo, hi = O[O.n == 50].set_index("grp"), O[O.n == 500].set_index("grp")
    for y in ["raw_stability", "stab_100", "r2_cat"]:
        print("OSSL 500 - 50", y, wil(hi[y] - lo[y]))
    S = T[(T.r2_cat >= 0.2) & (T.r2_cnn >= 0.2)]
    keyS = set(zip(S.dataset, S.target))
    print(f"\nR2 >= 0.2 subset: {len(S)} tasks, {S.dataset.nunique()} datasets", S.prop.value_counts().to_dict())
    print("subset gain100", wil(S.gain_100), "| band vs R2", sp(S.r2_cat, S.raw_stability), "| band vs bands", sp(S.lp, S.raw_stability))
    print("subset mixed band", mixed("raw_stability ~ lp + ln", S, "dataset"), "| region", mixed("stab_100 ~ lp + ln", S, "dataset"))
    As = A[[k in keyS for k in zip(A.dataset, A.target)]]
    print(f"subset agreement median={As.cross.median():.2f}", "CatBoost seed - A", wil(As.cat_seed - As.cross), "| CNN seed - A", wil(As.cnn_seed - As.cross))
    keyP = {(a, b.replace("_target", "")) for a, b in keyS}
    Ps = PA[(PA.source == "LimeSoDa").values & np.array([(d, t) in keyP for d, t in zip(PA.dataset, PA.target)])]
    print(f"subset enrichment median={Ps.E.median():.2f}", wil(Ps.E - 1))

    print("\n=== 3.4 RQ3 agreement")
    for c in ["ceiling_cat", "ceiling_cnn", "cat_seed", "cnn_seed", "cross"]:
        print(c, f"median={A[c].median():.2f} mean={A[c].mean():.2f} range={A[c].min():.2f}..{A[c].max():.2f}")
    print("A < 0.5 in", int((A.cross < 0.5).sum()), "tasks; mean SD across repetitions", round(A.cross_sd.mean(), 2))
    print("CatBoost seed - A", wil(A.cat_seed - A.cross), "| CNN seed - A", wil(A.cnn_seed - A.cross), "| CatBoost seed - CNN seed", wil(A.cat_seed - A.cnn_seed))
    Da = A.groupby("dataset")[["cross", "cat_seed", "cnn_seed"]].mean()
    print("dataset level", wil(Da.cat_seed - Da.cross), "|", wil(Da.cnn_seed - Da.cross))
    print("by domain", A.groupby("dom").cross.mean().round(2).to_dict())
    print("OSSL", {c: round(O[c].median(), 2) for c in ["ceiling_cat", "ceiling_cnn", "cat_seed_consistency", "cnn_seed_consistency", "cross2"]})
    print("OSSL seed - A", wil(O.cat_seed_consistency - O.cross2), "|", wil(O.cnn_seed_consistency - O.cross2))
    for p in Ap:
        print(p, f"A (first two repetitions) median={Ap[p].cross_first2.median():.2f} (raw {A.cross_first2.median():.2f})",
              "| vs raw", wil(Ap[p].cross_first2 - A.set_index(['dataset', 'target']).cross_first2),
              "| A < 0.5 in", int((Ap[p].cross_first2 < 0.5).sum()))
    print(f"raw A (first two repetitions) < 0.5 in {(A.cross_first2 < 0.5).sum()} tasks")
    tj = tshap.merge(acc[["dataset", "target", "r2_tabpfn"]], on=["dataset", "target"])
    print("TabPFN subset R2 median", round(tj.r2_tabpfn.median(), 2))
    for c in ["agree_cat_cnn", "agree_cat_tabpfn", "agree_cnn_tabpfn", "ceiling_cat_reduced", "ceiling_cnn_reduced"]:
        print(c, f"median={tj[c].median():.2f} range={tj[c].min():.2f}..{tj[c].max():.2f}")
    print("TabPFN pairs vs CatBoost-CNN:", wil(tj.agree_cat_tabpfn - tj.agree_cat_cnn), "|", wil(tj.agree_cnn_tabpfn - tj.agree_cat_cnn))
    cmin = tj[["ceiling_cat_reduced", "ceiling_cnn_reduced"]].min(axis=1)
    for c in ["agree_cat_cnn", "agree_cat_tabpfn", "agree_cnn_tabpfn"]:
        print("ceiling -", c, wil(cmin - tj[c]))
    print("all three pairs > 0.5 in", int((tj[["agree_cat_cnn", "agree_cat_tabpfn", "agree_cnn_tabpfn"]].min(axis=1) > 0.5).sum()), "tasks")
    print("agreement with TabPFN vs its R2:", sp(tj.r2_tabpfn, tj.agree_cat_tabpfn), "|", sp(tj.r2_tabpfn, tj.agree_cnn_tabpfn))

    print("\n=== 3.5 RQ4 physical alignment")
    for src in ["LimeSoDa", "OSSL"]:
        e = PA[PA.source == src].E
        print(src, f"E median={e.median():.2f} IQR={e.quantile(.25):.2f}-{e.quantile(.75):.2f} E>1 share={(e > 1).mean():.2f}", wil(e - 1))
    print("LimeSoDa E by property and model", PA[PA.source == "LimeSoDa"].groupby(["target", "model"]).E.median().round(2).to_dict())
    pw = PA.pivot_table(index=["source", "dataset", "target"], columns="model", values="E")
    print("CatBoost - CNN", wil(pw["CatBoost"] - pw["1D-CNN"]))
    lim = PA[PA.source == "LimeSoDa"].merge(T.assign(target=T.prop)[["dataset", "target", "r2_cat", "r2_cnn"]], on=["dataset", "target"])
    print("E vs R2: CatBoost", sp(lim[lim.model == "CatBoost"].r2_cat, lim[lim.model == "CatBoost"].E),
          "| CNN", sp(lim[lim.model == "1D-CNN"].r2_cnn, lim[lim.model == "1D-CNN"].E))
    po = PA[PA.source == "OSSL"].copy()
    po["n"] = po.dataset.str.extract(r"\.n(\d+)$", expand=False).astype(int)
    print("OSSL E median by n", po.groupby(["model", "n"]).E.median().round(2).to_dict())

    # ---- tables
    T2 = T.set_index(["dataset", "target"]).join(accI.r2_tabpfn)
    for p in pre:
        T2 = T2.join(pre[p][["r2_cat", "r2_cnn"]].add_suffix("_" + p))
    rows = []
    for g, d in list(T2.groupby("prop")) + [("All tasks", T2)]:
        rows.append([g, len(d), q(d.r2_cat), q(d.r2_cnn), q(d.r2_tabpfn)] +
                    [f"{d[c].median():.2f}" for c in ["r2_cat_snv", "r2_cat_sg1", "r2_cnn_snv", "r2_cnn_sg1"]])
    pd.DataFrame(rows, columns=["Property", "n", "CatBoost raw", "1D-CNN raw", "TabPFN raw", "CatBoost SNV",
                                "CatBoost SG1", "1D-CNN SNV", "1D-CNN SG1"]).to_csv(f"{OUT}/table3_accuracy.csv", index=False)
    mlp = pd.read_csv(os.path.join(D.RES, "mlp_results.csv"))
    r0p = r0.reset_index().assign(target=lambda x: x.prop)[["dataset", "target", "r2_cat", "r2_cnn"]]
    mlp.merge(r0p, on=["dataset", "target"]).to_csv(f"{OUT}/tableS2_mlp.csv", index=False)
    rows = [["Single bands", q(T.raw_stability), "", "", "", "", ""]]
    sdg = R.groupby(["dataset", "target"])[[f"gain_{w}" for w in W]].std().mean()
    for w in W:
        g = T[f"gain_{w}"]
        rows.append([f"{w} units", q(T[f"stab_{w}"]), q(T[f"null_{w}"]), f"{g.median():.2f}", int((g > 0).sum()),
                     f"{stats.wilcoxon(g).pvalue:.2g}", f"{sdg[f'gain_{w}']:.2f}"])
    pd.DataFrame(rows, columns=["Width", "S contiguous", "S random", "gain median", "tasks gain>0", "p", "SD of gain"]).to_csv(f"{OUT}/tableS3_widths.csv", index=False)
    rows = [["Raw", q(r0.raw_stability), q(r0.stab_100), q(r0.null_100), f"{(r0.stab_100 - r0.null_100).median():.2f}",
             int(((r0.stab_100 - r0.null_100) > 0).sum()), q(r0.r2_cat), q(r0.r2_cnn), q(A.cross_first2)]]
    for p, lab in [("snv", "SNV"), ("sg1", "SG first derivative")]:
        d = pre[p]; g = d.stab_100 - d.null_100
        rows.append([lab, q(d.raw_stability), q(d.stab_100), q(d.null_100), f"{g.median():.2f}", int((g > 0).sum()),
                     q(d.r2_cat), q(d.r2_cnn), q(Ap[p].cross_first2)])
    pd.DataFrame(rows, columns=["Pre-treatment", "band S", "S 100", "S random 100", "gain 100", "tasks gain>0",
                                "R2 CatBoost", "R2 1D-CNN", "A"]).to_csv(f"{OUT}/tableS4_pretreatments.csv", index=False)
    tj[["dataset", "target", "n_samples", "n_regions", "r2_tabpfn", "agree_cat_cnn", "agree_cat_tabpfn",
        "agree_cnn_tabpfn", "ceiling_cat_reduced", "ceiling_cnn_reduced"]].to_csv(f"{OUT}/tableS5_tabpfn.csv", index=False)
    s6 = T.merge(sdT.add_suffix("_sd").reset_index(), on=["dataset", "target"]) \
          .merge(acc[["dataset", "target", "r2_tabpfn"]], on=["dataset", "target"]) \
          .merge(A[["dataset", "target", "cross", "cat_seed", "cnn_seed"]], on=["dataset", "target"])
    e = PA[PA.source == "LimeSoDa"].pivot_table(index=["dataset", "target"], columns="model", values="E").reset_index()
    s6 = s6.merge(e.rename(columns={"target": "prop"}), on=["dataset", "prop"])
    s6[["dataset", "prop", "n_samples", "n_features", "r2_cat", "r2_cat_sd", "r2_cnn", "r2_cnn_sd", "r2_tabpfn",
        "raw_stability", "stab_100", "gain_100", "cross", "cat_seed", "cnn_seed", "CatBoost", "1D-CNN"]] \
        .sort_values(["dataset", "prop"]).to_csv(f"{OUT}/tableS6_per_task.csv", index=False)


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    txt = buf.getvalue()
    open(os.path.join(D.RES, "revision_statistics.txt"), "w", encoding="utf-8").write(txt)
    sys.stdout.write(txt)
