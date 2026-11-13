"""QPI inversion dashboard.   streamlit run dashboard/app.py   (from the project folder)

Layout only: every figure comes from dashboard/figures.py, every file from loaders.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root, for `ml`

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from dashboard import loaders as L
from dashboard import figures as F

st.set_page_config(page_title="QPI Inversion", layout="wide")


def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


@st.cache_data(show_spinner="loading run...")
def get_results(run, mtime):            # mtime: reload automatically after a re-run
    return L.load_results(run)


@st.cache_data(show_spinner="building Cu(111) example...")
def get_cu111():
    return L.load_cu111()


def results(run):
    return get_results(run, (L.RUNS / run / "results.npz").stat().st_mtime)


def pct(v):
    return f"{100 * v:+.2f} %"


# ------------------------------------------------------------------ sidebar
st.sidebar.title("QPI inversion")
st.sidebar.caption("Recovering a constant-energy slice from its QPI map. "
                   "Stage 1: parabolic band (Cu(111)-like circles).")
runs = L.list_runs()
if not runs:
    st.sidebar.warning("No evaluated runs yet.")
    st.info("**No results to show yet.** From the project folder run\n\n"
            "`python -m ml all`  (train + evaluate), or `python -m dashboard.demo_run` "
            "for fake preview data.")
    st.stop()

run = st.sidebar.selectbox("Model run", runs)
r = results(run)
cfg = r["config"]
if r["is_demo"]:
    st.sidebar.error("DEMO run: fake predictions for previewing the dashboard. Not results.")
st.sidebar.markdown(
    f"**Training mode:** {cfg.get('train', {}).get('mode', '?')}  \n"
    f"**Epochs:** {len(r['history'])}  \n"
    f"**Training samples:** {cfg.get('n_train', '?')}")
rng = L.train_range(r)
if rng:
    st.sidebar.markdown(f"**Trained on circle radii:** k$_F$ = {rng[0]:.3f} – {rng[1]:.3f} 1/Å")

if r["is_demo"]:
    st.error("You are looking at a DEMO run with fake predictions. Pick a real run in the sidebar.")

tabs = st.tabs(["1 · The problem", "2 · The data", "3 · Accuracy vs circle size",
                "4 · Explorer", "5 · Compare runs"])

# ------------------------------------------------------------------ 1. the problem
with tabs[0]:
    st.header("From a slice to a QPI map, and back")
    st.markdown(
        "An STM measures **QPI maps**: the Fourier transform of electron standing waves. "
        "Each map is the autocorrelation of the material's **constant-energy slice** "
        "(every pair of points on the contour adds weight at the vector between them). "
        "Going forward is exact. Going **backwards** is the hard part: the QPI keeps the "
        "sizes in the slice but loses where things sit (the *phase problem*). "
        "This dashboard tests whether a neural network can do the backwards step.")
    cu = get_cu111()
    E = st.select_slider("Energy (eV), Cu(111) surface state",
                         options=[round(float(e), 3) for e in cu.energies], value=0.0)
    show(F.problem_figure(cu, E))
    st.caption("Dashed cyan: the analytic circle k$_F$ in the slice and the ring at 2k$_F$ in "
               "the QPI map. The QPI ring is always twice the slice's radius.")

# ------------------------------------------------------------------ 2. the data
with tabs[1]:
    st.header("What the model learned from")
    st.markdown(
        "Synthetic parabolic bands with random effective mass, band bottom and line width. "
        "The model only ever trained on circles inside the **shaded range**. The orange and "
        "red sets are deliberately outside it, to test whether it learned the physics or "
        "just memorised sizes. The green set uses the real Cu(111) parameters.")
    show(F.kf_histogram(r))
    picks = []
    for s, q in (("ood_small", 0.5), ("test", 0.5), ("cu111", 0.5), ("ood_large", 0.5)):
        if L.split_mask(r, s).any():
            o = L.sample_order(r, s, "k_F")
            picks.append(o[int(q * (len(o) - 1))])
    st.subheader("Example input / answer pairs")
    show(F.example_pairs(r, picks))

# ------------------------------------------------------------------ 3. accuracy
with tabs[2]:
    st.header("How accurate is the recovered circle size?")
    cols = st.columns(4)
    for col, s in zip(cols, ("test", "cu111", "ood_small", "ood_large")):
        m = L.split_mask(r, s)
        if m.any():
            col.metric(L.SPLIT_LABELS[s], f"{100 * np.median(np.abs(r['m_radius_err'][m])):.2f} %",
                       help="median |predicted k_F − true k_F| / true k_F")
    st.caption("Median radius error per set. Smaller is better. Compare with the "
               "'measurement limit' column below: the same ruler applied to the TRUE slice. "
               "A model error close to that limit means the model is as accurate as the "
               "image resolution allows.")
    shown = st.multiselect("Sets to plot", [s for s in r["split_names"] if s != "train"],
                           default=[s for s in r["split_names"] if s != "train"],
                           format_func=lambda s: L.SPLIT_LABELS.get(s, s))
    if shown:
        show(F.accuracy_figure(r, shown))
    st.subheader("Summary by set")
    st.dataframe(L.summary_table(r), hide_index=True, use_container_width=True)
    st.caption("Contour overlap (IoU): how much of the predicted bright ring lands on the true "
               "ring, from 0 (none) to 1 (perfect). It is strict for thin rings: a 2% size "
               "error on a sharp circle can already miss most pixels.")

# ------------------------------------------------------------------ 4. explorer
with tabs[3]:
    st.header("Inspect any sample")
    c1, c2 = st.columns(2)
    split = c1.selectbox("Set", r["split_names"], index=r["split_names"].index("test"),
                         format_func=lambda s: L.SPLIT_LABELS.get(s, s))
    sort = c2.selectbox("Order by", ["k_F", "worst radius error", "worst contour overlap"])
    order = L.sample_order(r, split, sort)
    rank = st.slider("Sample", 1, len(order), 1, help="position in the chosen order") if len(order) > 1 else 1
    i = int(order[rank - 1])

    show(F.inspector_row(r, i))
    m = st.columns(5)
    m[0].metric("true k$_F$", f"{r['kF'][i]:.4f} 1/Å")
    m[1].metric("predicted k$_F$", f"{r['m_radius_pred'][i]:.4f} 1/Å")
    floor_txt = (f"Measuring the TRUE slice with the same ruler gives {pct(r['m_radius_err_floor'][i])}: "
                 "that is the best this pixel grid allows." if "m_radius_err_floor" in r else None)
    m[2].metric("radius error", pct(r["m_radius_err"][i]), help=floor_txt)
    m[3].metric("contour overlap", f"{r['m_iou'][i]:.3f}")
    m[4].metric("QPI consistency", f"{r['m_consistency'][i]:.1e}",
                help=f"MSE between the prediction's own QPI and the input. "
                     f"The true slice scores {r['m_consistency_floor'][i]:.1e} (grid limit).")
    st.caption(f"Physical parameters: E = {r['E'][i]:+.3f} eV, m* = {r['m_eff'][i]:.3f} m$_e$, "
               f"band bottom E$_0$ = {r['E0'][i]:+.3f} eV, line width η = {r['eta'][i]:.3f} eV. "
               f"Dashed cyan: true 2k$_F$ on the input, true k$_F$ on the prediction.")
    show(F.profile_figure(r, i))

# ------------------------------------------------------------------ 5. compare
with tabs[4]:
    st.header("Two runs on the same samples")
    if len(runs) < 2:
        st.info("Only one run so far. Train another (e.g. `python -m ml train --mode physics "
                "--run parabolic_physics`, then `python -m ml evaluate --run parabolic_physics`).")
    else:
        c1, c2, c3 = st.columns(3)
        ra_name = c1.selectbox("Run A", runs, index=runs.index(run))
        rb_name = c2.selectbox("Run B", [x for x in runs if x != ra_name])
        ra, rb = results(ra_name), results(rb_name)
        csplit = c3.selectbox("Set", ra["split_names"], index=ra["split_names"].index("test"),
                              format_func=lambda s: L.SPLIT_LABELS.get(s, s), key="cmp_split")
        ia, ib = L.common_indices(ra, rb, csplit)
        if not len(ia):
            st.warning("These runs share no samples in this set (were they made from different datasets?).")
        else:
            k = st.slider("Sample (ordered by k$_F$)", 1, len(ia), max(1, len(ia) // 2), key="cmp_k") \
                if len(ia) > 1 else 1
            a, b = int(ia[k - 1]), int(ib[k - 1])
            show(F.compare_rows(ra, a, rb, b))
            st.dataframe([
                {"run": x["run"], "predicted k_F (1/Å)": f"{x['m_radius_pred'][j]:.4f}",
                 "radius error": pct(x["m_radius_err"][j]), "contour overlap": f"{x['m_iou'][j]:.3f}",
                 "QPI consistency": f"{x['m_consistency'][j]:.1e}"}
                for x, j in ((ra, a), (rb, b))], hide_index=True, use_container_width=True)
            st.caption(f"True k$_F$ = {ra['kF'][a]:.4f} 1/Å. A run can have good QPI consistency "
                       "but poor overlap if it draws the right circle in the wrong place: the "
                       "QPI cannot tell the difference (the phase problem).")
            splits = [s for s in ra["split_names"] if s != "train"]
            show(F.compare_error_curves(ra, rb, splits))

# ------------------------------------------------------------------ model details
with st.expander("Model details (for the ML-curious)"):
    st.markdown("Training loss per epoch. Both curves should fall; validation flattening "
                "while training keeps falling means the model is starting to memorise.")
    show(F.training_curves(r["history"]))
    st.json(cfg, expanded=False)
