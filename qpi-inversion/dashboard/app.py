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


@st.cache_data(show_spinner="building Cu(111) data...")
def get_cu111():
    return L.load_cu111()


def results(run):
    return get_results(run, (L.RUNS / run / "results.npz").stat().st_mtime)


def pct(v):
    return f"{100 * v:+.2f} %"


def sample_slider(label, n, key, default=1):
    """Slider over 1..n. The key must be unique per run/set/order, so a remembered
    position can never be outside the current range."""
    if n <= 1:
        return 1
    return st.slider(label, 1, n, min(max(default, 1), n), key=key)


def set_label(s):
    return L.SPLIT_LABELS.get(s, s)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("QPI inversion")
runs = L.list_runs()
if not runs:
    st.sidebar.warning("No evaluated runs.")
    st.info("No results yet. Run `python -m ml all`, or `python -m dashboard.demo_run` for fake preview data.")
    st.stop()

run = st.sidebar.selectbox("Run", runs)
r = results(run)
cfg = r["config"]
rng = L.train_range(r)
st.sidebar.markdown(
    f"**Mode:** {cfg.get('train', {}).get('mode', '?')}  \n"
    f"**Epochs:** {len(r['history'])}  \n"
    f"**Training samples:** {cfg.get('n_train', '?')}  \n"
    + (f"**Trained k$_F$:** {rng[0]:.3f} – {rng[1]:.3f} 1/Å" if rng else ""))
if r["is_demo"]:
    st.sidebar.error("DEMO run (fake predictions)")
    st.error("DEMO run: fake predictions, not results.")

eval_sets = [s for s in r["split_names"] if s != "train"]
tabs = st.tabs(["Overview", "Explorer", "Compare", "Data", "Cu(111) forward model", "Training"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    cols = st.columns(len(eval_sets))
    for col, s in zip(cols, eval_sets):
        m = L.split_mask(r, s)
        med = 100 * np.median(np.abs(r["m_radius_err"][m]))
        floor = (f"limit {100 * np.median(np.abs(r['m_radius_err_floor'][m])):.2f} %"
                 if "m_radius_err_floor" in r else None)
        col.metric(set_label(s), f"{med:.2f} %", delta=floor, delta_color="off",
                   help="median radius error | measurement limit (same ruler on the true slice)")
    shown = st.multiselect("Sets", eval_sets, default=eval_sets, format_func=set_label)
    if shown:
        show(F.accuracy_figure(r, shown))
    st.dataframe(L.summary_table(r), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ explorer
with tabs[1]:
    c1, c2 = st.columns(2)
    split = c1.selectbox("Set", r["split_names"], index=r["split_names"].index("test"),
                         format_func=set_label)
    sort = c2.selectbox("Order by", ["k_F", "worst radius error", "worst contour overlap"])
    order = L.sample_order(r, split, sort)
    if not len(order):
        st.info("No samples in this set.")
    else:
        rank = sample_slider(f"Sample (of {len(order)})", len(order), key=f"ex_{run}_{split}_{sort}")
        i = int(order[rank - 1])
        show(F.inspector_row(r, i))
        m = st.columns(5)
        m[0].metric("true k$_F$ (1/Å)", f"{r['kF'][i]:.4f}")
        m[1].metric("predicted k$_F$ (1/Å)", f"{r['m_radius_pred'][i]:.4f}")
        m[2].metric("radius error", pct(r["m_radius_err"][i]),
                    delta=(f"limit {pct(r['m_radius_err_floor'][i])}"
                           if "m_radius_err_floor" in r else None), delta_color="off")
        m[3].metric("contour overlap (IoU)", f"{r['m_iou'][i]:.3f}")
        m[4].metric("QPI consistency", f"{r['m_consistency'][i]:.1e}",
                    delta=f"true slice {r['m_consistency_floor'][i]:.1e}", delta_color="off")
        st.caption(f"E = {r['E'][i]:+.3f} eV · m* = {r['m_eff'][i]:.3f} mₑ · "
                   f"E₀ = {r['E0'][i]:+.3f} eV · η = {r['eta'][i]:.3f} eV")
        show(F.profile_figure(r, i))

# ------------------------------------------------------------------ compare
with tabs[2]:
    if len(runs) < 2:
        st.info("Needs two evaluated runs.")
    else:
        c1, c2, c3 = st.columns(3)
        ra_name = c1.selectbox("Run A", runs, index=runs.index(run))
        rb_name = c2.selectbox("Run B", [x for x in runs if x != ra_name])
        ra, rb = results(ra_name), results(rb_name)
        csplit = c3.selectbox("Set", ra["split_names"], index=ra["split_names"].index("test"),
                              format_func=set_label, key="cmp_split")
        ia, ib = L.common_indices(ra, rb, csplit)
        if not len(ia):
            st.warning("No shared samples in this set.")
        else:
            k = sample_slider(f"Sample (of {len(ia)}, ordered by k$_F$)", len(ia),
                              key=f"cmp_{ra_name}_{rb_name}_{csplit}", default=len(ia) // 2)
            a, b = int(ia[k - 1]), int(ib[k - 1])
            show(F.compare_rows(ra, a, rb, b))
            st.dataframe([
                {"run": x["run"], "true k_F": f"{x['kF'][j]:.4f}",
                 "predicted k_F": f"{x['m_radius_pred'][j]:.4f}",
                 "radius error": pct(x["m_radius_err"][j]), "IoU": f"{x['m_iou'][j]:.3f}",
                 "QPI consistency": f"{x['m_consistency'][j]:.1e}"}
                for x, j in ((ra, a), (rb, b))], hide_index=True, use_container_width=True)
            show(F.compare_error_curves(ra, rb, [s for s in ra["split_names"] if s != "train"]))

# ------------------------------------------------------------------ data
with tabs[3]:
    show(F.kf_histogram(r))
    picks = []
    for s in ("ood_small", "test", "cu111", "ood_large"):
        if L.split_mask(r, s).any():
            o = L.sample_order(r, s, "k_F")
            picks.append(o[len(o) // 2])
    show(F.example_pairs(r, picks))

# ------------------------------------------------------------------ forward model
with tabs[4]:
    cu = get_cu111()
    E = st.select_slider("Energy (eV)", options=[round(float(e), 3) for e in cu.energies],
                         value=round(float(cu.energies[np.argmin(np.abs(cu.energies))]), 3))
    show(F.problem_figure(cu, E))

# ------------------------------------------------------------------ training
with tabs[5]:
    show(F.training_curves(r["history"]))
    st.json(cfg, expanded=False)