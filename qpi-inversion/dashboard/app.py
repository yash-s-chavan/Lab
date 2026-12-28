
"""QPI inversion dashboard.   streamlit run dashboard/app.py   (from the project folder)

Layout only: every figure comes from dashboard/figures.py, every file from loaders.py.
"""
import sys
import threading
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


@st.cache_resource
def _figure_lock():
    return threading.Lock()


def show(make_figure, *args, **kwargs):
    """Build and draw one figure at a time. matplotlib's maths-label parser (k$_F$) is not
    thread-safe, and Streamlit reruns overlap when you click quickly (ParseException)."""
    with _figure_lock():
        fig = make_figure(*args, **kwargs)
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)


@st.cache_data(show_spinner="loading run...")
def get_results(run, mtime):            # mtime: reload automatically after a re-run
    return L.load_results(run)


@st.cache_data(show_spinner="loading pipeline data...", max_entries=3)
def get_dataset(name, mtime):
    from qpipe import load_dataset
    return load_dataset(L.DATA / f"{name}.npz")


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


def render_animations():
    """Pipeline animations: step through energies with a slider, or play the GIF / MP4."""
    from qpipe.viz import plot_frame
    names = L.list_pipeline_datasets()
    if not names:
        st.info("No pipeline data yet. Run `python -m qpipe run all`.")
        return
    c1, c2 = st.columns([1, 3])
    name = c1.selectbox("Material", names, key="anim_material")
    ds = get_dataset(name, (L.DATA / f"{name}.npz").stat().st_mtime)
    v = L.viz_settings(name)
    energies = [round(float(e), 4) for e in ds.energies]
    E = c2.select_slider("Energy (eV)", options=energies, value=energies[len(energies) // 2],
                         key=f"anim_E_{name}")        # per-material key: value always valid
    show(plot_frame, ds, energy=E, k_view=v.get("k_view"), same_scale=v.get("same_scale", True))
    st.caption(f"frame {energies.index(E) + 1} of {len(energies)} · {ds.lineshape}, "
               f"width {ds.width} eV")

    mp4, gif = L.animation_files(name)
    if not (mp4 or gif):
        st.info(f"No animation file yet. Run `python -m qpipe run {name}`.")
        return
    st.subheader("Full sweep")
    available = [(lab, p) for lab, p in (("MP4", mp4), ("GIF", gif)) if p]
    for t, (lab, p) in zip(st.tabs([lab for lab, _ in available]), available):
        with t:
            if lab == "MP4":
                st.video(str(p))
            else:
                st.image(str(p))
            st.caption(p.name)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("QPI inversion")
if L.SNAPSHOT:
    info = L.snapshot_info()
    st.sidebar.caption(f"Snapshot exported {info.get('exported', '?')}; "
                       f"up to {info.get('per_split', '?')} samples per split.")
runs = L.list_runs()
if not runs:                              # no ML runs yet: the animations still work
    st.sidebar.warning("No evaluated runs.")
    st.info("No ML results yet. Run `python -m ml all`, or `python -m dashboard.demo_run` for "
            "fake preview data. Pipeline animations are below.")
    render_animations()
    st.stop()

run = st.sidebar.selectbox("Run", runs, format_func=L.run_label)
r = results(run)
cfg = r["config"]
rng = L.train_range(r)
circles = L.is_circles(r)          # False for graphene etc.: radius metrics are circle-only
st.sidebar.markdown(
    f"**Mode:** {cfg.get('train', {}).get('mode', '?')}  \n"
    f"**Epochs:** {len(r['history'])}  \n"
    f"**Training samples:** {cfg.get('n_train', '?')}  \n"
    f"**Losses:** {', '.join(f'{k} {v:g}' for k, v in cfg.get('loss_weights', {}).items() if v)}  \n"
    f"**Dataset:** {L.dataset_name(r)}  \n"
    + (f"**Trained k$_F$:** {rng[0]:.3f} – {rng[1]:.3f} 1/Å" if rng else ""))
if r["is_demo"]:
    st.sidebar.error("DEMO run (fake predictions)")
    st.error("DEMO run: fake predictions, not results.")

eval_sets = [s for s in r["split_names"] if s != "train"]
tabs = st.tabs(["Overview", "Explorer", "Compare", "Data", "Animations", "Training"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    cols = st.columns(len(eval_sets))
    for col, s in zip(cols, eval_sets):
        m = L.split_mask(r, s)
        if not circles:
            col.metric(set_label(s), f"{np.median(r['m_iou_aligned'][m]):.3f}",
                       delta=f"drift {np.median(r['m_drift_px'][m]):.1f} px", delta_color="off",
                       help="median overlap (IoU) after undoing the drift | median drift")
            continue
        med = 100 * np.median(np.abs(r["m_radius_err"][m]))
        floor = (f"limit {100 * np.median(np.abs(r['m_radius_err_floor'][m])):.2f} %"
                 if "m_radius_err_floor" in r else None)
        col.metric(set_label(s), f"{med:.2f} %", delta=floor, delta_color="off",
                   help="median radius error | measurement limit (same ruler on the true slice)")
    shown = st.multiselect("Sets", eval_sets, default=eval_sets, format_func=set_label) if circles else []
    if shown:
        show(F.accuracy_figure, r, shown)
    st.dataframe(L.summary_table(r), hide_index=True, width="stretch")

# ------------------------------------------------------------------ explorer
with tabs[1]:
    c1, c2 = st.columns(2)
    split = c1.selectbox("Set", r["split_names"], index=L.default_split(r),
                         format_func=set_label)
    sort = c2.selectbox("Order by", ["k_F", "worst radius error", "worst contour overlap", "most drift"]
                        if circles else ["energy", "worst contour overlap", "most drift"])
    order = L.sample_order(r, split, sort)
    if not len(order):
        st.info("No samples in this set.")
    else:
        rank = sample_slider(f"Sample (of {len(order)})", len(order), key=f"ex_{run}_{split}_{sort}")
        i = int(order[rank - 1])
        show(F.inspector_row, r, i)
        if circles:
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
            show(F.profile_figure, r, i)
        else:
            m = st.columns(4)
            m[0].metric("overlap (IoU)", f"{r['m_iou'][i]:.3f}")
            m[1].metric("drift", f"{r['m_drift_px'][i]:.1f} px")
            m[2].metric("IoU, drift undone", f"{r['m_iou_aligned'][i]:.3f}")
            m[3].metric("QPI consistency", f"{r['m_consistency'][i]:.1e}",
                        delta=f"true slice {r['m_consistency_floor'][i]:.1e}", delta_color="off")
            st.caption(f"E = {r['E'][i]:.3f} eV · t = {r['t'][i]:.3f} eV · η = {r['eta'][i]:.3f} eV")

# ------------------------------------------------------------------ compare
with tabs[2]:
    if len(runs) < 2:
        st.info("Needs two evaluated runs.")
    else:
        c1, c2, c3 = st.columns(3)
        ra_name = c1.selectbox("Run A", runs, index=runs.index(run), format_func=L.run_label)
        ra = results(ra_name)
        same = [x for x in runs if x != ra_name and L.dataset_name(results(x)) == L.dataset_name(ra)]
        rb_name = c2.selectbox("Run B", same, help="only runs trained on the same dataset",
                               format_func=L.run_label)
    if len(runs) >= 2 and not same:
        st.info(f"No other run on the {L.dataset_name(ra)} dataset.")
    elif len(runs) >= 2:
        rb = results(rb_name)
        csplit = c3.selectbox("Set", ra["split_names"], index=L.default_split(ra),
                              format_func=set_label, key="cmp_split")
        ia, ib = L.common_indices(ra, rb, csplit)
        if not len(ia):
            st.warning("No shared samples in this set.")
        else:
            k = sample_slider(f"Sample (of {len(ia)}, ordered by {'k$_F$' if L.is_circles(ra) else 'energy'})", len(ia),
                              key=f"cmp_{ra_name}_{rb_name}_{csplit}", default=len(ia) // 2)
            a, b = int(ia[k - 1]), int(ib[k - 1])
            show(F.compare_rows, ra, a, rb, b)
            if L.is_circles(ra):
                st.dataframe([
                    {"run": x["run"], "true k_F": f"{x['kF'][j]:.4f}",
                     "predicted k_F": f"{x['m_radius_pred'][j]:.4f}",
                     "radius error": pct(x["m_radius_err"][j]), "IoU": f"{x['m_iou'][j]:.3f}",
                     "QPI consistency": f"{x['m_consistency'][j]:.1e}"}
                    for x, j in ((ra, a), (rb, b))], hide_index=True, width="stretch")
                show(F.compare_error_curves, ra, rb, [s for s in ra["split_names"] if s != "train"])
            else:
                st.dataframe([
                    {"run": x["run"], "E (eV)": f"{x['E'][j]:.3f}", "IoU": f"{x['m_iou'][j]:.3f}",
                     "drift": f"{x['m_drift_px'][j]:.1f} px",
                     "IoU, drift undone": f"{x['m_iou_aligned'][j]:.3f}",
                     "QPI consistency": f"{x['m_consistency'][j]:.1e}"}
                    for x, j in ((ra, a), (rb, b))], hide_index=True, width="stretch")

# ------------------------------------------------------------------ data
with tabs[3]:
    show(F.kf_histogram, r)
    picks = []
    for s in ("ood_small", "test", "cu111", "ood_large", "sweep"):
        if L.split_mask(r, s).any():
            o = L.sample_order(r, s, "size")
            picks.append(o[len(o) // 2])
    show(F.example_pairs, r, picks)

# ------------------------------------------------------------------ animations
with tabs[4]:
    render_animations()

# ------------------------------------------------------------------ training
with tabs[5]:
    show(F.training_curves, r["history"])
    st.json(cfg, expanded=False)
