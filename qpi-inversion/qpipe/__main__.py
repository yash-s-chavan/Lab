"""Command-line entry point:  python -m qpipe <command>

    python -m qpipe info                      materials + resolved config
    python -m qpipe run Graphene              one material -> data/Graphene.npz + GIF
    python -m qpipe run Graphene GaAs         several
    python -m qpipe run all                   everything in config.yaml `run:`
    python -m qpipe run all --no-plots        skip animations
    python -m qpipe --config other.yaml run all
"""
import argparse

from .config import load_config, material_config
from .materials import summary, material_names


def cmd_info(args):
    summary()
    cfg = load_config(args.config)
    print(f"\nconfig: {cfg['_source']}")
    for name in cfg["run"]:
        mc = material_config(cfg, name)
        g, s, e = mc["grid"], mc["slicing"], mc["energies"]
        print(f"  {name:16s} grid {g['n']}x{g['n']}, k_half {g['k_half']}  |  "
              f"{s['shape']} width {s['width']} eV  |  {len(e)} energies "
              f"{e[0]:+.3f}..{e[-1]:+.3f} eV")


def cmd_run(args):
    from .pipeline import run
    cfg = load_config(args.config)
    names = cfg["run"] if args.materials == ["all"] else args.materials
    bad = [n for n in names if n not in material_names()]
    if bad:
        raise SystemExit(f"unknown material(s): {bad}. Registered: {material_names()}")
    run(cfg, names, plots=not args.no_plots)


def main():
    p = argparse.ArgumentParser(prog="qpipe")
    p.add_argument("--config", default=None, help="path to config.yaml (default: project root)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="list materials and resolved config").set_defaults(fn=cmd_info)
    r = sub.add_parser("run", help="band -> slices -> QPI for one or more materials")
    r.add_argument("materials", nargs="+", help="material names, or 'all'")
    r.add_argument("--no-plots", action="store_true", help="skip animations")
    r.set_defaults(fn=cmd_run)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
