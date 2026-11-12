"""Command-line entry point:  python -m qpipe <command>

Commands so far:
    info      list registered materials and the resolved config for the `run` list
(`run` comes in the next step, once slicing and QPI are ported.)
"""
import argparse

from .config import load_config, material_config
from .materials import summary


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


def main():
    p = argparse.ArgumentParser(prog="qpipe")
    p.add_argument("--config", default=None, help="path to config.yaml (default: project root)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="list materials and resolved config").set_defaults(fn=cmd_info)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
