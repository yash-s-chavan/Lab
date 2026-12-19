"""python -m ml <command>   (run from the project folder)

    make-data [--dataset parabolic|graphene]   synthetic dataset -> data/ml/<dataset>.npz
    train    [--run NAME] [--epochs N] [--mode supervised|physics] [--smoke] [--w TERM=VALUE ...]
    evaluate [--run NAME]
    all      [--run NAME] [--epochs N] [--mode ...] [--smoke]

--smoke trains for 2 epochs on 64 samples: a 1-minute check that everything runs.
--w overrides one loss weight (repeatable), e.g.
    python -m ml train --mode physics --run circles_physics_sparse --w sparsity=1e-2 --w peak=1e-3
--dataset picks the synthetic set for make-data/train/all (default: ml.dataset in config.yaml);
evaluate always uses the dataset the run was trained on.
"""
import argparse

from qpipe import load_config


def parse_weights(items):
    """["sparsity=1e-2", "peak=1e-3"] -> {"sparsity": 0.01, "peak": 0.001}"""
    weights = {}
    for item in items:
        term, _, value = item.partition("=")
        weights[term.strip()] = float(value)
    return weights


def main():
    p = argparse.ArgumentParser(prog="ml")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    md = sub.add_parser("make-data")
    md.add_argument("--dataset", choices=["parabolic", "graphene"])
    for name in ("train", "all"):
        s = sub.add_parser(name)
        s.add_argument("--dataset", choices=["parabolic", "graphene"])
        s.add_argument("--run")
        s.add_argument("--epochs", type=int)
        s.add_argument("--mode", choices=["supervised", "physics"])
        s.add_argument("--smoke", action="store_true", help="2 epochs on 64 samples")
        s.add_argument("--w", action="append", default=[], metavar="TERM=VALUE",
                       help="override a loss weight (bce, dice, physics, sparsity, peak, tv, support, symmetry)")
    e = sub.add_parser("evaluate")
    e.add_argument("--run")
    pr = sub.add_parser("probe")
    pr.add_argument("--run", required=True)
    pr.add_argument("--term", default="tv")
    sw = sub.add_parser("sweep")
    sw.add_argument("--term", default="tv")
    sw.add_argument("--values", nargs="+", type=float, required=True)
    sw.add_argument("--base-w", nargs="*", default=[], metavar="TERM=VALUE")
    sw.add_argument("--base-run", default="circles_physics_sparse_sym_weak")
    sw.add_argument("--prefix", default="circles")
    sw.add_argument("--epochs", type=int)
    sw.add_argument("--smoke", action="store_true", help="2 epochs on 64 samples per value")
    args = p.parse_args()
    cfg = load_config(args.config)

    if args.cmd == "probe":
        from .probe import probe
        probe(cfg, run=args.run, term=args.term)
        return
    if args.cmd == "sweep":
        from .sweep import sweep
        sweep(cfg, args.term, args.values, parse_weights(args.base_w), base_run=args.base_run,
              prefix=args.prefix, epochs=args.epochs, smoke=args.smoke)
        return
    if getattr(args, "dataset", None):
        cfg["ml"]["dataset"] = args.dataset

    if args.cmd == "make-data":
        from .data import make_dataset
        make_dataset(cfg)
        return

    if args.cmd in ("train", "all"):
        from .data import make_dataset, dataset_path
        from .train import train
        if args.cmd == "all":
            make_dataset(cfg)
        run = args.run or ("smoke_test" if args.smoke else None)
        epochs = 2 if args.smoke else args.epochs
        weights = parse_weights(args.w)
        rd = train(cfg, run=run, epochs=epochs, mode=args.mode, limit=64 if args.smoke else None,
                   weights=weights)
        if args.cmd == "all" or args.smoke:
            from .evaluate import evaluate
            evaluate(cfg, run=rd.name)
        return

    if args.cmd == "evaluate":
        from .evaluate import evaluate
        evaluate(cfg, run=args.run)


if __name__ == "__main__":
    main()
