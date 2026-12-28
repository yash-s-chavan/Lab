"""python -m ml <command>   (run from the project folder)

    make-data [--dataset parabolic|graphene]   synthetic dataset -> data/ml/<dataset>.npz
    train    [--run NAME] [--epochs N] [--mode supervised|physics] [--smoke] [--w TERM=VALUE ...]
    evaluate [--run NAME]
    apply    --run NAME --material MAT [--name OUT] [--label TITLE] [--k-half K] [--eta W]   unseen material -> runs/NAME_on_MAT(_hio)
    refine   --run NAME [--splits test ...] [--iters N] [--beta B]   HIO cleanup -> runs/NAME_hio
    all      [--run NAME] [--epochs N] [--mode ...] [--smoke]

--smoke trains for 2 epochs on 64 samples: a 1-minute check that everything runs.
--w overrides one loss weight (repeatable), e.g. --w physics=0.5 (terms: bce, dice, physics)
--dataset picks the synthetic set for make-data/train/all (default: ml.dataset in config.yaml);
evaluate always uses the dataset the run was trained on; a mixed run is evaluated on each
set's own splits, saved as runs/<run>_on_parabolic and runs/<run>_on_graphene.
"""
import argparse

from qpipe import load_config


def parse_weights(items):
    """["bce=1", "physics=0.5"] -> {"bce": 1.0, "physics": 0.5}"""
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
    md.add_argument("--dataset", choices=["parabolic", "graphene", "bands", "mixed"])
    for name in ("train", "all"):
        s = sub.add_parser(name)
        s.add_argument("--dataset", choices=["parabolic", "graphene", "bands", "mixed"])
        s.add_argument("--run")
        s.add_argument("--epochs", type=int)
        s.add_argument("--mode", choices=["supervised", "physics"])
        s.add_argument("--smoke", action="store_true", help="2 epochs on 64 samples")
        s.add_argument("--w", action="append", default=[], metavar="TERM=VALUE",
                       help="override a loss weight (bce, dice, physics)")
    e = sub.add_parser("evaluate")
    e.add_argument("--run")
    ap = sub.add_parser("apply", help="run a trained model on a material it never saw")
    ap.add_argument("--run", required=True)
    ap.add_argument("--material", required=True)
    ap.add_argument("--k-half", type=float, help="slice window, native unit (default per lattice)")
    ap.add_argument("--name", help="output run name (default RUN_on_MATERIAL), e.g. TEST_...")
    ap.add_argument("--label", help='dashboard title, e.g. "TEST · Graphene" (folder unchanged)')
    ap.add_argument("--eta", type=float, help="Lorentzian width, eV (default: ~2 px lines)")
    rf = sub.add_parser("refine", help="Fienup HIO on a run's saved predictions")
    rf.add_argument("--run", required=True, help="an evaluated run, e.g. mixed_physics_sym_on_graphene")
    rf.add_argument("--splits", nargs="+", default=["test"])
    rf.add_argument("--iters", type=int)
    rf.add_argument("--beta", type=float)
    args = p.parse_args()
    cfg = load_config(args.config)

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
        return

    if args.cmd == "apply":
        from .apply import apply, ETA
        apply(cfg, run=args.run, material=args.material, k_half=args.k_half,
              eta=args.eta if args.eta is not None else ETA,    # None = auto per energy
              name=args.name, label=args.label)
        return

    if args.cmd == "refine":
        from .refine import refine, ITERS, BETA
        refine(cfg, run=args.run, splits=args.splits, iters=args.iters or ITERS,
               beta=args.beta if args.beta is not None else BETA)


if __name__ == "__main__":
    main()
