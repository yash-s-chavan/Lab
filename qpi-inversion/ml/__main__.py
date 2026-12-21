"""python -m ml <command>   (run from the project folder)

    make-data [--dataset parabolic|graphene]   synthetic dataset -> data/ml/<dataset>.npz
    train    [--run NAME] [--epochs N] [--mode supervised|physics] [--smoke] [--w TERM=VALUE ...]
    evaluate [--run NAME]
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
    md.add_argument("--dataset", choices=["parabolic", "graphene", "mixed"])
    for name in ("train", "all"):
        s = sub.add_parser(name)
        s.add_argument("--dataset", choices=["parabolic", "graphene", "mixed"])
        s.add_argument("--run")
        s.add_argument("--epochs", type=int)
        s.add_argument("--mode", choices=["supervised", "physics"])
        s.add_argument("--smoke", action="store_true", help="2 epochs on 64 samples")
        s.add_argument("--w", action="append", default=[], metavar="TERM=VALUE",
                       help="override a loss weight (bce, dice, physics)")
    e = sub.add_parser("evaluate")
    e.add_argument("--run")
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


if __name__ == "__main__":
    main()
