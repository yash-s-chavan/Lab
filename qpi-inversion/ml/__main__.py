"""python -m ml <command>   (run from the project folder)

    make-data                       synthetic dataset -> data/ml/<dataset>.npz
    train    [--run NAME] [--epochs N] [--mode supervised|physics] [--smoke]
    evaluate [--run NAME]
    all      [--run NAME] [--epochs N] [--mode ...] [--smoke]

--smoke trains for 2 epochs on 64 samples: a 1-minute check that everything runs.
"""
import argparse

from qpipe import load_config


def main():
    p = argparse.ArgumentParser(prog="ml")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make-data")
    for name in ("train", "all"):
        s = sub.add_parser(name)
        s.add_argument("--run")
        s.add_argument("--epochs", type=int)
        s.add_argument("--mode", choices=["supervised", "physics"])
        s.add_argument("--smoke", action="store_true", help="2 epochs on 64 samples")
    e = sub.add_parser("evaluate")
    e.add_argument("--run")
    args = p.parse_args()
    cfg = load_config(args.config)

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
        rd = train(cfg, run=run, epochs=epochs, mode=args.mode, limit=64 if args.smoke else None)
        if args.cmd == "all" or args.smoke:
            from .evaluate import evaluate
            evaluate(cfg, run=rd.name)
        return

    if args.cmd == "evaluate":
        from .evaluate import evaluate
        evaluate(cfg, run=args.run)


if __name__ == "__main__":
    main()
