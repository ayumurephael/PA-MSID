import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate PA-MSID checkpoints on the released benchmark series")
    cmds = parser.add_subparsers(dest="action", required=True)
    prep = cmds.add_parser("prepare", help="Download and verify public benchmark assets")
    prep.add_argument("--data", required=True, type=Path)
    prep.add_argument("--assets", nargs="+", choices=["tsad","metrics","chamber","msds","msds-services","author"],
                      default=["tsad","msds"])
    for name in ("timercd","tsb","rca"):
        cmd = cmds.add_parser(name)
        cmd.add_argument("--checkpoint", type=Path, help="PA-MSID checkpoint with model_config and model weights")
        cmd.add_argument("--predictor",choices=["pa-msid","shifted","severity"] if name=="rca" else ["pa-msid","shifted","severity","author"],
                         default="pa-msid", help="Use pa-msid for the trained checkpoint; shifted is the platform's historical dispatch alias.")
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--device", default="cuda")
        if name == "rca":
            cmd.add_argument("--ledger", type=Path, required=True)
            cmd.add_argument("--threshold", type=float, help="Locked source calibration threshold for alarm-conditioned evaluation")
        else:
            cmd.add_argument("--width", type=int)
            cmd.add_argument("--stride", type=int, default=None)
            cmd.add_argument("--author-query-rows",type=int,default=128,
                             help="Maximum exact query rows per tile on large multivariate original-model inputs")
            cmd.add_argument("--split", choices=["U","M","both"], default="both")
            if name == "timercd":
                cmd.add_argument("--metric-engine",choices=["fast","default"],default="fast",
                                 help="Published integration implements both threshold grids; fast is its CLI default")
    industrial = cmds.add_parser("industrial", help="Ingest a release-specific SWaT/WADI or MSDS entity spec")
    industrial.add_argument("--spec", type=Path, required=True)
    industrial.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    if getattr(args,"predictor",None) in {"pa-msid","shifted"} and args.checkpoint is None:
        parser.error("the PA-MSID predictor requires --checkpoint")
    if args.action == "prepare":
        from .assets import prepare
        prepare(args.data, args.assets)
    elif args.action == "industrial":
        from .adapters import industrial_import
        industrial_import(args.spec, args.data)
    elif args.action == "rca":
        from .rca import run
        run(args)
    else:
        from .tsad import run
        run(args)


if __name__ == "__main__":
    main()
