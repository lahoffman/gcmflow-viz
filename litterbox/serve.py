"""Serve the litterbox pages, separately from the working tool.

    python -m litterbox.serve --show              # from the repo root
    python -m litterbox.serve --show --data s3    # needed to draw front pixels
"""

import argparse
import os

import panel as pn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=5007)
    ap.add_argument("--show", action="store_true", help="Open a browser.")
    ap.add_argument("--data", choices=("synthetic", "s3"), default=None)
    args = ap.parse_args(argv)
    if args.data:
        os.environ["GCMFLOW_DATA"] = args.data

    from litterbox import seasonality
    pn.serve({"/": seasonality.page}, port=args.port, show=args.show,
             title="gcmflow-viz litterbox",
             websocket_origin=[f"localhost:{args.port}",
                               f"127.0.0.1:{args.port}"])


if __name__ == "__main__":
    main()
