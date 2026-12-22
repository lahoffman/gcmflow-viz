"""Serve the litterbox pages, separately from the working tool.

    python -m litterbox.serve --show              # from the repo root

Pages: /seasonality (no S3, except to draw front pixels), /tiles,
/profiles and /sheet (all S3).
"""

import argparse
import os

import panel as pn


def _seasonality():
    from litterbox import seasonality
    return seasonality.page()


def _tiles():
    from litterbox import tiles
    return tiles.page()


def _profiles():
    from litterbox import profiles
    return profiles.page()


def _sheet():
    from litterbox import sheet
    return sheet.page()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=5007)
    ap.add_argument("--show", action="store_true", help="Open a browser.")
    ap.add_argument("--data", choices=("synthetic", "s3"), default=None)
    args = ap.parse_args(argv)
    if args.data:
        os.environ["GCMFLOW_DATA"] = args.data

    # The tiles page has a 3-D (VTK) panel, which needs its extension loaded.
    pn.extension("vtk", notifications=True)
    pn.serve({"seasonality": _seasonality, "tiles": _tiles,
              "profiles": _profiles, "sheet": _sheet},
             port=args.port, show=args.show, title="gcmflow-viz litterbox",
             websocket_origin=[f"localhost:{args.port}",
                               f"127.0.0.1:{args.port}"])


if __name__ == "__main__":
    main()
