"""Command line: cfb download | develop | test | figures."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="cfb", description=__doc__)
    parser.add_argument("command", choices=["download", "develop", "test", "figures"])
    parser.add_argument("--data", default="data", help="folder for the downloaded archive")
    a = parser.parse_args()
    if a.command == "download":
        from .data import build, download
        print(download(a.data))
        build(a.data)
    elif a.command == "develop":
        from .research import develop
        develop(a.data)
    elif a.command == "test":
        from .research import evaluate
        r = evaluate(a.data)
        print({k: r[k] for k in ("headline", "sharpe_interval", "probabilistic_sharpe")})
    else:
        from .figures import draw
        draw()
