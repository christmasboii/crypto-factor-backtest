"""Command line: cfb download | develop | robustness | test | diagnose | figures."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="cfb", description=__doc__)
    parser.add_argument("command", choices=["download", "develop", "robustness", "test", "diagnose", "figures"])
    parser.add_argument("--data", default="data", help="folder for the downloaded archive")
    a = parser.parse_args()
    if a.command == "download":
        from .data import build, download
        print(download(a.data))
        build(a.data)
    elif a.command == "develop":
        from .research import develop
        develop(a.data)
    elif a.command == "robustness":
        from .robustness import robustness
        robustness(a.data)
    elif a.command == "test":
        from .research import evaluate
        r = evaluate(a.data)
        print({k: r[k] for k in ("headline", "sharpe_interval", "probabilistic_sharpe")})
    elif a.command == "diagnose":
        from .diagnose import diagnose
        diagnose(a.data)
    else:
        from .figures import draw
        draw()


if __name__ == "__main__":
    main()
