"""Command line: cfb download | develop | robustness | test | diagnose | figures, and spot | develop2 | test2 for the second round."""
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="cfb", description=__doc__)
    parser.add_argument("command", choices=["download", "develop", "robustness", "test", "diagnose", "figures", "spot", "develop2", "test2"])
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
    elif a.command == "spot":
        from .data import load_panel
        from .spot import build_spot, download_spot
        print(download_spot(list(load_panel(a.data).close.columns), a.data))
        build_spot(a.data)
    elif a.command in ("develop2", "test2"):
        from . import research2
        research2.develop(a.data) if a.command == "develop2" else research2.evaluate(a.data)
    else:
        from .figures import draw
        draw()


if __name__ == "__main__":
    main()
