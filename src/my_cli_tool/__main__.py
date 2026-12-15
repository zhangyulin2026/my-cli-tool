"""my-cli-tool 命令行入口。

运行方式：
    python -m my_cli_tool                       # 打招呼（默认）
    python -m my_cli_tool --name 世界           # 带参数
    python -m my_cli_tool radar --help          # 雷达工具帮助
    python -m my_cli_tool radar info demo       # 体扫概况
    python -m my_cli_tool radar pipeline demo --outdir out/   # 全流程演示
"""
import argparse

from . import __version__
from .radar import cli as radar_cli


def main():
    parser = argparse.ArgumentParser(
        prog="my-cli-tool",
        description="一个气象雷达工具 CLI（含 PyCINRAD 产品算法）",
    )
    parser.add_argument(
        "--name",
        default="世界",
        help="要打招呼的名字（默认：世界）",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")
    radar_cli.register(subparsers)

    args = parser.parse_args()

    if hasattr(args, "func"):
        return args.func(args) or 0

    print(f"你好，{args.name}！这是 my-cli-tool 👋")
    print("提示：用 `my-cli-tool radar --help` 查看雷达工具。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
