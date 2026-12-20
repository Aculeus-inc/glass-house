"""One-command local launcher for Glass House with Sign in with ChatGPT."""

from __future__ import annotations

import argparse
import socket
import threading
import time
import webbrowser

import uvicorn


def _find_open_port(preferred: int) -> int:
    for port in (preferred, *range(preferred + 1, preferred + 20)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _open_when_ready(url: str, port: int) -> None:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                webbrowser.open(url)
                return
        time.sleep(0.15)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="glass-house",
        description="Launch Glass House locally on 127.0.0.1 with Continue with ChatGPT.",
    )
    parser.add_argument("--port", type=int, default=8123, help="Local port (default: 8123)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically")
    parser.add_argument(
        "--account",
        action="store_true",
        help="Open directly to the Account modal so you can sign in with ChatGPT immediately",
    )
    args = parser.parse_args(argv)
    port = _find_open_port(args.port)
    url = f"http://127.0.0.1:{port}/" + ("#account" if args.account else "")
    print(f"\n  Glass House running at http://127.0.0.1:{port}/")
    print("  Click 'Sign in' -> 'Continue with ChatGPT' to analyze videos on your ChatGPT Plus/Pro plan.\n")
    if not args.no_browser:
        threading.Thread(target=_open_when_ready, args=(url, port), daemon=True).start()
    uvicorn.run("veritas.workbench.app:app", host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
