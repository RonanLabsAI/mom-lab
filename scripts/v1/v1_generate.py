"""V1 generation wrapper: harness.generate with a router Bearer key, nothing else.

Without --api-key-file the request is exactly what harness.generate sends
(precedent: scripts/gate/schema_generate.py). The payload keeps Part B's
chat_template_kwargs={enable_thinking: false}; the Granite template ignores
it (tests/test_v1_train.py), see docs/v1/eval-design.md.

usage: python -P scripts/v1/v1_generate.py <harness.generate args> --api-key-file F
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness import generate as G  # noqa: E402


def auth_httpx(key):
    import types

    import httpx

    class AuthClient(httpx.AsyncClient):
        def __init__(self, *a, **kw):
            if key:
                kw.setdefault("headers", {})["Authorization"] = f"Bearer {key}"
            super().__init__(*a, **kw)

    return types.SimpleNamespace(AsyncClient=AuthClient, Limits=httpx.Limits,
                                 Timeout=httpx.Timeout, HTTPError=httpx.HTTPError)


def build_parser():
    ap = G.build_parser()
    ap.prog = "python -P scripts/v1/v1_generate.py"
    ap.add_argument("--api-key-file", help="file holding the LiteLLM router key (Bearer, never logged)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.api_key_file:
        G.httpx = auth_httpx(Path(args.api_key_file).expanduser().read_text().strip())
    import asyncio
    sys.exit(asyncio.run(G.amain(args)))


if __name__ == "__main__":
    main()
