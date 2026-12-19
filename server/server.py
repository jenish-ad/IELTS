"""Start the API server, from this folder: ``uv run server.py`` (add ``--reload`` while developing).

Host, port and the rest come from the environment or the root ``.env`` (see ``../.env.example``); the flags override them.
"""

import argparse

import uvicorn
from app.config import get_settings


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run the IELTS Speaking API server.")
    parser.add_argument("--host", default=settings.host, help=f"interface to listen on (default {settings.host})")
    parser.add_argument("--port", type=int, default=settings.port, help=f"port (default {settings.port})")
    parser.add_argument("--reload", action="store_true", help="restart on code changes (development)")
    args = parser.parse_args()
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
