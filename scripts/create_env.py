"""Creates .env from .env.example with random API keys. Usage: python -m scripts.create_env"""

import secrets
from pathlib import Path


def main() -> None:
    target = Path(".env")
    if target.exists():
        raise SystemExit(".env already exists, so nothing was changed.")
    keys = ",".join(f"{secrets.token_urlsafe(24)}:{role}" for role in ("employee", "hr_leadership", "admin"))
    text = Path(".env.example").read_text(encoding="utf-8").replace("API_KEYS=\n", f"API_KEYS={keys}\n")
    target.touch(mode=0o600)  # only you can read it
    target.write_text(text, encoding="utf-8")
    print("Created .env with three random API keys. Next, open it and add your GEMINI_API_KEY.")


if __name__ == "__main__":
    main()
