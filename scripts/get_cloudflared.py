"""Fetch the Cloudflare tunnel client into tools/ (Windows, no installer).

    .\\.venv\\Scripts\\python.exe -m scripts.get_cloudflared
"""

from __future__ import annotations

import shutil
import stat
import urllib.request

from app.config import BASE_DIR

URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
DEST = BASE_DIR / "tools" / "cloudflared.exe"


def main() -> int:
    if DEST.exists():
        print(f"Already present: {DEST}")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}\n  -> {DEST}")
    with urllib.request.urlopen(URL, timeout=180) as response, open(DEST, "wb") as handle:
        shutil.copyfileobj(response, handle)
    try:
        DEST.chmod(DEST.stat().st_mode | stat.S_IEXEC)
    except OSError:
        pass
    print(f"Done ({DEST.stat().st_size / 1_048_576:.1f} MB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
