"""Expose the assistant on a free public HTTPS URL.

    .\\.venv\\Scripts\\python.exe -m scripts.tunnel              # auto-detect
    .\\.venv\\Scripts\\python.exe -m scripts.tunnel --provider ngrok

Providers, both $0 and no card:

* **cloudflared** (default) - a quick tunnel, no account. The URL changes every
  run and Cloudflare rate-limits new tunnels per IP, so do not restart it in a
  loop.
* **ngrok** - needs a free account + ``ngrok config add-authtoken <token>`` but
  gives a permanent free static domain, which is the nicer option for sharing
  because the Google redirect URI only has to be registered once.

Either way, the tunnel host must be added **once** as an Authorized redirect URI
on the OAuth client in Google Cloud Console:

    https://<your-tunnel-host>/auth/google/callback

The script prints that exact line. Put ``PUBLIC_BASE_URL=<url>`` in ``.env`` and
restart the server so the redirect always uses the public host.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

from app.config import BASE_DIR

PORT = 8000
CF_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def find_cloudflared() -> str | None:
    if shutil.which("cloudflared"):
        return shutil.which("cloudflared")
    local = BASE_DIR / "tools" / "cloudflared.exe"
    return str(local) if local.exists() else None


def banner(url: str) -> None:
    line = "=" * 70
    print()
    print(line)
    print(f"  Public URL      {url}")
    print(f"  Redirect URI    {url}/auth/google/callback")
    print(f"  .env line       PUBLIC_BASE_URL={url}")
    print(line)
    print("  One-time step: Google Cloud Console -> APIs & Services -> Credentials")
    print("  -> your OAuth client -> Authorized redirect URIs -> Add URI")
    print("  -> paste the Redirect URI above -> Save")
    print()
    print("  Then add the .env line, restart the server, and share the Public URL.")
    print("  Each visitor clicks 'Connect Google' once and sees only their own mail.")
    print(line)
    print()


def run_cloudflared() -> int:
    exe = find_cloudflared()
    if not exe:
        print("cloudflared not found. Run: python -m scripts.get_cloudflared")
        return 1

    print(f"Starting a Cloudflare quick tunnel to http://127.0.0.1:{PORT} ...")
    proc = subprocess.Popen(
        [exe, "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    found = False
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if not found:
            match = CF_URL_RE.search(line)
            if match:
                found = True
                banner(match.group(0))
    return proc.returncode or 0


def ngrok_public_url() -> str | None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:4040/api/tunnels", timeout=3) as r:
            data = json.load(r)
        for tunnel in data.get("tunnels", []):
            url = tunnel.get("public_url") or ""
            if url.startswith("https://"):
                return url
    except Exception:
        return None
    return None


def run_ngrok() -> int:
    exe = shutil.which("ngrok")
    if not exe:
        print("ngrok not found.")
        print("Download: https://ngrok.com/download (free account, no card)")
        print("Then:     ngrok config add-authtoken <your-token>")
        return 1

    print(f"Starting ngrok for http://127.0.0.1:{PORT} ...")
    proc = subprocess.Popen(
        [exe, "http", str(PORT), "--log=stdout", "--log-format=json"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    announced = False

    def watch() -> None:
        nonlocal announced
        for _ in range(30):
            time.sleep(1)
            if proc.poll() is not None:
                return
            url = ngrok_public_url()
            if url:
                announced = True
                banner(url)
                return

    threading.Thread(target=watch, daemon=True).start()
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    if not announced:
        print("Could not read the ngrok public URL from its local API.")
    return proc.returncode or 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Expose the assistant on a public HTTPS URL.")
    parser.add_argument("--provider", choices=["auto", "cloudflare", "ngrok"], default="auto")
    args = parser.parse_args()

    provider = args.provider
    if provider == "auto":
        provider = "cloudflare" if find_cloudflared() else "ngrok"

    try:
        return run_ngrok() if provider == "ngrok" else run_cloudflared()
    except KeyboardInterrupt:
        print("\nTunnel closed.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
