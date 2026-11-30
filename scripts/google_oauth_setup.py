"""One-time Google OAuth2 consent: authorises Gmail + Calendar and caches a token."""

from __future__ import annotations

import asyncio

from app.config import settings
from app.services.google_auth import get_credentials


async def main() -> None:
    token_path = settings.path(settings.google_token_file)
    secret_path = settings.path(settings.google_client_secret_file)

    print(f"Client secret : {secret_path}")
    print(f"Token cache   : {token_path}")
    if not secret_path.exists():
        raise SystemExit(
            "\nMissing client_secret.json.\n"
            "1. https://console.cloud.google.com/ -> create/select a project\n"
            "2. Enable 'Gmail API' and 'Google Calendar API'\n"
            "3. OAuth consent screen -> add yourself as a Test user\n"
            "4. Credentials -> Create credentials -> OAuth client ID -> Desktop app\n"
            "5. Download JSON and save it as the path above\n"
        )

    if token_path.exists():
        print("\nA cached token already exists. Delete it first to re-authorise.\n")

    print("\nA browser window will open. Sign in and grant Gmail + Calendar access.\n")
    creds = await get_credentials()
    print("Authorised. Scopes:")
    for scope in creds.scopes or []:
        print(f"  - {scope}")
    print(f"\nToken saved to {token_path}. You can now run the app.")


if __name__ == "__main__":
    asyncio.run(main())
