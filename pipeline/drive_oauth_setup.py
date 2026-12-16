"""One-time local OAuth setup. No credentials printed or written into the repo."""
import argparse
import json
from pathlib import Path
import os

from .drive_store import DRIVE_FILE_SCOPE, DRIVE_FULL_SCOPE, valid_id, check_folder

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--client-json", type=Path, required=True)
    p.add_argument("--folder-id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-full-drive", action="store_true",
                   help="Explicitly grant full Drive scope; use a dedicated storage-only Google account")
    p.add_argument("--replace", action="store_true")
    a = p.parse_args()
    folder = valid_id(a.folder_id)
    target = a.out.expanduser().resolve()
    if target.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Store credential JSON outside the project")
    if target.exists() and not a.replace:
        raise FileExistsError("Credential file exists; use --replace only to rotate it")
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    scope = DRIVE_FULL_SCOPE if a.allow_full_drive else DRIVE_FILE_SCOPE
    flow = InstalledAppFlow.from_client_secrets_file(str(a.client_json), [scope])
    creds = flow.run_local_server(host="localhost", port=0, access_type="offline", prompt="consent")
    if not creds.refresh_token or not creds.has_scopes([scope]):
        raise RuntimeError("OAuth consent did not grant required offline access")
    info = {"client_id": creds.client_id, "client_secret": creds.client_secret,
            "refresh_token": creds.refresh_token, "scopes": [scope]}
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if a.replace else os.O_EXCL)
    with os.fdopen(os.open(target, flags, 0o600), "w", encoding="utf-8") as f:
        json.dump(info, f, separators=(",", ":"))
    # Preserve the grant even if the existing folder needs explicit Picker authorization.
    try:
        check_folder(build("drive", "v3", credentials=creds, cache_discovery=False), folder)
    except Exception as exc:
        raise RuntimeError("OAuth file saved, but folder write access is not confirmed. "
                           "Grant the existing folder via Google Picker or use a dedicated editor account "
                           "with explicit --allow-full-drive. Do not upload the credential to RunPod yet.") from None
    print("OAuth credentials saved outside the repository; folder write access verified.")
    print("Copy the credential JSON directly into a RunPod Secret. Never paste it into chat.")

if __name__ == "__main__":
    main()
