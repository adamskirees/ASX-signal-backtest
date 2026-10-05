"""Download the broker exports from a Google Drive folder using the same service account as the Sheet.

Setup (one-off): enable the Google Drive API in the service account's Cloud project, share the folder
with the service account's email (Viewer is enough), and set GOOGLE_DRIVE_FOLDER_ID to the folder id
(or its full URL). Sub-folders are read too. Google Sheets in the folder are exported as .xlsx.

Files are downloaded into a temporary folder for this run only - nothing is written back to Drive
and nothing goes into the repository.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

API = "https://www.googleapis.com/drive/v3/files"
FOLDER = "application/vnd.google-apps.folder"
GSHEET = "application/vnd.google-apps.spreadsheet"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
SKIP_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".txt", ".doc", ".docx", ".csv", ".zip"}


class DriveError(Exception):
    def __init__(self, status: int, reason: str):
        super().__init__(f"HTTP {status}: {reason}")
        self.status = status


def _reason(r) -> str:
    """Google's own explanation from the error body, e.g. 'Google Drive API has not been used in project ...'."""
    try:
        err = r.json().get("error", {})
        why = ", ".join(e.get("reason", "") for e in err.get("errors", []) if e.get("reason"))
        return f"{err.get('message', '')}" + (f" ({why})" if why else "")
    except Exception:
        return (getattr(r, "text", "") or "")[:300]


def folder_id_from(value: str) -> str:
    """Accept a bare id or a https://drive.google.com/drive/folders/<id>?... URL."""
    m = re.search(r"/folders/([A-Za-z0-9_-]+)", value or "") or re.search(r"[?&]id=([A-Za-z0-9_-]+)", value or "")
    return m.group(1) if m else (value or "").strip()


def session(credentials: dict | str):
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account

    info = json.loads(credentials) if isinstance(credentials, str) else credentials
    creds = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/drive.readonly"])
    return AuthorizedSession(creds)


def _list(sess, folder_id: str) -> list[dict]:
    out, token = [], None
    while True:
        params = {"q": f"'{folder_id}' in parents and trashed=false", "pageSize": 1000,
                  "fields": "nextPageToken, files(id, name, mimeType, modifiedTime, size)",
                  "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
        if token:
            params["pageToken"] = token
        r = sess.get(API, params=params, timeout=60)
        if r.status_code != 200:
            raise DriveError(r.status_code, _reason(r))
        js = r.json()
        out += js.get("files", [])
        token = js.get("nextPageToken")
        if not token:
            return out


def list_files(sess, folder_id: str, path: str = "") -> list[dict]:
    """Every file under the folder (recursively), each with a 'path' like 'old/WTC.xls'."""
    files = []
    for f in _list(sess, folder_id):
        rel = f"{path}{f['name']}"
        if f["mimeType"] == FOLDER:
            files += list_files(sess, f["id"], rel + "/")
        else:
            files.append({**f, "path": rel})
    return files


def download(credentials: dict | str, folder: str, dest: Path, sess=None) -> tuple[list[Path], dict[str, str], list[dict]]:
    """Download every spreadsheet in the folder into dest/<file id>/<name>.
    Returns (local paths, {local path: Drive modifiedTime}, skipped [{path, reason}])."""
    sess = sess or session(credentials)
    fid = folder_id_from(folder)
    dest = Path(dest)
    paths, modified, skipped = [], {}, []
    for f in list_files(sess, fid):
        name, mime = f["name"], f["mimeType"]
        if mime.startswith("application/vnd.google-apps.") and mime != GSHEET:
            skipped.append({"path": f["path"], "reason": "Google Docs/Slides file - not a spreadsheet"})
            continue
        if Path(name).suffix.lower() in SKIP_EXT:
            skipped.append({"path": f["path"], "reason": "not a spreadsheet"})
            continue
        if mime == GSHEET:
            r = sess.get(f"{API}/{f['id']}/export", params={"mimeType": XLSX}, timeout=120)
            name = name + ".xlsx"
        else:
            r = sess.get(f"{API}/{f['id']}", params={"alt": "media", "supportsAllDrives": "true"}, timeout=120)
        if r.status_code != 200:
            skipped.append({"path": f["path"], "reason": f"download failed (HTTP {r.status_code})"})
            continue
        p = dest / f["id"] / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.content)
        paths.append(p)
        modified[str(p)] = f.get("modifiedTime", "")
    return paths, modified, skipped


def explain_error(exc: Exception, credentials: dict | str | None) -> str:
    try:
        info = json.loads(credentials) if isinstance(credentials, str) else (credentials or {})
        email = info.get("client_email", "the service account email")
    except Exception:
        email = "the service account email"
    msg = f"{type(exc).__name__}: {exc}"
    if "has not been used" in msg or "is disabled" in msg or "SERVICE_DISABLED" in msg or "accessNotConfigured" in msg:
        return msg + "\n-> Enable the Google Drive API in the same Google Cloud project as the service account."
    if "insufficient" in msg.lower() or "scope" in msg.lower():
        return msg + "\n-> The service account key needs Drive read access (scope drive.readonly)."
    if "404" in msg or "notFound" in msg:
        return msg + f"\n-> Check GOOGLE_DRIVE_FOLDER_ID, and that the folder is shared with {email}."
    if "403" in msg:
        return msg + f"\n-> Share the folder with {email} (Viewer is enough)."
    return msg
