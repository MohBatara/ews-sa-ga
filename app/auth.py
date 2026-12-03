"""
app/auth.py
Akun pengguna untuk Laboratorium Model (bagian yang wajib login).

- Akun disimpan di data/users.json (TIDAK dimasukkan ke Git, lihat .gitignore).
- Kata sandi tidak pernah disimpan apa adanya: yang disimpan hanya hash PBKDF2-SHA256 + salt acak.
- Tidak ada halaman daftar; akun dibuat dari Terminal:

    python -m app.auth tambah <nama_pengguna>      # membuat / mengganti kata sandi akun
    python -m app.auth hapus <nama_pengguna>
    python -m app.auth daftar
"""

import getpass
import hashlib
import hmac
import json
import secrets
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
USERS_FILE = PROJECT_DIR / "data" / "users.json"
SECRET_FILE = PROJECT_DIR / "data" / ".session_secret"
ITERATIONS = 200_000


def _load() -> dict:
    return json.loads(USERS_FILE.read_text()) if USERS_FILE.exists() else {}


def _save(users: dict) -> None:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    USERS_FILE.write_text(json.dumps(users, indent=1))


def _hash(password: str, salt: str, iterations: int) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), iterations).hex()


def set_password(username: str, password: str) -> None:
    users = _load()
    salt = secrets.token_hex(16)
    users[username] = {"salt": salt, "iter": ITERATIONS, "hash": _hash(password, salt, ITERATIONS)}
    _save(users)


def verify(username: str, password: str) -> bool:
    """True bila nama pengguna ada dan kata sandinya cocok (perbandingan waktu-konstan)."""
    u = _load().get(username)
    if not u:
        _hash(password, "00" * 16, ITERATIONS)      # samakan waktu proses agar tidak bocor info akun
        return False
    return hmac.compare_digest(_hash(password, u["salt"], u["iter"]), u["hash"])


def has_users() -> bool:
    return bool(_load())


def session_secret() -> str:
    """Kunci rahasia untuk menandatangani cookie sesi; dibuat sekali lalu disimpan di data/."""
    if not SECRET_FILE.exists():
        SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
        SECRET_FILE.write_text(secrets.token_hex(32))
    return SECRET_FILE.read_text().strip()


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("tambah", "hapus", "daftar"):
        print(__doc__)
        return 1
    cmd = sys.argv[1]
    if cmd == "daftar":
        names = sorted(_load())
        print("\n".join(names) if names else "Belum ada akun.")
        return 0
    if len(sys.argv) < 3:
        print(f"Pakai: python -m app.auth {cmd} <nama_pengguna>")
        return 1
    name = sys.argv[2].strip()
    if cmd == "hapus":
        users = _load()
        if users.pop(name, None) is None:
            print(f"Akun '{name}' tidak ditemukan.")
            return 1
        _save(users)
        print(f"Akun '{name}' dihapus.")
        return 0
    p1 = getpass.getpass("Kata sandi (min. 8 karakter, tidak tampil saat diketik): ")
    if len(p1) < 8:
        print("Kata sandi terlalu pendek.")
        return 1
    if getpass.getpass("Ulangi kata sandi: ") != p1:
        print("Kata sandi tidak sama.")
        return 1
    set_password(name, p1)
    print(f"Akun '{name}' tersimpan di {USERS_FILE.relative_to(PROJECT_DIR)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
