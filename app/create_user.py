"""Create a login account from the command line. There is no sign-up page.

Usage, from the project folder::

    python -m app.create_user yourname

The password is typed without being shown and is stored only as a hash.
"""

import getpass
import re
import sys

from app.auth import hash_password
from app.config import get_settings
from app.storage.users import UserRegistry

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,40}$")
MIN_PASSWORD_CHARS = 10


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or not USERNAME_PATTERN.match(args[0]):
        print("Usage: python -m app.create_user <username>  (3-40 letters, digits, _ . -)")
        return 2
    username = args[0]
    password = getpass.getpass(f"Password for {username} (at least {MIN_PASSWORD_CHARS} characters): ")
    if len(password) < MIN_PASSWORD_CHARS:
        print("The password is too short.")
        return 1
    if getpass.getpass("Repeat the password: ") != password:
        print("The passwords do not match.")
        return 1
    users = UserRegistry(get_settings().data_dir / "users.sqlite3")
    if not users.add(username, hash_password(password)):
        print(f"The user '{username}' already exists.")
        return 1
    print(f"Created user '{username}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
