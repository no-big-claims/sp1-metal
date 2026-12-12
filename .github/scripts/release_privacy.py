"""Check built release binaries and archives for embedded home directories and tar ownership."""

import argparse
import os
import re
import tarfile
from pathlib import Path

HOME_PATH = re.compile(rb"/(Users|home)/([A-Za-z0-9._-]{1,255})/")


def check_paths(data, allowed_accounts=()):
    allowed = {account.encode() for account in allowed_accounts if account}
    for root, user in HOME_PATH.findall(data):
        if root == b"Users" and user == b"Shared":
            continue
        if user not in allowed:
            raise ValueError("found a builder home directory in release artifact")


def check_stream(stream, allowed_accounts=()):
    tail = b""
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        data = tail + chunk
        check_paths(data, allowed_accounts)
        tail = data[-270:]


def check_file(path, allowed_accounts=()):
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                if member.uid or member.gid or member.uname or member.gname:
                    raise ValueError("found non-neutral ownership in release archive")
                for key, value in member.pax_headers.items():
                    check_paths(os.fsencode(key + "=" + value), allowed_accounts)
                check_paths(
                    os.fsencode(member.name + "/" + member.linkname), allowed_accounts
                )
                if member.isfile():
                    with archive.extractfile(member) as stream:
                        check_stream(stream, allowed_accounts)
    else:
        with path.open("rb") as stream:
            check_stream(stream, allowed_accounts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--account",
        action="append",
        default=[],
        help="Optional account name allowed in embedded home paths",
    )
    parser.add_argument(
        "--file",
        dest="files",
        action="append",
        type=Path,
        required=True,
        help="Release binary or .tar.gz archive to scan",
    )
    args = parser.parse_args()
    for path in args.files:
        check_file(path, args.account)


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error))
