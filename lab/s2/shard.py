"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence
    # full id: depot alone has few distinct values -> a few shards carry most of the load
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # builtin hash() of str is salted per process (PYTHONHASHSEED) -> ranks disagree
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") % n
