"""Regenerates vectors.txt with libraries unrelated to the Rust code.

pip install ecdsa pycryptodome base58; python3 tests/generate_vectors.py > tests/vectors.txt
Every key here is public test data. Never send funds to these addresses.
"""
import hashlib

import base58
from Crypto.Hash import keccak
from ecdsa import SECP256k1, SigningKey

N = SECP256k1.order


def address(secret):
    point = SigningKey.from_secret_exponent(secret, SECP256k1).verifying_key.to_string()
    digest = keccak.new(digest_bits=256, data=point).digest()
    return base58.b58encode_check(b"\x41" + digest[12:]).decode()


print("# seed_key offset final_key final_address   (public test data)")
cases = [(1, 1), (N - 1, 2), (N - 5, 2**240)]
for i in range(200):
    seed, offset = (
        int.from_bytes(hashlib.sha256(f"tron-vanity {name} {i}".encode()).digest(), "big") % N
        for name in ("seed", "offset")
    )
    cases.append((seed, offset))
for seed, offset in cases:
    final = (seed + offset) % N
    print(f"{seed:064x} {offset:064x} {final:064x} {address(final)}")
