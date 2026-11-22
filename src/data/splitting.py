import hashlib


def hash_split(identifier, test_size=0.2):
    h = int(hashlib.md5(str(identifier).encode()).hexdigest(), 16)
    return "test" if (h % 100) < (test_size * 100) else "train"
