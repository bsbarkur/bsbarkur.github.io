"""A small byte pair encoder. Run with Python 3.7 or newer."""

from collections import Counter


def merge(ids, pair, new_id):
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


def train(samples, budget):
    documents = [list(text.encode("utf-8")) for text in samples]
    merges = {}
    vocab = {i: bytes([i]) for i in range(256)}

    for _ in range(budget):
        counts = Counter()
        for ids in documents:
            counts.update(zip(ids, ids[1:]))
        if not counts:
            break

        pair = max(counts, key=counts.get)
        new_id = 256 + len(merges)
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        documents = [merge(ids, pair, new_id) for ids in documents]

    return merges, vocab


def encode(text, merges):
    ids = list(text.encode("utf-8"))
    for pair, new_id in merges.items():
        ids = merge(ids, pair, new_id)
    return ids


def decode(ids, vocab):
    return b"".join(vocab[token_id] for token_id in ids).decode("utf-8")


if __name__ == "__main__":
    samples = ["rain", "rain", "rainy", "ಮಳೆ", "ಮಳೆ", "ಮಳೆಗೆ"]
    budget = 11
    merges, vocab = train(samples, budget)
    print("Samples:", samples)
    print("Merge budget:", budget)
    for pair, new_id in merges.items():
        print(f"{pair} -> {new_id}: {vocab[new_id]!r}")

    for text in ["rains", "ಮಳೆಯು", "rains ಮಳೆಯು"]:
        ids = encode(text, merges)
        print(f"\nText: {text!r}")
        print("Byte IDs:", list(text.encode("utf-8")))
        print("Token IDs:", ids)
        print("Counts:", len(text.encode("utf-8")), "bytes,", len(ids), "tokens")
        print("Decoded:", decode(ids, vocab))

    small_budget = 4
    english_heavy = samples[:3] * 5 + samples[3:]
    print(f"\nToken counts with {small_budget} merges:")
    for label, corpus in [("balanced", samples), ("English-heavy", english_heavy)]:
        rules, _ = train(corpus, small_budget)
        counts = [len(encode(text, rules)) for text in ["rains", "ಮಳೆಯು"]]
        print(label, dict(zip(["rains", "ಮಳೆಯು"], counts)))
