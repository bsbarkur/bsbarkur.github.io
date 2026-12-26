# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["tiktoken==0.11.0", "tokenizers==0.21.4"]
# ///
"""Measure the original parallel corpus using public, hash-pinned tokenizers.

Run: uv run measure.py
Downloads are limited to public tokenizer files and the public FLORES-200
archive. Only English and Kannada devtest members are read, in memory. No
model weights, access tokens or chat templates are used. Dataset text is
never written to the output. Reuse the cache for a rerun with --offline.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

import tiktoken
from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
OPENAI = "https://openaipublic.blob.core.windows.net/encodings/"
FLORES = dict(key="flores200", kind="archive",
              url="https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
              sha256="b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6")
SPECS = [
    dict(key="cl100k_base", name="cl100k_base", source="OpenAI / tiktoken", kind="tiktoken",
         url=OPENAI + "cl100k_base.tiktoken", sha256="223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"),
    dict(key="o200k_base", name="o200k_base", source="OpenAI / tiktoken", kind="tiktoken",
         url=OPENAI + "o200k_base.tiktoken", sha256="446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"),
    dict(key="qwen25", name="Qwen2.5", source="Qwen / Qwen2.5-0.5B", kind="bytelevel",
         repo="Qwen/Qwen2.5-0.5B", revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
         sha256="c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
    dict(key="qwen", name="Qwen3", source="Qwen / Qwen3-0.6B", kind="bytelevel",
         repo="Qwen/Qwen3-0.6B", revision="c1899de289a04d12100db370d81485cdf75e47ca",
         sha256="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    dict(key="gemma", name="Gemma 3", source="Unsloth mirror / gemma-3-1b-it", kind="metaspace",
         repo="unsloth/gemma-3-1b-it", revision="5b11413a10db4e486ef16a20101fd028f8f2499c",
         sha256="4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795"),
    dict(key="gemma4", name="Gemma 4", source="Unsloth mirror / gemma-4-E2B-it", kind="metaspace",
         repo="unsloth/gemma-4-E2B-it", revision="d36bdd3855c82a6a1a23f7c459b749f5724ae75d",
         sha256="cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"),
    dict(key="llama", name="Llama 3.2", source="Unsloth mirror / Llama-3.2-1B-Instruct", kind="bytelevel",
         repo="unsloth/Llama-3.2-1B-Instruct", revision="5a8abab4a5d6f164389b1079fb721cfab8d7126c",
         sha256="6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"),
    dict(key="llama4", name="Llama 4 Scout", source="Unsloth mirror / Llama-4-Scout-17B-16E-Instruct", kind="bytelevel",
         repo="unsloth/Llama-4-Scout-17B-16E-Instruct", revision="afd8e498c87bda51c7ea8ec68ea2f7c066e6340b",
         sha256="172c9eb4beafc72601690da3ccfcede5c2e6806a8d5ec1fca33e22acea8023a4"),
    dict(key="deepseekv3", name="DeepSeek V3", source="DeepSeek / DeepSeek-V3", kind="bytelevel",
         repo="deepseek-ai/DeepSeek-V3", revision="e815299b0bcbac849fa540c768ef21845365c9eb",
         sha256="621ac2e32d0dba658404412318818aaa8ce8cda492e59830109d8da6b517fb41"),
    dict(key="deepseekr1", name="DeepSeek R1", source="DeepSeek / DeepSeek-R1", kind="bytelevel",
         repo="deepseek-ai/DeepSeek-R1", revision="56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad",
         sha256="ecb6f9fc369894346f0511f4074ca75cee5cd5f3b06d02f1ba35fcd39f8e121d"),
    dict(key="command", name="Command R", source="Xenova mirror / c4ai-command-r-v01-tokenizer", kind="bytelevel",
         repo="Xenova/c4ai-command-r-v01-tokenizer", revision="a9ecadd2d13e41eb5110144da2e2b4379d874d59",
         sha256="0af6e6fe50ce1bb5611b103482de6bac000c82e06898138d57f35af121aec772"),
    dict(key="aya23", name="Aya 23", source="MLX Community mirror / aya-23-8B-4bit", kind="bytelevel",
         repo="mlx-community/aya-23-8B-4bit", revision="0c7dbde3274bdcdc7414b3a2625b0ba8b1dc32b7",
         sha256="c69a7ea6c0927dfac8c349186ebcf0466a4723c21cbdb2e850cf559f0bee92b8"),
    dict(key="sarvam", name="Sarvam-1", source="Sarvam AI / sarvam-1", kind="metaspace", prefix=True,
         repo="sarvamai/sarvam-1", revision="e9607337286ddf496d4a2562b194e489dcf3feea",
         sha256="bb5115a36ddb956a4ee0fd534e9870dd69157835622aec9c53062896f883c072"),
    dict(key="xlm", name="XLM-R base", source="Facebook AI / xlm-roberta-base", kind="metaspace", prefix=True, encoder=True,
         repo="FacebookAI/xlm-roberta-base", revision="e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
         sha256="a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c"),
]


def bytelevel_inverse():
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = values.copy()
    for byte in range(256):
        if byte not in values:
            values.append(byte)
            chars.append(256 + sum(char >= 256 for char in chars))
    return dict(zip(map(chr, chars), values))


BYTELEVEL = bytelevel_inverse()


def download(spec, cache, offline):
    suffix = {"tiktoken": ".tiktoken", "archive": ".tar.gz"}.get(spec["kind"], ".json")
    path = cache / ("token-study-" + spec["key"] + suffix)
    if not path.exists():
        if offline:
            raise FileNotFoundError(f"Missing cached tokenizer: {path}")
        partial = path.with_suffix(path.suffix + ".partial")
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                        "--retry", "2", "--max-time", "180", spec["url"], "--output", str(partial)], check=True)
        partial.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"SHA256 mismatch for {path}: {digest}")
    return path


def visible(raw):
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return "<" + " ".join(f"0x{byte:02X}" for byte in raw) + ">"
    assert "\ufffd" not in text
    return text.replace(" ", "␠").replace("\n", "↵").replace("\t", "⇥").replace("\r", "␍")


def token_bytes(token, kind):
    if kind == "bytelevel":
        return bytes(BYTELEVEL[char] for char in token)
    fallback = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", token)
    return bytes([int(fallback[1], 16)]) if fallback else token.replace("▁", " ").encode("utf-8")


def normalizer_label(config):
    if config is None:
        return "None"
    kind = config["type"]
    if kind == "Precompiled":
        return "Precompiled SentencePiece character map"
    if kind == "Replace":
        return "Replace ASCII spaces with the ▁ marker"
    if kind == "Sequence":
        parts = [normalizer_label(item) for item in config["normalizers"]]
        return "; ".join(parts) if parts else "None"
    return kind


def load_flores(path):
    lines = {}
    with tarfile.open(path, "r:gz") as archive:
        for lang, code in [("kn", "kan_Knda"), ("en", "eng_Latn")]:
            member = archive.getmember(f"./flores200_dataset/devtest/{code}.devtest")
            assert member.isfile() and member.size < 2_000_000
            with archive.extractfile(member) as stream:
                lines[lang] = stream.read().decode("utf-8", errors="strict").splitlines()
            assert len(lines[lang]) == 1012 and all(lines[lang])
    return lines


def measure(spec, path, pairs, cache, flores):
    failures = []
    if spec["kind"] == "tiktoken":
        cache_key = hashlib.sha1(spec["url"].encode()).hexdigest()
        (cache / cache_key).write_bytes(path.read_bytes())
        os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
        tokenizer = tiktoken.get_encoding(spec["key"])
        vocab = len(tokenizer.token_byte_values()) + len(tokenizer._special_tokens)
        base_vocab = len(tokenizer.token_byte_values())
        algorithm = "Byte-level BPE"
        normalizer = "None"
        encode = tokenizer.encode_ordinary
        decode = tokenizer.decode
        raw_piece = tokenizer.decode_single_token_bytes
    else:
        config = json.loads(path.read_text())
        tokenizer = Tokenizer.from_file(str(path))
        vocab = tokenizer.get_vocab_size(with_added_tokens=True)
        base_vocab = len(config["model"]["vocab"])
        algorithm = "SentencePiece Unigram" if config["model"].get("type", "Unigram") == "Unigram" else (
            "SentencePiece-style BPE" if spec["kind"] == "metaspace" else "Byte-level BPE")
        normalizer = normalizer_label(config.get("normalizer"))
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
        decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
        raw_piece = lambda token_id: token_bytes(tokenizer.id_to_token(token_id), spec["kind"])
    rows = []
    fragment_count = 0
    for index, pair in enumerate(pairs):
        row = {}
        for lang in ["kn", "en"]:
            source = pair[lang]
            ids = encode(source)
            decoded = decode(ids)
            if decoded != source:
                failures.append(dict(pair=index, language=lang, input=source, decoded=decoded))
            raw = [raw_piece(token_id) for token_id in ids]
            expected = (" " if spec.get("prefix") else "") + source
            if decoded == source:
                assert b"".join(raw) == expected.encode(), (spec["name"], index, lang, raw)
            pieces = [dict(id=token_id, text=visible(value)) for token_id, value in zip(ids, raw)]
            assert all(piece["text"] for piece in pieces)
            fragment_count += sum(piece["text"].startswith("<0x") for piece in pieces)
            row[lang] = pieces
        rows.append(row)
    note = "Labels show UTF-8 token bytes. Spaces appear as ␠. Split UTF-8 fragments appear as hex bytes."
    if spec["kind"] == "bytelevel":
        note += " The reversible byte alphabet is mapped back to bytes before display."
    if spec["kind"] == "metaspace":
        note += " The tokenizer's ▁ marker is rendered as ␠."
    if spec.get("prefix"):
        note += " The first ␠ is a synthetic prefix that the decoder removes. It still belongs to a counted token."
    flores_note = "All FLORES strings decode exactly to their input."
    if spec["key"] in {"qwen25", "qwen", "command", "aya23"}:
        flores_note = "NFC normalization changes seven Kannada strings to canonically equivalent Unicode sequences. English strings decode exactly."
    elif spec["key"] == "sarvam":
        flores_note = "The decoder removes one actual leading space from 13 Kannada strings. English strings decode exactly."
    elif spec["key"] == "xlm":
        flores_note = "SentencePiece normalization and whitespace processing change 486 Kannada and four English strings. Changes include joiner and space handling, and compatibility forms. No unknown token occurs in the changed strings."
    aggregate = {}
    for lang in ["kn", "en"]:
        total = changed = 0
        for text in flores[lang]:
            ids = encode(text)
            total += len(ids)
            changed += decode(ids) != text
        aggregate[lang] = total
        aggregate[lang + "Changed"] = changed
    return dict(name=spec["name"], source=spec["source"], url=spec["url"], vocab=vocab,
                baseVocab=base_vocab, revision=spec.get("revision", "tiktoken 0.11.0"),
                sha256=spec["sha256"], algorithm=algorithm,
                role="Encoder" if spec.get("encoder") else "Generative language model tokenizer",
                normalizer=normalizer, pieceNote=note, syntheticPrefix=bool(spec.get("prefix")),
                roundtripFailures=failures, fragmentCount=fragment_count, floresNote=flores_note,
                flores=aggregate, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(tempfile.gettempdir()) / "kannada-tokeniser-study")
    parser.add_argument("--output", type=Path, default=HERE / "data.js")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    flores = load_flores(download(FLORES, args.cache_dir, args.offline))
    pairs = json.loads((HERE / "corpus.json").read_text())
    assert len(pairs) >= 24
    assert pairs[0]["kn"] == "ಮಳೆ ಬರುತ್ತಿದೆ." and pairs[0]["en"] == "It is raining."
    assert len({pair["kn"] for pair in pairs}) == len(pairs)
    assert len({pair["en"] for pair in pairs}) == len(pairs)
    assert all(set(pair) == {"group", "kn", "en"} for pair in pairs)
    models = []
    for spec in SPECS:
        if "repo" in spec:
            spec["url"] = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/tokenizer.json"
        path = download(spec, args.cache_dir, args.offline)
        model = measure(spec, path, pairs, args.cache_dir, flores)
        models.append(model)
        kn = sum(len(row["kn"]) for row in model["rows"])
        en = sum(len(row["en"]) for row in model["rows"])
        print(f"{model['name']:16} KN {kn:4} EN {en:3} ratio {kn/en:.3f} vocab {model['vocab']} failures {len(model['roundtripFailures'])}")
        f = model["flores"]
        print(f"  FLORES KN {f['kn']:6} EN {f['en']:5} ratio {f['kn']/f['en']:.3f} changed KN {f['knChanged']} EN {f['enChanged']}")
    study = dict(pairs=pairs, models=models,
                 flores=dict(pairs=len(flores["en"]), knWords=sum(len(line.split()) for line in flores["kn"]),
                             enWords=sum(len(line.split()) for line in flores["en"]),
                             url="https://github.com/facebookresearch/flores/tree/main/flores200",
                             artifactUrl=FLORES["url"], sha256=FLORES["sha256"],
                             split="devtest", languages=["kan_Knda", "eng_Latn"],
                             wordDefinition="Whitespace-separated fields, counted with Python str.split. These are not linguistic word boundaries.",
                             content="Only aggregate measurements are stored. Dataset text stays in the temporary download cache."),
                 method=dict(
        corpus="32 original aligned sentence pairs, written for this illustration. Translations preserve intended meaning; token counts also reflect wording choices.",
        groups={group: sum(pair["group"] == group for pair in pairs) for group in dict.fromkeys(pair["group"] for pair in pairs)},
        dependencies={"tiktoken": "0.11.0", "tokenizers": "0.21.4"},
        encoding="Raw strings, one sentence at a time. No chat template, padding, truncation, BOS or EOS tokens.",
        vocabulary="Number of registered token IDs, including special and added tokens. This can differ from the maximum token ID plus one.",
        ratio="Total Kannada tokens divided by total English tokens across the aligned pairs. This is an illustrative corpus, not a population estimate.",
        display="Token IDs are original. Spaces appear as ␠; incomplete UTF-8 tokens use <0xE0 0xB2> notation. Piece labels describe bytes rather than visual Kannada syllables.",
        corpusSha256=hashlib.sha256((HERE / "corpus.json").read_bytes()).hexdigest(),
    ))
    rendered = "window.STUDY = " + json.dumps(study, ensure_ascii=False, separators=(",", ":")) + ";\n"
    assert "\ufffd" not in rendered
    args.output.write_text(rendered)
    print(f"Wrote {args.output}: {len(pairs)} original pairs and 1012 FLORES pairs, {len(models)} tokenizers, {(len(pairs) + 1012) * len(models) * 2} round trips checked.")


if __name__ == "__main__":
    main()
