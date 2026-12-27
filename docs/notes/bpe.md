# Byte-pair encoding

[Study §0.1](../study-plan.md#01-byte-pair-encoding) · [Build §0.1](../build-plan.md#01-byte-pair-encoding) ·
Code (CS336 A1): [`pretokenization.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/pretokenization.py),
[`bpe.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/bpe.py), [`tokenizer.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/tokenizer.py) ·
Tests: A1 `tests/test_train_bpe.py`, `tests/test_tokenizer.py` ·
Writeup: [A1 §2](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/writeup.md#2-byte-pair-encoding-tokenizer)

## Problem

Bytes are a closed 256-symbol vocabulary that can encode any text, but byte sequences are long, and
attention cost grows with sequence length. Word vocabularies are short but open-ended. BPE starts
from bytes and greedily merges the most frequent adjacent pair until the vocabulary reaches a target
size, so common strings become one token and anything else still falls back to bytes.

## Property

- Vocabulary size V trades sequence length against embedding and LM-head parameters (2·V·d untied).
- Compression (bytes per token) depends on the match between tokenizer data and text: it is a property
  of the pair, not of the tokenizer.
- Below 65,536 tokens every id fits in `uint16`, which halves the storage of the encoded corpus.

## Results

| Tokenizer | Train time | Peak memory | Longest token | Bytes/token on own data |
| --- | --- | --- | --- | --- |
| TinyStories, V = 10K | 90 s | 0.67 GB | " accomplishment" | 4.14 |
| OpenWebText, V = 32K | 33.8 min | 14.9 GB | 64-byte "ÃÂÃÂ…" mojibake | 4.51 |

- The TinyStories tokenizer on OWT text gets only 3.24 bytes/token (~39% more tokens).
- Pre-tokenization dominates training time: on a 5 MB TinyStories sample, the regex pass took 0.90 s on
  one core versus 0.67 s for all 9,743 merges.
- Encoding throughput went from 0.94 MB/s to about 3.3 MB/s per core with a per-pre-token cache, since
  repeated words skip the merge loop.

## What the implementation taught me

- The merge loop only became fast with an incremental pair-count index plus a heap for the best pair.
  Recounting all pairs after each merge is quadratic.
- OWT training ran out of memory with one chunk per core. ~100 MB chunks and 4 workers fit in 24 GB.
- Long tokens show the data, not the language: mojibake and runs of dashes in web text.
- `core.autocrlf=true` on Windows rewrote test fixtures with CRLF and broke the exact-match tests.
