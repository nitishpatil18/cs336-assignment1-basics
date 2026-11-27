from collections import Counter, defaultdict

corpus = "low low low low low lower lower widest widest widest newest newest newest newest newest newest"

import regex as re
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
words = re.findall(PAT, corpus)

print(words)

word_counts = Counter(words)
print(word_counts)

def word_to_byte_tuple(word: str) -> tuple[bytes, ...]:
    utf8_bytes = word.encode("utf-8")
    return tuple(bytes([b]) for b in utf8_bytes)

print(word_to_byte_tuple("low"))

byte_word_counts = {word_to_byte_tuple(word): count for word, count in word_counts.items()}
print(byte_word_counts)

def count_pairs(byte_word_counts: dict) -> dict:
    pair_counts = defaultdict(int)
    for word, count in byte_word_counts.items():
        for pair in zip(word, word[1:]):
            pair_counts[pair] += count
    return pair_counts

pair_counts = count_pairs(byte_word_counts)
print(pair_counts)

best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
print(best_pair)

def merge_word(word: tuple, pair: tuple, new_token: bytes) -> tuple:
    new_word = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and word[i] == pair[0] and word[i + 1] == pair[1]:
            new_word.append(new_token)
            i += 2
        else:
            new_word.append(word[i])
            i += 1
    return tuple(new_word)

print(merge_word((b'l', b'o', b'w', b'o', b'w'), (b'o', b'w'), b'ow'))

new_byte_word_counts = {merge_word(word, best_pair, b'st'): count for word, count in byte_word_counts.items()}
print(new_byte_word_counts)

merges = []
current_counts = byte_word_counts

for _ in range(6):
    pair_counts = count_pairs(current_counts)
    best_pair = max(pair_counts, key= lambda pair: (pair_counts[pair], pair))
    new_token = best_pair[0] + best_pair[1]
    current_counts = {merge_word(word, best_pair, new_token): count for word, count in current_counts.items()}
    merges.append(best_pair)

print(merges)

doc_corpus = "the cat sat<|endoftext|>the dog ran"
chunks = re.split(re.escape("<|endoftext|>"), doc_corpus)
print(chunks)

all_pretokens = []
for chunk in chunks:
    all_pretokens.extend(re.findall(PAT, chunk))
print(all_pretokens)