# New Nepali text

Local check on the Mac with `uv run --frozen`. No GPU and no server. The text is not in this repository.

**Source.** NVIDIA `Nemotron-Pretraining-Indic-Specialized-v1`, Nepali `ne-Deva-IN`, snapshot `72d7d77ab56569cf0a09069542df42d0a39c6185`, file `train-00000-of-05958.parquet`. Every row is `Nemotron-Pretraining-Wiki-Rewrite`: English text rewritten into Nepali by Qwen3-30B-A3B. Licence on the rows is CC BY-SA 4.0 and GFDL.

**Date range.** The shard has no document date. The local file is dated 2026-11-16.

**Lines.** 786,633 lines with at least one whitespace word, from 29,357 rows. A line is one newline-separated piece of a row.

Each line is encoded on its own. Tokens per whitespace word is the mean, across lines, of that line’s token count divided by `len(line.split())`. The 95% interval resamples lines (10,000 draws, seed `20261104`), using the same percentile indexes as the other reports in this repo. Round-trip failures are lines where `decode(encode(x)) != x`, with no special token added. Hugging Face tokenizers treat a literal special-token string as ordinary text, matching tiktoken `encode_ordinary`.

| Tokenizer | Tokens per whitespace word | Round-trip failures |
|---|---:|---:|
| ancoda-64k | 2.3453 [2.3407, 2.3499] | 0 |
| yak-64k-v1 | 2.3299 [2.3254, 2.3346] | 0 |
| yak-64k-v2.0 | 2.3521 [2.3475, 2.3567] | 0 |
| sidskarki-64k | 2.3429 [2.3377, 2.3481] | 157,133 |
| GPT-4o (`o200k_base`) | 2.4201 [2.4166, 2.4237] | 0 |

All 157,133 sidskarki-64k failures differ from the source line only by spaces.

ancoda-64k is `artifacts/tokenizers/m8/ancoda-64k` (tokenizer.json sha256 `c9ee0986bcb249109371b696f7004e8b664a6533539150bc92f9babe2435013e`). A combining mark is Unicode general category Mn, Mc, or Me. A protected unit is a covered unit from `artifacts/inventory/covered_64k_3pct.json`, or a single code point in U+0900–U+097F, U+200C, or U+200D. A split is a token boundary strictly inside that span.

| ancoda-64k check | Count |
|---|---:|
| Tokens that begin with a combining mark | 1,985 |
| Splits inside a protected unit | 0 |

Those 1,985 tokens are out of 25,917,750.

The prediction in [`PREDICTION_NEW_TEXT.md`](PREDICTION_NEW_TEXT.md) expected the FLORES+ Nepali order and no mark-initial tokens. On this line mean, yak-64k-v1 is below ancoda-64k (the intervals do not overlap), sidskarki-64k overlaps ancoda-64k, and 1,985 tokens begin with a combining mark. Round-trip and protected-unit splits match the prediction: failures only for sidskarki-64k, and zero protected-unit splits.

## Diagnostics (exploratory, run after the pre-registered check)

Same 786,633 lines and the same five tokenizers. Intervals still resample lines, 10,000 draws, seed `20261104`.

### Corpus ratio

The line mean above gives every line the same weight. The fertility used in the paper is total tokens divided by total whitespace words.

| Tokenizer | Line mean | Corpus ratio |
|---|---:|---:|
| ancoda-64k | 2.3453 [2.3407, 2.3499] | 1.9499 [1.9484, 1.9515] |
| yak-64k-v1 | 2.3299 [2.3254, 2.3346] | 1.9417 [1.9402, 1.9433] |
| yak-64k-v2.0 | 2.3521 [2.3475, 2.3567] | 1.9630 [1.9615, 1.9646] |
| sidskarki-64k | 2.3429 [2.3377, 2.3481] | 1.8525 [1.8510, 1.8541] |
| GPT-4o (`o200k_base`) | 2.4201 [2.4166, 2.4237] | 2.2720 [2.2706, 2.2734] |

### Character mix

A Devanagari letter or mark is a character in U+0900–U+097F whose general category starts with L or M. Digits are any Nd, so ASCII digits and Devanagari digits are both digits. Latin is a letter whose Unicode name starts with LATIN. Punctuation is any character whose category starts with P. The shares below are of all 81,961,106 characters.

| Class | Characters | Share |
|---|---:|---:|
| Devanagari letters and marks | 47,383,384 | 57.81% |
| Whitespace | 13,031,547 | 15.90% |
| Latin letters | 11,763,708 | 14.35% |
| Punctuation | 4,786,302 | 5.84% |
| Digits | 3,398,335 | 4.15% |
| Other | 1,597,830 | 1.95% |

Of the 68,929,559 non-whitespace characters, Devanagari letters and marks are 68.74%, Latin letters 17.07%, punctuation 6.94%, digits 4.93%, and other 2.32%.

### Lines that are at least 90% Devanagari

A line is kept when at least 90% of its non-whitespace characters are Devanagari letters or marks. That is 106,765 lines.

| Tokenizer | Line mean | Corpus ratio | Round-trip failures |
|---|---:|---:|---:|
| ancoda-64k | 1.6694 [1.6671, 1.6717] | 1.6273 [1.6257, 1.6288] | 0 |
| yak-64k-v1 | 1.6910 [1.6885, 1.6934] | 1.6395 [1.6380, 1.6411] | 0 |
| yak-64k-v2.0 | 1.7013 [1.6989, 1.7037] | 1.6537 [1.6521, 1.6552] | 0 |
| sidskarki-64k | 1.5614 [1.5593, 1.5635] | 1.5267 [1.5253, 1.5282] | 11,647 |
| GPT-4o (`o200k_base`) | 2.5145 [2.5112, 2.5177] | 2.4380 [2.4360, 2.4400] | 0 |

On these lines the order is sidskarki-64k, then ancoda-64k, then yak-64k-v1, then yak-64k-v2.0, then GPT-4o. The intervals do not overlap.

### Paired differences

Each difference is ancoda-64k minus the other tokenizer, on the same resampled lines. A negative number means ancoda-64k uses fewer tokens.

| Comparison | Line-mean difference | Corpus-ratio difference |
|---|---:|---:|
| ancoda − yak-64k-v1 | +0.0154 [+0.0150, +0.0157] | +0.0082 [+0.0080, +0.0084] |
| ancoda − yak-64k-v2.0 | −0.0068 [−0.0071, −0.0065] | −0.0131 [−0.0133, −0.0129] |
| ancoda − sidskarki-64k | +0.0024 [+0.0007, +0.0041] | +0.0974 [+0.0966, +0.0982] |
| ancoda − GPT-4o | −0.0748 [−0.0767, −0.0730] | −0.3221 [−0.3236, −0.3205] |

On the 106,765 Devanagari lines:

| Comparison | Line-mean difference | Corpus-ratio difference |
|---|---:|---:|
| ancoda − yak-64k-v1 | −0.0216 [−0.0223, −0.0208] | −0.0123 [−0.0126, −0.0119] |
| ancoda − yak-64k-v2.0 | −0.0319 [−0.0324, −0.0314] | −0.0264 [−0.0267, −0.0261] |
| ancoda − sidskarki-64k | +0.1080 [+0.1068, +0.1092] | +0.1005 [+0.0997, +0.1013] |
| ancoda − GPT-4o | −0.8451 [−0.8470, −0.8431] | −0.8108 [−0.8121, −0.8095] |

Every interval excludes zero.

### Mark-initial tokens

The 1,985 mark-initial tokens are 15 distinct strings, so the list below is the full set rather than a top 20 cut. Every one begins inside an uncovered unit. None begins inside a covered unit.

The character immediately before the token is a Devanagari mark in 956 cases, a letter of another script in 733, a Devanagari letter in 223, a Latin letter in 51, punctuation in 13, a digit in 7, and something else in 2. None is at the start of a line.

The unit that contains the token is a Devanagari letter plus marks in 1,173 cases, a mix that includes a letter of another script in 788, and a mark sequence with no letter in 24. The common cases are a rare uncovered stack, where the token starts on a later mark, and a Devanagari mark written on a letter from another script. They are not splits of a protected unit.

| Count | Token | Usual preceding character |
|---:|---|---|
| 394 | U+093E ा | U+0941 ु (114) |
| 359 | U+0947 े | U+0AAF ય (304) |
| 328 | U+093F ि | U+093F ि (49) |
| 233 | U+094B ो | U+094B ो (92) |
| 156 | U+094D ् | U+043C м (37) |
| 118 | U+0941 ु | U+094B ो (29) |
| 84 | U+0948 ै | U+094B ो (17) |
| 68 | U+094C ौ | U+094C ौ (33) |
| 62 | U+0901 ँ | U+094C ौ (52) |
| 56 | U+0902 ं | U+0948 ै (30) |
| 51 | U+0949 ॉ | U+092D भ (51) |
| 48 | U+0940 ी | U+09AE ম (23) |
| 18 | U+093C ़ | U+093E ा (10) |
| 8 | U+0942 ू | U+006E n (4) |
| 2 | U+0943 ृ | U+09A4 ত (1) |
