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
