# Prediction — new Nepali text

Written before encoding the local shard. The text is not in this repository.

The folder is the Nepali portion of NVIDIA Nemotron-Pretraining-Indic-Specialized-v1, snapshot `72d7d77ab56569cf0a09069542df42d0a39c6185`, file `data/ne-Deva-IN/train-00000-of-05958.parquet`. Every row is an English Wikipedia-style passage rewritten into Nepali (`Nemotron-Pretraining-Wiki-Rewrite`, Qwen3-30B-A3B). The file has no document dates. It was saved locally on 2026-11-16. It was not part of the training mix.

Each non-empty line is encoded on its own. Tokens per whitespace word is the mean, across lines, of that line’s tokens divided by its whitespace words. The interval resamples lines.

Prediction, from the published FLORES+ Nepali order, not from this file:

- sidskarki-64k lowest, then ancoda-64k, then yak-64k-v1, then yak-64k-v2.0. GPT-4o (`o200k_base`) well above those four. On FLORES+ Nepali the same builds are about 1.37, 1.45, 1.46, 1.47 and 2.32.
- Round-trip failures: none for ancoda-64k, either Yak build, or GPT-4o. Some for sidskarki-64k.
- ancoda-64k: no token begins with a combining mark, and no token boundary falls inside a protected unit.
