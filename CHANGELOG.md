# Changelog

## 0.3.0

- Added 1024/2048-token GPU configurations and gradient checkpointing.
- Added fast byte-level BPE tokenizer backend trained from local corpus files.
- Added large-corpus download/sharding/audit workflow and a dataset source register.
- Added OASST1 Russian dialogue import, validation, packing and SFT training.
- Added assistant-only target masking and SFT resume support.
- Added interactive terminal chat and a Colab training notebook.
- Added GitHub upload helper for the case where connector write permission is unavailable.

## v0.3.1 — conversational baseline

- Added a small original Russian starter dialogue set for greetings, small talk and simple explanations.
- Improved chat history trimming: old exchanges are removed in complete user/assistant turns.
- Preserved system and role markers when a single user message exceeds the context window.
- Shortened the default generation length and clarified that this stage focuses on conversation, not code generation.
- Added chat prompt and response-cleanup tests.

The starter dialogues are only a smoke-test seed; real conversational quality requires substantial pretraining and much larger, carefully reviewed dialogue datasets.
