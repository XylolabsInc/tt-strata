<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Changelog

## v0.1.5

- INTELLECT-4 uses its own prompt format and stops at its return token. Answers
  could previously run to the length limit after the model ended its turn.
- Muse-Glimmer-1.5-30B stops at its end-of-turn mark. The chat API also returns
  tool calls and separates commentary and reasoning from the answer.
- Mistral 5 Nano and Flash Preview (NemoChonk) use the Tekken v15 text chat
  format and separate thinking from the answer. Reasoning settings were
  previously in the wrong place.
- DeepSeek-V4.1-Flash-1214 uses the published chat template. Older stores without
  a template use the packaged copy, and new stores include it. Tool arguments
  in chat history can be sent as JSON strings.
- Malformed chat requests and prompts that leave no room for an answer return
  HTTP 400.

Download the bundle again to get the updated runner.
