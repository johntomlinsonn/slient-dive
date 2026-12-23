# Loop: Dock app

Step 12 · Codex · running

Build a downloadable Dock app with provider settings and explicit activation.
Check the Python suite, build, verify the extracted signature and run an isolated
startup test through reader loading. All must exit zero. Three attempts.
Scope covers macOS packaging, app integration, tests and docs. A person checks
camera permissions, planner accounts and real actions.

## Attempts

1. The sandbox aborted the Torch import. The suite outside it passed (1,162 passed, one skipped). Initial setup stopped on Bash reading an ellipsis as part of a variable name.
2. ASCII progress messages fixed setup. All upstream archives and base weights matched their digests. The reader and tracker loaded with an empty app data folder using the existing uv cache. The native test caught implicit window sizing. After setting the size, the test expected two independent flags in reverse order. Corrected the assertion.
3. Native checks passed for settings, provider choices, mode, menu and stopping a test process. On Apple silicon macOS 27, macos/check.sh verified the extracted signature, plist and reader. The panel dry run declined a synthetic blank video as expected. PyAV and OpenCV warned of duplicate FFmpeg classes and macOS logged a sandbox extension warning during replay.

## Result

Passed the automated checks. The reproducible check is in macos/check.sh. No Apple Developer ID available. Camera, Dock gestures, permission prompts, external planner accounts and real actions still need a person.
