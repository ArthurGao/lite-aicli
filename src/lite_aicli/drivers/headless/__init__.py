"""Drivers for CLIs run in their headless, non-interactive mode (design §5.4, A5): Codex
(`codex exec --json`) and Gemini CLI (`gemini -p -o stream-json`). One process per request, the
whole request as one text prompt on stdin, tool calls written as text and read back."""
