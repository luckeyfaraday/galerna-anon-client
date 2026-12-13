# Galerna Anon client

Mask personal information locally on the way to Claude Code or Codex, then restore recognized placeholders in the response. This is the first public client release for Linux and Windows. The release checks ran on Linux. macOS is untested.

[Guía en español](INSTALL.md) · [Downloads and SHA-256 checksums](https://github.com/luckeyfaraday/galerna-anon-client/releases/tag/v0.1.1) · [Model](https://huggingface.co/galerna/galerna-anon-1.0-8b) · [Evaluation and limits](https://huggingface.co/spaces/galerna/galerna-anon-writeup)

**Start with fictional data.** The proxy can miss names, paths, identifiers and context. It can merge people or restore the wrong text. Plaintext may reach the provider. The local mapping is reversible. For sensitive work, inspect a masked copy offline before deciding what to share.

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and the agent you intend to use. Run these commands in PowerShell or a Linux shell. The CPU option applies to PyTorch. The optional 8B model runs separately in Ollama.

```sh
uv tool install --python 3.12 --torch-backend cpu "https://github.com/luckeyfaraday/galerna-anon-client/releases/download/v0.1.1/galerna_anon-0.1.1-py3-none-any.whl"
galerna-anon setup
galerna-anon serve
```

If the command is missing, run `uv tool update-shell` and reopen the terminal. Setup downloads [GLiNER](https://huggingface.co/urchade/gliner_multi_pii-v1) and its backbone tokenizer. Allow several GB of disk space. Leave the local daemon running. In another terminal, enter a **trusted project directory** and check its status.

```sh
galerna-anon status
```

The expected result includes `"ok": true`. The default lightweight mode is `gliner`. The status command reads local configuration and does not send an agent request.

## Use a proxied session

Choose one command. Your agent needs its own sign-in. Provider charges and usage limits still apply.

```sh
galerna-anon run claude
galerna-anon run codex
galerna-anon run codex --api-key
```

The last command uses the OpenAI API route instead of ChatGPT sign-in. Arguments after `--` go to the agent. The launcher registers the current project and configures a local endpoint for that process. Ordinary agent launches, other network clients, web searches and tools with separate network access may bypass it. A running daemon alone does not establish that traffic is proxied.

## Use file tools through MCP

For Codex, add the following table once to `~/.codex/config.toml`, then restart Codex. On Windows, `~` denotes your user directory.

```toml
[mcp_servers.galerna-anon]
command = "galerna-anon"
args = ["mcp"]
startup_timeout_sec = 30
tool_timeout_sec = 900
```

For Claude Code, `galerna-anon install-claude` registers the MCP server and adds global session and prompt hooks. Back up `~/.claude.json` and `~/.claude/settings.json` first. The separate `galerna-anon install-codex` command adds hooks to `~/.codex/hooks.json`. It does not register MCP. These optional hooks can block prompts when the daemon is stopped. They are unnecessary for the launcher.

The MCP process uses its working directory to select the Git project root, or that directory itself outside Git. Start it in a dedicated project. With fictional files, try these tools in sequence.

1. `status` checks the local daemon. It cannot verify the agent’s network route.
2. `anonymize_file` reads a file in the project and returns masked text or a shadow copy under `.galerna-anon/shadow/`. File names and missed values may remain visible.
3. `vault_entities` lists placeholder metadata.
4. `restore_file` writes a draft containing placeholders to a **new** file inside the project. Verify restored values before using it.

MCP calls are explicit. Enabling them does not automatically proxy agent traffic. Exclude `.galerna-anon/` and restored drafts from version control and synchronization.

## Optional local 8B model

Install and start [Ollama](https://ollama.com/download) with enough memory for the model and context. Stop the daemon before changing the configuration. The smallest [GGUF](https://huggingface.co/galerna/galerna-anon-1.0-8b-GGUF) file is about 5.2 GB.

```sh
galerna-anon setup --model --quant Q4_K_M
galerna-anon serve
```

Check `galerna-anon status` in a second terminal. The default documents policy uses the 8B model selectively. For stricter routing, use `galerna-anon serve --policy strict` with the model configured. To temporarily use the lightweight mode, start with `galerna-anon serve --mode gliner`. The published 8B evaluation measures a separate test pipeline. It does not measure protection for live agent traffic.

## Local data and removal

- Use a single-user, trusted machine. The daemon listens on loopback port 8742. Never forward the port. File and vault operations require a user key. The provider proxy routes are accessible locally. Processes under your account can access your key, agent credentials and plaintext vaults.
- On Linux, settings live in `~/.config/galerna-anon` and data in `~/.local/share/galerna-anon` by default. Windows uses `%APPDATA%\galerna-anon` and `%LOCALAPPDATA%\galerna-anon`. Protect backups and keep request capture disabled. Avoid untrusted upstream or model URL overrides.
- Stop the daemon with Ctrl+C. From a project, `galerna-anon forget` deletes its mappings. This is irreversible. It leaves files, shadow copies, logs and model downloads on disk.
- To uninstall, remove any Galerna hooks and MCP entries you added, then run `uv tool uninstall galerna-anon`. Review local copies before deleting them.

## Source and terms

For local development, create a Python 3.12 environment, install `uv pip install --torch-backend cpu -e ".[dev]"` and run `python -m pytest` in that environment. Tests use fictional documents and local mock providers.

The [client license](LICENSE) permits free personal and internal business use and internal modifications. Redistribution and resale require separate permission. Model weights and third-party components have their own terms. This repository contains the local client only.
