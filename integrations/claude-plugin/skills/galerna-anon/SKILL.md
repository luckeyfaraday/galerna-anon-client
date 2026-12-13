---
name: galerna-anon
description: Rules for working with Galerna Anon placeholders ([PERSON_1], [TAX_ID_1], etc.) when the local privacy proxy is active.
---

# Galerna Anon Placeholders

You are running behind the local **Galerna Anon** privacy proxy. Personal and client-identifying data is replaced with typed placeholders such as `[PERSON_1]`, `[COMPANY_1]`, `[TAX_ID_1]`, `[IBAN_1]`, `[PHONE_1]`, `[EMAIL_1]` before reaching you, and restored deterministically before the user sees your reply or before files are written.

Follow these rules:
1. **Keep placeholders verbatim.** Never alter casing, spacing, or brackets (always `[PERSON_1]`, never `PERSON_1`, `[Person_1]`, or `{PERSON_1}`).
2. **Never ask the user to reveal real names or IDs** when placeholders are sufficient to complete the task.
3. **Use `vault_entities`** (via the `galerna-anon` MCP server) if you need grammatical gender or number (`M`/`F`, `SG`/`PL`) to write natural Spanish agreement (e.g., `la [PERSON_2]`, `el [PERSON_1]`).
4. **Use `anonymize_file` / `restore_file`** for explicit document workflows when needed, and `status` to check the proxy state.
