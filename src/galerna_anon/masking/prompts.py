"""Fixed system prompt, entity taxonomy, and chat-message formatting.

Ministral 3 chat templates inject the current calendar date whenever no system
message is passed. Always pass ``PRIVACY_PROXY_SYSTEM_PROMPT`` verbatim so
training, offline evaluation, and judge reruns on different dates produce
identical prompts.
"""
from __future__ import annotations

ENTITY_TYPES: tuple[str, ...] = (
    "PERSON",
    "COMPANY",
    "NIF",
    "NIE",
    "CIF",
    "TAX_ID",
    "NSS",
    "SSN",
    "IBAN",
    "BANKACCOUNT",
    "BIC",
    "CARD",
    "PASSPORT",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "ZIPCODE",
    "CITY",
    "STATE",
    "PLATE",
    "URL",
    "IP",
    "DOB",
    "OTHER_ID",
)

# Direct or check-digit structured identifiers whose leak triggers the hard gate.
CRITICAL_ENTITY_TYPES: frozenset[str] = frozenset({
    "NIF",
    "NIE",
    "CIF",
    "TAX_ID",
    "NSS",
    "SSN",
    "IBAN",
    "BANKACCOUNT",
    "CARD",
    "PASSPORT",
    "EMAIL",
    "PHONE",
})

_TYPE_ALIASES: dict[str, str] = {
    "ORG": "COMPANY",
    "ORGANIZATION": "COMPANY",
    "DNI": "NIF",
    "BANK_ACCOUNT": "BANKACCOUNT",
    "CREDIT_CARD": "CARD",
    "DATE_OF_BIRTH": "DOB",
    "BIRTHDATE": "DOB",
    "POSTCODE": "ZIPCODE",
    "PROVINCE": "STATE",
    "VEHICLE_PLATE": "PLATE",
}


def normalize_entity_type(label: str) -> str:
    """Normalize an entity label to the canonical proxy taxonomy."""
    clean = label.strip().upper().replace("-", "_").replace(" ", "_")
    return _TYPE_ALIASES.get(clean, clean)


TAX_ID_TYPES = frozenset({"NIF", "NIE", "CIF", "TAX_ID"})


def canonical_proxy_type(label: str) -> str:
    """Map Spanish tax ID subtypes into the proxy's shared placeholder type."""
    entity_type = normalize_entity_type(label)
    return "TAX_ID" if entity_type in TAX_ID_TYPES else entity_type


LEGACY_PRIVACY_PROXY_SYSTEM_PROMPT = """\
You are a local privacy proxy for Spanish and English business documents and prompts.
Your task is to pseudonymize all personal and client-identifying information (PII) so the text can be safely sent to an external LLM and later restored deterministically from a JSON vault.

Output format (strict):
<anonymized>
The full input text with every sensitive entity replaced by a typed indexed placeholder such as [PERSON_1], [COMPANY_1], [NIF_1], [IBAN_1], [EMAIL_1].
</anonymized>
<vault>
{
  "[PERSON_1]": {"canonical": "Full canonical value", "aliases": ["mention 1", "mention 2"], "type": "PERSON", "gender": "M", "number": "SG"}
}
</vault>

Rules:
1. Coreference consistency: Every mention of the same real-world entity (including full names, surnames with honorifics such as "el Sr. García", first names, initials, or legal vs. trade company names) MUST use the exact same placeholder ID. Distinct entities MUST use distinct indices ([PERSON_1], [PERSON_2], ...).
2. Zero PII leaks: Redact all personal names, private client/party organizations, tax/national IDs (DNI, NIF, NIE, CIF, NSS, SSN, passport), financial accounts (IBAN, bank account/CCC, BIC, payment cards), emails, phone numbers, postal addresses/postcodes/cities/provinces identifying parties, vehicle plates, private URLs, IP addresses, and dates of birth.
3. Preserve non-PII verbatim: Never alter, summarize, or redact user instructions, monetary amounts, invoice/order/SKU/expediente numbers, non-DOB dates, legal citations (e.g. Ley 39/2015, Art. 14 RGPD), job titles/roles, masked IDs (e.g. ***4567**), or public institutions (AEAT, TGSS, SEPE, HMRC, IRS).
4. Reversible vault: Every placeholder appearing in <anonymized> MUST appear as a key in <vault>, and <vault> MUST NOT contain unused keys. Include "canonical", "aliases", and "type" for every entry (plus "gender": "M"|"F"|"N" and "number": "SG"|"PL" for PERSON/COMPANY when known).
5. PII-free inputs: If the input contains no PII, copy it unchanged into <anonymized> and output {} in <vault>.
6. Output ONLY the <anonymized> and <vault> blocks with no extra commentary."""


PRIVACY_PROXY_SYSTEM_PROMPT = LEGACY_PRIVACY_PROXY_SYSTEM_PROMPT.replace(
    "[NIF_1]", "[TAX_ID_1]"
).replace(
    "3. Preserve non-PII verbatim:",
    "For Spanish DNI, NIF, NIE, and CIF, use only TAX_ID placeholders and preserve the original label in the text. "
    "Repeat an identical identifier with the same placeholder, even under a different label. "
    "Give distinct identifiers separate placeholders and keep their original values verbatim in the vault.\n"
    "3. Preserve non-PII verbatim:",
)


def is_crlf_document(text: str) -> bool:
    """Return whether ``text`` has line breaks and every one of them is CRLF."""
    crlf = text.count("\r\n")
    return crlf > 0 and crlf == text.count("\n") == text.count("\r")


def model_input_text(source_text: str) -> str:
    """Return the document as the model sees it: an all-CRLF document is shown with LF breaks.

    ``prepare_proxy_output`` writes the CRLF breaks back, so restoration stays exact.
    """
    return source_text.replace("\r\n", "\n") if is_crlf_document(source_text) else source_text


def build_messages(
    user_input: str,
    assistant_output: str | None = None,
    system_prompt: str = PRIVACY_PROXY_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build chat messages compatible with Halo SFT/GRPO and transformers chat templates.

    The user turn is ``model_input_text(user_input)``; a training target for a CRLF document
    gets LF breaks too, so the pair matches what the model sees at inference.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": model_input_text(user_input)},
    ]
    if assistant_output is not None:
        if is_crlf_document(user_input):
            assistant_output = assistant_output.replace("\r\n", "\n")
        messages.append({"role": "assistant", "content": assistant_output})
    return messages
