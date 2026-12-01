"""
The survey pack — coding open-ended responses against a codebook, and redacting them (written
for ISR's applied AI group, AI@ISR).

A small model is reasonable at proposing codes, and bad at staying inside the codebook, citing
real evidence and keeping track of thousands of rows. So the model proposes and the tools
verify and record: every code must exist in the codebook, every supporting quote must be an
exact substring of the response, and coding refuses text that still holds identifiers
("redacted first" — `packs.survey.require_redacted`, on by default).

Toolkits:
  codebook  load_codebook, record_codes, agreement, code_frequencies
  redact    scan_identifiers, redact_file

Turn one on with `/tools on codebook`. Install with `pip install 'saturn-agent[survey]'`.
"""

from tools.toolspec import Toolkit

TOOLKITS = {
    "codebook": Toolkit(
        "Codebook coding", "apply a codebook to open-ended responses, check agreement",
        pack="survey",
        prompt=("- Open-ended coding: read the codebook with load_codebook, then send your codes "
                "for each response to record_codes with a quote copied exactly from the "
                "response, using only codes in the codebook; agreement and frequencies come "
                "from agreement and code_frequencies."),
    ),
    "redact": Toolkit(
        "Redaction", "find and tag identifiers in survey text",
        pack="survey",
        prompt=("- Find identifiers with scan_identifiers and make a redacted copy with "
                "redact_file; never repeat an identifier in your answer."),
    ),
}

MODULES = ("codebook", "redact")
