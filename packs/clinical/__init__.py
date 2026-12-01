"""
The clinical pack — understanding clinical data extracts safely (written for DOCTR, Michigan
Medicine's Data Office for Clinical & Translational Research).

After a DataDirect or custom extract is downloaded, a researcher has to work out what each
column is, check what is missing or malformed, and keep PHI out of places it should not go.
These tools make mistakes harder, not easier: no identifier value is echoed into the model's
context or the trace (packs/_common/identifiers.py), every claim about the data is computed,
and a folder can be checked against the data classes the user's config approves.

No tool here decides that a data set is de-identified: that belongs to the IRB and the Data
Office, and every PHI result says so.

Toolkits:
  extract    profile_extract, data_dictionary
  phiscan    phi_scan — Safe Harbor identifier categories, found / not found / not checkable
  dataguard  check_location — is a folder approved for phi / limited / deidentified data
             (and packs/clinical/guard_hook.py: a before-write hook that enforces it)

Config (config.yaml):
  packs:
    clinical:
      approved_dirs: {phi: [], limited: [], deidentified: []}
      mrn_pattern: ""        # a regex for this site's MRNs, e.g. '\\b\\d{9}\\b'
      account_pattern: ""

Turn one on with `/tools on extract`. Install with `pip install 'saturn-agent[clinical]'`.
"""

from tools.toolspec import Toolkit

TOOLKITS = {
    "extract": Toolkit(
        "Clinical extracts", "profile an extract, write its data dictionary",
        pack="clinical",
        prompt=("- What a clinical data file contains comes from profile_extract and "
                "data_dictionary; never guess what a column means, and never repeat a value "
                "from a withheld column."),
    ),
    "phiscan": Toolkit(
        "PHI scan", "find Safe Harbor identifiers in a file",
        pack="clinical",
        prompt=("- Before clinical data is shared or moved, run phi_scan; report categories "
                "and counts, never the values, and never call a file de-identified."),
    ),
    "dataguard": Toolkit(
        "Data location", "check a folder is approved for a data class",
        pack="clinical",
        prompt="- Before clinical data is saved anywhere, check the folder with check_location.",
    ),
}

MODULES = ("extract", "phiscan", "dataguard")
