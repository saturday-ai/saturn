"""
The neuro pack — activity, sleep and behavior data (written for the Michigan Neuroscience
Institute's member labs).

Standard definitions (sleep = 5 or more minutes without activity), simple but error-prone
arithmetic over large files, and results a lab will want to reproduce: a small model asked
"how much did the flies sleep at night?" will guess, so these tools compute.

Toolkits:
  flysleep  read_dam, sleep_summary, sleep_table, periodogram — TriKinetics DAM monitor files
  tracking  tracking_summary — DeepLabCut CSVs: distance, speed, time in a region

Turn one on with `/tools on flysleep`. Install with `pip install 'saturn-agent[neuro]'`.
"""

from tools.toolspec import Toolkit

TOOLKITS = {
    "flysleep": Toolkit(
        "Fly sleep", "DAM activity files: sleep, bouts, rhythms",
        pack="neuro",
        prompt=("- DAM activity files: read_dam checks the file; sleep and bout numbers come "
                "from sleep_summary (sleep_table saves them) and rhythms from periodogram, "
                "never your own counting; say which channels were excluded and why."),
    ),
    "tracking": Toolkit(
        "Tracking", "DeepLabCut output: distance, speed, time in a region",
        pack="neuro",
        prompt=("- Distances, speeds and time in a region from pose-tracking files come from "
                "tracking_summary, never your own arithmetic."),
    ),
}

MODULES = ("flysleep", "tracking")
