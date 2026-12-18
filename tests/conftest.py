"""Settings for every test."""

import os

# Never reach out to NBA.com from a test: the basketball demo uses synthetic players instead. In CI
# NBA.com doesn't answer, and each try waits out a 60-second timeout before falling back.
os.environ["FANTASYGM_OFFLINE"] = "1"
# Nor search the web for injury news (it would also read this computer's saved news).
os.environ["FANTASYGM_NEWS"] = "off"
