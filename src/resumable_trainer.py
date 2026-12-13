"""
resumable_trainer.py: the old name of ``perennial``.

The toolkit was renamed to Perennial in 0.3.0. Code written against the old
name keeps working unchanged:

    from resumable_trainer import CheckpointedTrainer, run_sweep, save_atomic

After the import, ``resumable_trainer`` IS the module ``perennial`` (the same
object, not a copy), so every name, ``__version__`` and anything a test
replaces on one of the two (for example ``_clock``) is seen under both names.
New code should write ``from perennial import ...``.
"""
import sys

import perennial
from perennial import *  # noqa: F401,F403  (lets editors and linters see the public names)
from perennial import __version__, _clock  # noqa: F401

sys.modules[__name__] = perennial
