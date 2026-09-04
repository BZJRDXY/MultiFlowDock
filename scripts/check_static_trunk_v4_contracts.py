#!/usr/bin/env python3
from __future__ import annotations

"""Historical filename retained as an alias to the current V5 contracts.

New acceptance commands must invoke ``check_static_trunk_v5_contracts.py``.
"""

from check_static_trunk_v3_contracts import main


if __name__ == "__main__":
    main()
