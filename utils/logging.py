import os
import sys
from contextlib import contextmanager
from datetime import datetime

@contextmanager
def log_to_file(log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    original_stdout = sys.stdout
    with open(log_path, "w") as f:
        sys.stdout = f
        try:
            yield
        finally:
            sys.stdout = original_stdout
