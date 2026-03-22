import os
import time
import numpy as np
from mss import mss
from typing import Optional


def takeScreenshot():
    # Images next to this script (not dependent on cwd when you run python)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "Images")
    os.makedirs(output_dir, exist_ok=True)

    with mss() as sct:
        while True:
            output_file = os.path.join(output_dir, "screenshot.png")
            # shot() writes the PNG itself; returns the path string
            sct.shot(output=output_file)

            # Sleep for 1 second
            time.sleep(1)

if __name__ == "__main__":
    takeScreenshot()