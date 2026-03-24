import time
import numpy as np
from ScreenRecord import takeScreenshot
import cv2

def wait_for_idle_state():
    prev = curr = None
    while True:
        curr = takeScreenshot()
        if prev is not None and curr is not None:
            difference = np.mean(cv2.absdiff(prev, curr))
            if difference < 2:  # tune this
                print("Idle state detected")
                return True
        prev = curr
        time.sleep(0.1)