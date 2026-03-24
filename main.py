import time
import psutil
import os
from ScreenRecord import takeScreenshot, boundBox
from WaitforIdle import wait_for_idle_state
import cv2

def main():
    # Check if "Slay the Spire 2" is running using psutil
    slay_process_found = False
    for proc in psutil.process_iter(['name']):
        try:
            proc_name = proc.info['name']
            if proc_name and "slaythespire2" in proc_name.lower():
                slay_process_found = True
                slay_process = proc
                print("Slay the Spire 2 is running.")
                break
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    if not slay_process_found:
        print("Slay the Spire 2 is NOT running.")

    while slay_process_found:
        wait_for_idle_state()
        #TODO: Take screenshot
        screenshot = takeScreenshot()
        #TODO: Process screenshot
        annotated_screenshot, boxes = boundBox(screenshot)
        print(f"Detected objects: {len(boxes)}")
        os.makedirs("Images", exist_ok=True)
        cv2.imwrite(f"Images/screenshot_{time.time()}.png", annotated_screenshot)
        #TODO: Process screenshot
        #TODO: Make a decision
        #TODO: Perform action
        if not slay_process.is_running():
            slay_process_found = False
            print("Slay the Spire 2 is NOT running.")
        time.sleep(1)

if __name__ == "__main__":
    main()