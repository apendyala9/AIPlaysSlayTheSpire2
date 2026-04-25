import pyautogui


def moveAndClick(x, y):
    pyautogui.moveTo(x, y)
    pyautogui.click(x, y)



