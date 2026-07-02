# setup_shortcut.py - Convers JPG to ICO and creates a Windows Desktop shortcut
import os
from PIL import Image
import win32com.client

# Paths
current_dir = os.path.dirname(os.path.abspath(__file__))
jpg_path = r"C:\Users\Zery\.gemini\antigravity\brain\35a77135-2ac2-4c4e-9016-fe403d3a6c82\media__1782494287981.jpg"
ico_path = os.path.join(current_dir, "tv_icon.ico")
target_bat = os.path.join(current_dir, "run.bat")

print("1. Converting JPG image to ICO icon...")
if not os.path.exists(jpg_path):
    print(f"Error: Source image not found at {jpg_path}")
    exit(1)

try:
    img = Image.open(jpg_path)
    # Save as ICO with multiple standard Windows sizes
    img.save(ico_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (32, 32), (16, 16)])
    print(f"Success: Icon saved to {ico_path}")
except Exception as e:
    print(f"Error during icon conversion: {e}")
    exit(1)

print("\n2. Creating Windows Shortcuts...")
try:
    shell = win32com.client.Dispatch("WScript.Shell")
    
    # Get user's desktop path dynamically
    desktop_dir = shell.SpecialFolders("Desktop")
    shortcut_paths = [
        os.path.join(desktop_dir, "TradingView Debug.lnk"),
        os.path.join(current_dir, "TradingView Debug.lnk") # Backup in folder
    ]
    
    for path in shortcut_paths:
        shortcut = shell.CreateShortCut(path)
        shortcut.Targetpath = target_bat
        shortcut.WorkingDirectory = current_dir
        shortcut.IconLocation = ico_path
        shortcut.Description = "Launch TradingView Desktop with Remote Debugging (CDP) enabled."
        shortcut.save()
        print(f"Success: Shortcut created at {path}")
        
    print("\nAll tasks completed successfully!")
except Exception as e:
    print(f"Error creating shortcut: {e}")
    exit(1)
