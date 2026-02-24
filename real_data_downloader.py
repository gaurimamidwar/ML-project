import gdown
import os

url = 'https://drive.google.com/drive/folders/1ZAShdBc1dsDaYanVLQTASUOZbXbViSTU'
output = '.'

print(f"Downloading from {url}...")
gdown.download_folder(url, output=output, quiet=False, use_cookies=False)
print("Download complete.")
