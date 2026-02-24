import urllib.request
import re
import os

folder_id = "1ZAShdBc1dsDaYanVLQTASUOZbXbViSTU"
url = f"https://drive.google.com/drive/folders/{folder_id}"

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

print(f"Checking folder: {url}")
req = urllib.request.Request(url, headers=headers)
try:
    with urllib.request.urlopen(req) as response:
        html = response.read().decode('utf-8')
        
    # Search for labels.txt ID
    # Patterns for file IDs in GDrive HTML
    matches = re.findall(r'\["([^"]+\.txt)",[^,]*,"([^"]{25,})"', html)
    for name, fid in matches:
        print(f"Found file: {name} (ID: {fid})")
        if 'labels' in name.lower():
            print(f"Downloading {name}...")
            download_url = f"https://drive.google.com/uc?export=download&id={fid}"
            urllib.request.urlretrieve(download_url, name)
            print("Download successful.")
            
    # Search for images (just to count or list)
    image_matches = re.findall(r'\["([^"]+\.(?:jpg|jpeg|png))",[^,]*,"([^"]{25,})"', html)
    print(f"Found {len(image_matches)} images.")
    if len(image_matches) > 0:
        if not os.path.exists('images'):
            os.makedirs('images')
        for name, fid in image_matches[:5]: # Try a few
            print(f"Try downloading {name}...")
            download_url = f"https://drive.google.com/uc?export=download&id={fid}"
            urllib.request.urlretrieve(download_url, f"images/{name}")
            print(f"Downloaded {name}")

except Exception as e:
    print(f"Error: {e}")
