import os

def check():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_dir = os.path.join(base_dir, "images")
    labels_file = os.path.join(base_dir, "labels.txt")
    
    print("--- Project Setup Check ---")
    print(f"Project Directory: {base_dir}")
    
    if os.path.exists(labels_file):
        print(f"[OK] labels.txt found.")
    else:
        print(f"[MISSING] labels.txt NOT found. Please place it in {base_dir}")
        
    if os.path.exists(img_dir):
        files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if len(files) > 0:
            print(f"[OK] images/ folder found with {len(files)} images.")
        else:
            print(f"[EMPTY] images/ folder is empty. Please place your .jpg files in {img_dir}")
    else:
        print(f"[MISSING] images/ folder NOT found. Please create it in {base_dir}")
        
    if os.path.exists(labels_file) and os.path.exists(img_dir) and len(os.listdir(img_dir)) > 0:
        print("\n✅ Everything looks ready! You can run 'python train.py' now.")
    else:
        print("\n❌ Training cannot start yet. Please follow the instructions above.")

if __name__ == "__main__":
    check()
