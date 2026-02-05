import os
import shutil
import yaml

base_dir = r"c:\Users\Dr.console\Desktop\FlowerTeddy"
dataset_dir = os.path.join(base_dir, "dataset")

# Source directories (found from previous list_dir)
train_source = os.path.join(base_dir, "train-20260203T001312Z-3-001", "train")
valid_source = os.path.join(base_dir, "valid-20260203T001535Z-3-001", "valid")

# Destination directories
train_dest = os.path.join(dataset_dir, "train")
valid_dest = os.path.join(dataset_dir, "valid")

def setup_dataset():
    # Create dataset root
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)
        print(f"Created {dataset_dir}")

    # Move/Copy Train
    if os.path.exists(train_dest):
        print(f"Train destination {train_dest} already exists, skipping copy.")
    else:
        print(f"Copying train data from {train_source} to {train_dest}...")
        try:
            shutil.copytree(train_source, train_dest)
            print("Train data copied.")
        except Exception as e:
            print(f"Error copying train data: {e}")

    # Move/Copy Valid
    if os.path.exists(valid_dest):
        print(f"Valid destination {valid_dest} already exists, skipping copy.")
    else:
        print(f"Copying valid data from {valid_source} to {valid_dest}...")
        try:
            shutil.copytree(valid_source, valid_dest)
            print("Valid data copied.")
        except Exception as e:
            print(f"Error copying valid data: {e}")

    # Create dataset.yaml
    yaml_content = {
        "path": dataset_dir,
        "train": "train/images",
        "val": "valid/images",
        "names": {
            0: "flower",
            1: "teddy bear"
        }
    }
    
    yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f, sort_keys=False)
    print(f"Created {yaml_path}")

if __name__ == "__main__":
    setup_dataset()
