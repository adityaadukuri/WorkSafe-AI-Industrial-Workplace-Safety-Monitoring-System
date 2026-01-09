import os
import pandas as pd

BASE_PATH = "data/mobifall"

subjects = sorted([d for d in os.listdir(BASE_PATH) if d.startswith("sub")])
subject = subjects[0]

print("Inspecting subject:", subject)

falls_path = os.path.join(BASE_PATH, subject, "FALLS")
fall_types = os.listdir(falls_path)

print("\nFall types:")
for ft in fall_types:
    print(" ", ft)

# Inspect first fall type
ftype = fall_types[0]
ftype_path = os.path.join(falls_path, ftype)
files = os.listdir(ftype_path)

print(f"\nFiles inside FALLS/{ftype}:")
for f in files:
    print(" ", f)

# Try reading first data file
for f in files:
    if f.endswith(".csv") or f.endswith(".txt"):
        print("\nInspecting file:", f)
        path = os.path.join(ftype_path, f)
        try:
            df = pd.read_csv(path)
            print(df.head())
            print("\nColumns:", df.columns)
        except Exception as e:
            print("Failed to read:", e)
        break
