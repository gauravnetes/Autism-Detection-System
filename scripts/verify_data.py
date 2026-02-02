import numpy as np
import os

folder = "extra_data"
print(f"{'FILENAME':<30} | {'SHAPE':<15} | {'STATUS'}")
print("-" * 60)

for f in os.listdir(folder):
    if f.endswith(".npy"):
        path = os.path.join(folder, f)
        try:
            data = np.load(path)
            status = "✅ Valid" if data.shape[0] > 10 else "❌ CORRUPT/EMPTY"
            print(f"{f:<30} | {str(data.shape):<15} | {status}")
        except:
            print(f"{f:<30} | ERROR           | ❌ Invalid File")