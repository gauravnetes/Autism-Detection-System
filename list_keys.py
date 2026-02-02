import torch

filename = 'best_diagnostic_model.pth'

print(f"--- LAYERS IN {filename} ---")
try:
    state_dict = torch.load(filename, map_location='cpu')
    for key in state_dict.keys():
        print(key)
except Exception as e:
    print(e)