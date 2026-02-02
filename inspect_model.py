import torch

files = ['best_diagnostic_model.pth']

print("--- MODEL ARCHITECTURE INSPECTOR ---")
for f in files:
    try:
        print(f"\n📄 Analyzing file: {f}")
        # Load the weights
        state_dict = torch.load(f, map_location='cpu')
        
        # Print the shape of the first few layers and the final layer
        keys = list(state_dict.keys())
        print(f"   • Total Layers: {len(keys)}")
        
        # Check first Convolution layer (input shape)
        if 'conv1.weight' in state_dict:
            print(f"   • Conv1 Weights: {state_dict['conv1.weight'].shape}")
            # Shape format: [Out_Channels, In_Channels, Kernel_H, Kernel_W]
            
        # Check first Linear layer (flatten size)
        # We look for the first weight starting with 'fc' or 'linear'
        fc_keys = [k for k in keys if 'fc' in k or 'linear' in k or 'classifier' in k]
        if fc_keys:
            first_fc = fc_keys[0]
            print(f"   • First Linear Layer ({first_fc}): {state_dict[first_fc].shape}")
            # Shape format: [Out_Features, In_Features]
            
        # Check Output layer
        last_key = keys[-2] if 'bias' in keys[-1] else keys[-1]
        print(f"   • Output Layer ({last_key}): {state_dict[last_key].shape}")

    except FileNotFoundError:
        print(f"   ❌ File not found: {f}")
    except Exception as e:
        print(f"   ❌ Error reading file: {e}")