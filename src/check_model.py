
import torch

checkpoint = torch.load(
    "models/bridgeguard_balanced_best.pth",
    map_location="cpu"
)

print("\n========== MODEL CHECK ==========")

print("Saved epoch:", checkpoint["epoch"])
print("Validation loss:", checkpoint["val_loss"])

print("\nModel checkpoint keys:")

for key in checkpoint["model_state_dict"]:
    print(key)

print("\nModel inspection completed!")
