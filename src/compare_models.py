
import torch

old_path = "models/bridgeguard_best.pth"
new_path = "models/bridgeguard_balanced_best.pth"

old = torch.load(old_path, map_location="cpu")
new = torch.load(new_path, map_location="cpu")

old_state = old["model_state_dict"]
new_state = new["model_state_dict"]

print("\n========== CHECKPOINT COMPARISON ==========")

print("Original epoch:", old.get("epoch", "Unknown"))
print("Balanced epoch:", new.get("epoch", "Unknown"))

print("Original validation loss:", old.get("val_loss", "Unknown"))
print("Balanced validation loss:", new.get("val_loss", "Unknown"))

same = True

for key in old_state:
    if not torch.equal(old_state[key], new_state[key]):
        same = False
        print("Different parameter:", key)

print("\nAre model weights identical?", same)

print("\nComparison completed!")
