import re
import matplotlib.pyplot as plt

steps, train_losses, val_losses = [], [], []

with open("train_log.txt") as f:
    for line in f:
        match = re.match(
            r"step\s+(\d+) \| lr [\d.e+-]+ \| train_loss ([\d.]+) \| val_loss ([\d.]+)",
            line,
        )
        if match:
            steps.append(int(match.group(1)))
            train_losses.append(float(match.group(2)))
            val_losses.append(float(match.group(3)))

plt.figure(figsize=(8, 5))
plt.plot(steps, train_losses, label="train loss")
plt.plot(steps, val_losses, label="val loss")
plt.xlabel("step")
plt.ylabel("loss")
plt.title("TinyStories training loss (batch_size=32, d_model=512, 4 layers)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("loss_curve.png", dpi=150)
print(f"parsed {len(steps)} points, saved to loss_curve.png")

