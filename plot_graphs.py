import matplotlib.pyplot as plt

# 👉 Approx values (based on your training logs)
train_acc = [0.80, 0.86, 0.87, 0.88, 0.88, 0.92, 0.92, 0.96, 0.95, 0.94]
val_acc   = [0.98, 0.97, 0.97, 0.94, 0.94, 0.95, 0.95, 0.93, 0.94, 0.95]

train_loss = [0.50, 0.38, 0.32, 0.29, 0.30, 0.18, 0.23, 0.15, 0.14, 0.17]
val_loss   = [0.15, 0.13, 0.11, 0.13, 0.12, 0.10, 0.12, 0.13, 0.12, 0.13]

# Accuracy graph
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(train_acc, marker='o', label='Train Accuracy')
plt.plot(val_acc, marker='o', label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss graph
plt.subplot(1,2,2)
plt.plot(train_loss, marker='o', label='Train Loss')
plt.plot(val_loss, marker='o', label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig("final_graph.png")  # save image
plt.show()