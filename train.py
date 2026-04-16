import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model import CNN

# deterministic behavior
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

test_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_data = datasets.ImageFolder(
    "data/Dataset_Images/Train",
    transform=train_transform
)

test_data = datasets.ImageFolder(
    "data/Dataset_Images/Test",
    transform=test_transform
)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=0)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False, num_workers=0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CNN().to(device)

class_counts = torch.tensor([ (torch.tensor(train_data.targets) == i).sum().item() for i in range(len(train_data.classes)) ], dtype=torch.float)
weights = 1.0 / class_counts
weights = weights / weights.sum()
weights = weights.to(device)
 
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

epochs = 25
best_acc = 0.0

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    scheduler.step()
    avg_loss = total_loss / len(train_loader)

    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * len(test_data.classes)
    class_total = [0] * len(test_data.classes)

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            for i in range(labels.size(0)):
                label = labels[i].item()
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1

    accuracy = 100 * correct / total
    if accuracy > best_acc:
        best_acc = accuracy
        torch.save(model.state_dict(), "modelsa/model.pth")

    print(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f} - test acc: {accuracy:.2f}%")
    for idx, cls_name in enumerate(test_data.classes):
        if class_total[idx] > 0:
            print(f"  {cls_name} acc: {100.0 * class_correct[idx] / class_total[idx]:.2f}%")

print(f"Best test accuracy: {best_acc:.2f}%")