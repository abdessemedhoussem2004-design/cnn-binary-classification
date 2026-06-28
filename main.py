import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch import nn, optim
from sklearn.metrics import classification_report, confusion_matrix

# CONFIGURATION
DATA_DIR = "dataset"
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
device = torch.device("cpu")

# TRANSFORMS (PREPROCESSING)
transform = transforms.Compose([

    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()   #It converts image pixels into numbers for the model.
])

# SAFE DATASET LOADER
class SafeImageFolder(datasets.ImageFolder):

    def __getitem__(self, index):

        path, label = self.samples[index]
        # Get image path + label

        try:
            image = self.loader(path)
            # Load image

        except:
            return self.__getitem__(
                (index + 1) % len(self.samples)
            )
            # Skip broken image

        if self.transform:
            image = self.transform(image)
            # Apply transforms

        return image, label


# Load dataset
dataset = SafeImageFolder(
    DATA_DIR,
    transform=transform
)

# SPLIT DATA

train_size = int(
    0.8 * len(dataset)
)
val_size = len(dataset) - train_size

train_dataset, val_dataset = torch.utils.data.random_split(
    dataset,
    [train_size, val_size]
)
# DATALOADERS
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)
# Training batches
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)
# Validation batches


# CNN MODEL


class CNN(nn.Module):

    def __init__(self):

        super(CNN, self).__init__()


    
        # FEATURE EXTRACTION


        self.features = nn.Sequential(

            nn.Conv2d(3,32,3),        #fisrt layer (couche)
            # 3 input channels RGB colors
            # 32 filters (32 feature maps (edges , texture , corners))
            # 3 Kernel size = 3x3 (Each filter scans the image with a 3×3 window.)
            nn.ReLU(),
            nn.MaxPool2d(2), # na9ssou size t3 image
            
            nn.Conv2d(32,64,3),   #Second layer (couche)
            nn.ReLU(),
            nn.MaxPool2d(2),   # ta9ssm l'image en 2 

            nn.Conv2d(64,128,3),   #third layer
            nn.ReLU(),
            nn.MaxPool2d(2)
        )


        # ---------------------
        # CLASSIFIER
        # ---------------------

        self.classifier = nn.Sequential(    #This part uses the extracted features to make the final Cat or Dog prediction.

            nn.Flatten(),
            nn.Linear(                  # (ki y3awad ylam les couches)
                128*14*14,
                128
            ),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(
                128,
                1
            ),
            nn.Sigmoid() 
        )

    def forward(self,x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# Create model
model = CNN().to(device)

# LOSS + OPTIMIZER
criterion = nn.BCELoss()
optimizer = optim.Adam(  
    model.parameters(),
    lr=0.001
)

# TRAINING
train_acc_list=[]
val_acc_list=[]

for epoch in range(EPOCHS):
    model.train()
    correct=0
    total=0
    for images,labels in train_loader:
        images=images.to(device)
        labels=labels.float().unsqueeze(1).to(device)
        outputs=model(images)
        loss=criterion(
            outputs,
            labels
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        preds=(outputs>0.5).float()
        correct += (
            preds==labels
        ).sum().item()
        total += labels.size(0)


    train_acc = correct/total
    train_acc_list.append(
        train_acc
    )

    # VALIDATION
    model.eval()
    correct=0
    total=0
    all_preds=[]
    all_labels=[]

    with torch.no_grad():
       
        for images,labels in val_loader:

            images=images.to(device)

            labels=labels.float().unsqueeze(1).to(device)


            outputs=model(images)
            # Predict unseen images


            preds=(outputs>0.5).float()


            correct += (
                preds==labels
            ).sum().item()

            total += labels.size(0)


            all_preds.extend(
                preds.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )


    val_acc=correct/total
    val_acc_list.append(
        val_acc
    )


    print(
      f"Epoch {epoch+1}/{EPOCHS}"
      f" Train Acc:{train_acc:.4f}"
      f" Val Acc:{val_acc:.4f}"
    )

# EVALUATION

all_preds=np.array(
    all_preds
).flatten()

all_labels=np.array(
    all_labels
).flatten()


print(
 classification_report(
   all_labels,
   all_preds,
   target_names=[
      "Cat",
      "Dog"
   ]
 )
)
# Precision/Recall/F1


print(
 confusion_matrix(
   all_labels,
   all_preds
 )
)

# PLOT

plt.plot(
 train_acc_list,
 label="Train Accuracy"
)

plt.plot(
 val_acc_list,
 label="Validation Accuracy"
)

plt.legend()

plt.title(
 "Accuracy Curve"
)

plt.show()


# SAVE MODEL

torch.save(
 model.state_dict(),
 "cnn_model.pth"
)
# Save trained weights


print(
 "Model saved successfully!"
)






