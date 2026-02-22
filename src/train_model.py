
# This file trains a model to detect AI-generated images
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models
from preprocess import load_images_from_folder

#Step1: load images
images, labels = load_images_from_folder('../dataset')
images = torch.stack(images) #convert list to tensor
labels = torch.tensor(labels) #convert list to tensor
labels = torch.tensor(labels)

#step2: create dataset and Dataloader
dataset = TensorDataset(images, labels)
loader = DataLoader(dataset, batch_size=16, shuffle =True)

#Step3: Load pre-trained ResNet18 and modify last layer

#step4: Set device

#step5: Loss function and optimizer

#step6: Training Loop

#step7: Save trained model