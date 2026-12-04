import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

from NetworkBuilder import EuroSATNetwork
from Validation import ValidateTrain

from torchvision import transforms
trainTransforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation((0, 360))
])

#--------------------------------------------------------------------------------------------------------#
#  Latest Modification: Logan Britt, December 3rd 2026                                                   #
#  This file handles the training and development for the EuroSAT CNN model                              #
#  It loads and prepares image and label data in preparation for processing them with PyTorch            #
#  This file implements CNN training, including forward propagation, loss calculation, and weight        #
#  optimazation. Development data is used to monitor performance during training                         #
#  Several functions are provided for data preparation and evaluation that may be reused in other files  #
#--------------------------------------------------------------------------------------------------------#

# LoadData prepares all the images and classifications for usage in training the model
#   imageData is the file path for the data file containing the image data
#   labelData is the file path for the data file containing the label data
# It will return the data after being manipulated in preparation for it to be used by PyTorch
def LoadData(imageData, labelData):
    return LoadImages(imageData), LoadLabels(labelData)

# This is a helper method to be used in LoadData in this file
# This may also be used in other files to load image data specifically
def LoadImages(imageData):
    # Load image data
    images = np.loadtxt(imageData)

    # Reshape and normalize our images to be suitable for pytorch to use
    images = images.reshape(-1, 64, 64, 3)
    images = images.transpose(0, 3, 1, 2)
    images = images.astype(np.float32) / 255.0

    # Convert the NumPy array into PyTorch tensors
    images = torch.from_numpy(images)
    return images

# This is a helper method to be used in LoadData in this file
# It isn't used anywhere else, but it felt wrong to only put LoadImages into it's own helper
def LoadLabels(labelData):
    # Load classification data
    labels = np.loadtxt(labelData)

    # Convert classifications to integers
    labels = labels.astype(np.int64)

    # Convert the NumPy array into PyTorch tensors
    labels = torch.from_numpy(labels)
    return labels

# CreateDataLoader prepares the PyTorch data loader with the tensors prepared in LoadData
#   images and labels are the modified data prepared in LoadData
#   batch_size is the batch_size as described in the passed arguments
#   shuffle is a boolean that determines whether PyTorch should shuffle our data
# It will return the data loader that is created with the data in as-described batches
def CreateDataLoader(images, labels, batch_size, shuffle):

    # Pair images with their corresponding classifications
    dataset = TensorDataset(images, labels)

    # Organize the dataset into batches
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    return loader


# TrainEpoch trains the model, one epoch at a time
#   network is the CNN defined via EuroSATNetwork
#   loader is the data loader created in CreateDataLoader
#   criterion is a PyTorch parameter that calculates our loss for us
#   optimizer is a PyTorch parameter that determines how the network improves
#   device is a PyTorch parameter that determines which hardware to use for computation
# It will return the average loss and accuracy from this instance of the cycle
def TrainEpoch(network, loader, criterion, optimizer, device):

    # Enable training mode on the network
    network.train()

    total_loss = 0.0
    correct = 0
    total = 0

    # Process each batch
    for images, labels in loader:

        # Move batch to CPU or GPU
        images = images.to(device)
        labels = labels.to(device)

        # Clear gradients from previous batch
        optimizer.zero_grad()

        # Generate predictions
        outputs = network(images)

        # Calculate prediction error
        loss = criterion(outputs, labels)

        # Calculate gradients
        loss.backward()

        # Update network weights
        optimizer.step()

        # Track training performance
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += batch_size

    # Calculate metrics
    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy

# EvaluateEpoch evaluates how well the current network preforms, which allows us to determine
# if we need to do another iteration with it's return values
#   network is the CNN defined via EuroSATNetwork
#   loader is the data loader created in CreateDataLoader
#   criterion is a PyTorch parameter that calculates our loss for us
#   device is a PyTorch parameter that determines which hardware to use for computation
# It will return the average loss and accuracy from this iteration
def EvaluateEpoch(network, loader, criterion, device):

    # Switch to evaluation mode on the network
    network.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    # Disable gradient calculations
    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            # Generate predictions
            outputs = network(images)

            # Calculate prediction error
            loss = criterion(outputs, labels)

            # Track performance
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += batch_size

    # Calculate metrics
    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# Train is the function that runs all the high level training operations
# It is called from EuroSAT to preform training operations on a model
#   trainX, trainCT, dexX, devCT, and model are files as defined in the README
#   epochs, batch_size, and learning_rates are values for their associated parameters
# By the end of the execution, there should be a trained model in the provided model file
def Train(trainX, trainCT, devX, devCT, model, epochs, batch_size, learning_rate):
    ##  This section prepares our data for PyTorch's training operations  ##

    print("Loading and Preparing Data...")
    # Set up all the object generation as parameters to the other functions
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = EuroSATNetwork().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(network.parameters(), lr=learning_rate)

    # Manage our data loading behavior and preform augmentation
    images, labels = LoadData(trainX, trainCT)
    devImages, devLabels = LoadData(devX, devCT)
    images = torch.stack([trainTransforms(image) for image in images])
    trainLoader = CreateDataLoader(images, labels, batch_size=batch_size, shuffle=True)
    devLoader = CreateDataLoader(devImages, devLabels, batch_size=batch_size, shuffle=False)
    print("Data Loaded")

    ##  This section preforms the actual training loop  ##

    print("Training Model...")
    os.makedirs(os.path.dirname(model) or ".", exist_ok=True)
    bestAccuracy = 0.0

    # Run the training process for the specified number of epochs and save it if it's better than the last epoch
    for epoch in range(epochs):

        # Train the network
        train_loss, train_accuracy = TrainEpoch(network, trainLoader, criterion, optimizer, device)

        # Evaluate the network
        dev_loss, dev_accuracy = EvaluateEpoch(network, devLoader, criterion, device)

        # Display epoch results
        print(f"\nEpoch [{epoch + 1}/{epochs}]")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.4f}")
        print(f"Development Loss: {dev_loss:.4f}")
        print(f"Development Accuracy: {dev_accuracy:.4f}")

        # Save the model if its development accuracy improves
        if dev_accuracy > bestAccuracy:

            bestAccuracy = dev_accuracy

            torch.save(network.state_dict(), model)

            print("New best model saved!")

    print("Model Trained and saved to: ", model)