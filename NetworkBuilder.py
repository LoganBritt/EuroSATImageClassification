import torch
import torch.nn as nn

#-------------------------------------------------------------------------------------------------#
#  Latest Modification: Logan Britt, December 3rd 2026                                            #
#  This file defines the neural network architecture used by the EuroSAT classification system    #
#  NetworkManager.py creates a Convolutional Neural Network (CNN) designed to classify satellite  #
#  images into one of the ten EuroSAT land-use categories                                         #
#  It defines the network layers, feature extraction, and classification process                  #
#  The network is built using PyTorch and is imported by the associated processing files          #
#-------------------------------------------------------------------------------------------------#

# This is the class being defined for our CNN
class EuroSATNetwork(nn.Module):

    # Initialization of the network
    def __init__(self):
        super().__init__()

        # Convolutional feature extraction
        self.conv_layers = nn.Sequential(

            # Block 1: Basic visual features
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2),

            # Block 2: More complex visual patterns
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2),

            # Block 3: Higher-level visual features
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2)
        )

        # Reduce each feature map to one value
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classification layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10)
        )

    # Forward passing method to be used by PyTorch operations
    def forward(self, x):

        x = self.conv_layers(x)

        # Reduce each feature map to a single value
        x = self.pool(x)

        # Classification
        x = self.classifier(x)

        return x
