import torch
import torch.nn as nn

#-------------------------------------------------------------------------------------------------#
#  Latest Modification: Logan Britt, December 1st 2026                                            #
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
            nn.Conv2d(3, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Classification layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 14 * 14, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    # Forward passing method to be used by PyTorch operations
    def forward(self, x):

        x = self.conv_layers(x)
        x = self.classifier(x)

        return x
