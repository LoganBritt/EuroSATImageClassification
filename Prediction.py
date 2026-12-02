import torch
import numpy as np
import os

from NetworkBuilder import EuroSATNetwork
from Training import LoadImages

#---------------------------------------------------------------------------------------------------#
#  Latest Modification: Logan Britt, December 1st 2026                                              #
#  This file handles the prediction of a trained EuroSAT CNN model                                  #
#  It loads previously trained model data and prepares labeled image data for prediction            #
#---------------------------------------------------------------------------------------------------#

def Predict(inputX, model, predictionsCT, classes):
    ## This section gathers the image and label data from the files ##
    print("Loading and Preparing Data...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    network = EuroSATNetwork().to(device)
    network.load_state_dict(torch.load(model, map_location=device))
    network.eval()
    images = LoadImages(inputX)
    images = images.to(device)
    print("Data Loaded")

    ##  This section handles the actual prediction generation using PyTorch   ##
    print("Making Predictions...")
    with torch.no_grad():
        outputs = network(images)
        predictions = outputs.argmax(dim=1)

    # Save the predictions to the prediction file
    predictions = predictions.cpu().numpy()

    os.makedirs(os.path.dirname(predictionsCT) or ".", exist_ok=True)
    np.savetxt(predictionsCT, predictions, fmt="%d")

    print("Predictions Made and Saved to: ", predictionsCT)

