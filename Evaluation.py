import torch
import numpy as np

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from NetworkBuilder import EuroSATNetwork
from Training import LoadData


#---------------------------------------------------------------------------------------------------#
#  Latest Modification: Logan Britt, December 1st 2026                                              #
#  This file handles the evaluation of a trained EuroSAT CNN model                                  #
#  It loads previously trained model data and prepares labeled image data for evaluation            #
#  Several performance metrics are calcuated and presented to the using, including accuracy, F1,    #
#  and provides a confusion matrix for the user to understand the wellness of the model             #
#---------------------------------------------------------------------------------------------------#

# Evaluate is the function that evaluates the metrics of a model
# It is called from EuroSAT to preform eval operations on a model
#   inputX, inputCT, and model are files as defined in the README
# At the end of execution, the metrics will be printed to the terminal
def Evaluate(inputX, inputCT, model):
    ## This section gathers the image and label data from the files ##
    print("Loading and Preparing Data...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    network = EuroSATNetwork().to(device)
    network.load_state_dict(torch.load(model, map_location=device))

    network.eval()

    images, labels = LoadData(inputX, inputCT)

    images = images.to(device)
    labels = labels.to(device)
    print("Data Loaded")

    ##  This section handles the actual evaluation using PyTorch   ##
    print("Evaluating Model...")
    with torch.no_grad():
        outputs = network(images)
        predictions = outputs.argmax(dim=1)

    print("Model Evaluated")

    # Calculate and print evaluation metrics
    accuracy = accuracy_score(labels.cpu(), predictions.cpu())
    f1 = f1_score(labels.cpu(), predictions.cpu(), average="macro")
    confusion = confusion_matrix(labels.cpu(), predictions.cpu())

    # Display evaluation results
    print("\n\033[1;4mEvaluation Results:\n\033[0m")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1:.4f}")
    print("\nConfusion Matrix:")
    print(confusion)
    return accuracy, f1, confusion