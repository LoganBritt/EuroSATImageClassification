# EuroSAT Land Feature Recognition Algorithm
This repository contains code for training, evaluating, and making predictions with a multiclass classification model of a Convolutional Neural Network (CNN) used for identifying land features in satellite images.<br>
This file is originally designed as a project submission for DATA471 at WWU. Many section are copied from other README files or assignment description pdf files. 

Inputted data is separated into two parts: Image data in a (.X) file format and target label data in a (.CT) file format.<br>
The image data file contains rows, each representing one image's data. The images are designed as 64x64 images, and each row has the red, green, and blue values for each pixel, for every pixel of the image.<br>
The provided README contains the following description for clarification on training, development, and classification file data:<br>

Stratified random 70/20/10 split (seed 471).

| Split | Rows | Share |
| --- | --- | --- |
| train | 18900 | 70.0% |
| dev | 5400 | 20.0% |

| Class | train | dev |
| --- | --- | --- |
| 0 = AnnualCrop | 11.1% | 11.1% |
| 1 = Forest | 11.1% | 11.1% |
| 2 = HerbaceousVegetation | 11.1% | 11.1% |
| 3 = Highway | 9.3% | 9.3% |
| 4 = Industrial | 9.3% | 9.3% |
| 5 = Pasture | 7.4% | 7.4% |
| 6 = PermanentCrop | 9.3% | 9.3% |
| 7 = Residential | 11.1% | 11.1% |
| 8 = River | 9.3% | 9.3% |
| 9 = SeaLake | 11.1% | 11.1% |

**Files:** `{train,dev}.X` and `.CT`. `classes.txt` maps label ids to class names.

**Layout:** each `.X` line is one 64x64 RGB image: 12288 integers in 0-255, in row-major
pixel order with the three channels of each pixel together, i.e. index
`(row * 64 + col) * 3 + channel` (channel 0 = R, 1 = G, 2 = B). In numpy:
`X.reshape(-1, 64, 64, 3)`.

All data files are designed to be in the folder Data. When a model is generated, it is saved in the Models file.<br>

# Usage
In the terminal, the command format is:<br>
    `python EuroSAT.py [-h/--h] (train, predict, evaluate) --(associated arguments)`

For help on usage, use either -h or --h tag

There are three modes of operation: train, predict, and evaluate

<ins> "train" command: </ins><br>
Format: `python EuroSAT.py train --train-x "path\to\train.X" --train-y "path\to\train.CT" --dev-x "path\to\dev.X" --dev-y "path\to\dev.CT" --model "path\to\model.pth" --epochs epochAmt --batch-size batch_size --learning-rate learning_rate` <br>

This mode requires a valid training image file, training label file, dev image file, and dev label file. Other arguments have defaults: <br>
  --epochs: 20 <br>
  --batch_size: 64 <br>
  --learning_rate: 0.001

<ins> "predict" command: </ins><br>
Format: `python EuroSAT.py predict --input "path\to\test.X" --model "path\to\model.pth" --output "path\to\predictions.CT" --classes "path\to\classes.txt"`

This mode requires a valid testing input file, and trained model file. Other arguments have defaults: <br>
  --output: "Data/predictions.CT" (Will be created if does not exist) <br>
  --classes: "Data/classes.txt" (Will not be created, do not remove from Data folder)

<ins> "evaluate" command: </ins><br>
Format: `python EuroSAT.py evaluate --input "path\to\dev.X" --labels "path\to\dev.CT" --model "path\to\model.pth"`

This mode requires a valid image input file, classification output file, and trained model. There are no defaults.

# Files
This directory contains several python files for preforming argument parsing, model training, output predictions, and model evaluation.

<ins>EuroSAT:</ins><br>
    This is the entry file that handles most of the argument parsing. It is the file called from the terminal.

<ins>Validation:</ins><br>
    This is a helper file for argument parsing. It contains functions for each operation to validate whether the argument values are valid ones for the model.

<ins>Training:</ins><br>
    This file preforms training on a given model file using the parameters, input files, and dev files as specified in the arguments. 
    It trains using a multiclassed classification method as a Convolution Neural Network. This CNN is defined using architecture from NetworkBuilder

<ins>NetworkBuilder</ins><br>
    This file defines an architecture for a CNN object to be used in training.

<ins>Prediction:</ins><br>
    This file preforms predictions using a given model and provided test inputs.

<ins>Evaluation:</ins><br>
    This file preforms an evaluation of a model that is given to it using a dev set.
