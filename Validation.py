
import os

#--------------------------------------------------------------------------------------------------------#
#  Latest Modification: Logan Britt, December 1st 2026                                                   #
#  This file handles parameter validation for the EuroSAT CNN model                                      #
#  It checks the validity of parameters passed to the training, prediction, and evaluation functions     #
#  Each validation function checks file paths, numerical parameters, and other required inputs           #
#  Functions return True if all parameters are valid, and False if any validation checks fail            #
#--------------------------------------------------------------------------------------------------------#


# ValidateTrain checks the arguments passed to the Train function
#   args is the Namespace object returned by argparse
#   args.train_x is the file path containing training image data
#   args.train_y is the file path containing training classifications
#   args.dev_x is the file path containing development image data
#   args.dev_y is the file path containing development classifications
#   args.output is the destination for the trained model
#   args.epochs is the number of training iterations
#   args.batch_size is the number of images processed per batch
#   args.learning_rate determines how much the model weights are adjusted
# It returns True if all arguments are valid, otherwise False
def ValidateTrain(args):

    # Check that all required input files exist
    inputFiles = [args.train_x, args.train_y, args.dev_x, args.dev_y]

    for file in inputFiles:
        if not os.path.isfile(file):
            print(f"Validation Error: Input file does not exist: {file}")
            return False

    # Check numerical parameters
    if not isinstance(args.epochs, int) or args.epochs <= 0:
        print("Validation Error: Epochs must be a positive integer.")
        return False

    if not isinstance(args.batch_size, int) or args.batch_size <= 0:
        print("Validation Error: Batch size must be a positive integer.")
        return False

    if not isinstance(args.learning_rate, (int, float)) or args.learning_rate <= 0:
        print("Validation Error: Learning rate must be a positive number.")
        return False

    return True


# ValidatePredict checks the arguments passed to the Predict function
#   args is the Namespace object returned by argparse
#   args.input is the file path containing images to classify
#   args.model is the file path containing the previously trained model
#   args.output is the destination for predicted classifications
#   args.classes is the file path containing the classification names
# It returns True if all arguments are valid, otherwise False
def ValidatePredict(args):

    # Check that all required input files exist
    inputFiles = [args.input, args.model, args.classes]

    for file in inputFiles:
        if not os.path.isfile(file):
            print(f"Validation Error: Required file does not exist: {file}")
            return False

    return True


# ValidateEvaluate checks the arguments passed to the Evaluate function
#   args is the Namespace object returned by argparse
#   args.input is the file path containing images to evaluate
#   args.labels is the file path containing actual classifications
#   args.model is the file path containing the previously trained model
# It returns True if all arguments are valid, otherwise False
def ValidateEvaluate(args):

    # Check that all required input files exist
    inputFiles = [args.input, args.labels, args.model]

    for file in inputFiles:
        if not os.path.isfile(file):
            print(f"Validation Error: Required file does not exist: {file}")
            return False

    return True
