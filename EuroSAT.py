import argparse
import sys
import sys
# I don't want pycache
sys.dont_write_bytecode = True
import Training
import Prediction
import Evaluation

from Validation import ValidateTrain, ValidatePredict, ValidateEvaluate

#---------------------------------------------------------------------------------------------------#
#  Latest Modification: Logan Britt, December 1st 2026                                              #
#  This is the entry file for EuroSAT model training                                                #
#  EuroSAT trains a model to detect land features based on a set of image files and classifications #
#  See README for more details on file specifications                                               #
#  EuroSAT.py preforms argument reading and passes preformance for the associated processing file   #
#  Required terminal input format:                                                                  #
#    python EuroSAT.py mode [train, predict, evaluate] --(associated arguments)                     #
#  See README for argument defaults and specs                                                       #
#---------------------------------------------------------------------------------------------------#

# Handles all terminal argument verifications and passes the arguments are parameters into the desired
# operation mode functions using the argparse package. 
# Any error or help message handling should be done by argparse
def ManageArgs():
    print("\033[1;4mEuroSAT Image Classification Algorithm Started\033[0m\n")
    print("Parsing Arguments...")
    # Set up argument parser
    parser = argparse.ArgumentParser(
        description="EuroSAT Image Classification System"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    ##  This section handles training argument parsing  ##
    train_parser = subparsers.add_parser(
        "train",
        help="Trains a neural network using the training dataset"
    )

    train_parser.add_argument(
        "--train-x",
        required=True,
        help="Path to training image data (.X); Required"
    )

    train_parser.add_argument(
        "--train-y",
        required=True,
        help="Path to training labels (.CT); Required"
    )

    train_parser.add_argument(
        "--dev-x",
        required=True,
        help="Path to development image data (.X); Required"
    )

    train_parser.add_argument(
        "--dev-y",
        required=True,
        help="Path to development labels (.CT); Required"
    )

    train_parser.add_argument(
        "--output",
        default="Models/model.pth",
        help="Path to the model file; Default: Models/model.pth"
    )

    train_parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs; Default: 20"
    )

    train_parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Number of images per training batch; Default: 64"
    )

    train_parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Learning rate for the optimizer; Default: 0.001"
    )


    ##  This section handles prediction argument parsing  ##
    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict classifications for unlabeled images"
    )

    predict_parser.add_argument(
        "--input",
        required=True,
        help="Path to input image data (.X); Required"
    )

    predict_parser.add_argument(
        "--model",
        required=True,
        help="Path to the trained model (.pth); Required"
    )

    predict_parser.add_argument(
        "--output",
        default="Data/predictions.CT",
        help="Where to save predictions; Default: Data/predictions.CT"
    )

    predict_parser.add_argument(
        "--classes",
        default="Data/classes.txt",
        help="Path to class names; Default: Data/classes.txt"
    )


    ##  This section handles evaluation argument parsing  ##
    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a trained model against labeled images"
    )

    eval_parser.add_argument(
        "--input",
        required=True,
        help="Path to image data (.X); Required"
    )

    eval_parser.add_argument(
        "--labels",
        required=True,
        help="Path to actual classifications (.CT); Required"
    )

    eval_parser.add_argument(
        "--model",
        required=True,
        help="Path to the trained model (.pth); Required"
    )

    print("Parsing Complete")
    ## This section passes our parsed arguments to the associated file for further processing   ##

    args = parser.parse_args()

    if args.command == "train":
        print("\n\033[1;4mOperating in Training Mode\033[0m")
        if not ValidateTrain(args): return
        
        Training.Train(
            trainX=args.train_x,
            trainCT=args.train_y,
            devX=args.dev_x,
            devCT=args.dev_y,
            model=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate
        )

    elif args.command == "predict":
        print("Operating in Prediction Mode")
        if not ValidatePredict(args): return

        Prediction.Predict(
            inputX=args.input,
            model=args.model,
            predictionsCT=args.output,
            classes=args.classes
        )

    elif args.command == "evaluate":
        print("Operating in Evaluation Mode")
        if not ValidateEvaluate(args): return

        Evaluation.Evaluate(
            inputX=args.input,
            inputCT=args.labels,
            model=args.model
        )


# Main call
if __name__ == "__main__":
    ManageArgs()
