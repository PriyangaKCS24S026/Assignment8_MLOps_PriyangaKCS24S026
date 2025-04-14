# Assignment 8 CS24S026

This assignment implements the handwriting recognition model code base given in https://keras.io/examples/vision/handwriting_recognition/ code link with mlflow. Completed task 1, task 2 and brownie points tasks related to this assignment.

Report for the assignment : DA5402 Assignment 8 Report.pdf contains the detailed report about the commands to execute, screenshots of execution outputs and graphs.

Due to space constraint in github, data and mlruns folder containing artifacts are ignored but the folder structure is intact.
Kindly pull the data using below commands
"""
!wget -q https://github.com/sayakpaul/Handwriting-Recognizer-in-Keras/releases/download/v1.0.0/IAM_Words.zip
!unzip -qq IAM_Words.zip
!
!mkdir data
!mkdir data/words
!tar -xf IAM_Words/words.tgz -C data/words
!mv IAM_Words/words.txt data
"""

Given below is the folder structure,

All codes are inside IAM_Words folder

●​ Handwriting_recognition_logged2.py - This is the codebase of keras handwriting
recognition model with mlflow parts added to log parameters, model and register model - Task 1
●​ Requirements.txt - Libraries required for this assignment.
●​ Run.log - Log file generated when running the above python file
●​ plots / - Folder contains the figures generated while training and testing the model
●​ Handwriting_recognition_model.keras - This is a sample keras model file saved locally
while training the model.
●​ run_task1.sh - Bash script to perform task 1. This runs a python script with three different
seeds. - Task 1
●​ Convert_img_b64.py - Converts the image to base64. Kindly change the path to specific
image location in your machine. Task 2
●​ sample_input - Sample input image as b64 string. Task 2
●​ mlruns/ - This folder is created when the mlflow experiment is started. You can find
experiment names here with different versions.
●​ MLproject - MLproject files with main training code and prediction end point. (Brownie)
●​ conda.yaml - Conda environment with necessary packages. (Brownie)
●​ predict.py - Prediction code accepting image as an command line argument and
outputting image. (Brownie)
●​ data/ - This is the folder containing IAM_words data.
○​ words/ - Folder has two more sub folder structure containing images in png
format.
○​ Words.txt - is the meta information came along with the data structure

