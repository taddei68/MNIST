# MNIST Assignment Report

## Project overview

This assignment focused on training and comparing two neural network models on the MNIST dataset. The goal was to evaluate how a simple multi-layer perceptron (MLP) performs against a small convolutional neural network (CNN) on the same handwritten digit classification task.

Both models were trained using the same dataset, optimizer, learning rate, and number of epochs. This makes the comparison meaningful, because the differences in performance are mainly due to the architecture of the model itself rather than differences in training setup.

## Results

| Model | Test accuracy | Trainable parameters | Training time |
|---|---:|---:|---:|
| MLP | 97.22% | 101,770 | 21.35 s |
| CNN | 98.85% | 421,642 | 51.98 s |

The table above shows the final results for both models after training for the same number of epochs under the same optimization settings.

## Training curves

![Training loss for MLP and CNN](../Output/training_curves.png)

The plot shows the training loss for both models across the five epochs. The CNN decreases more rapidly and reaches a lower loss value than the MLP, which indicates that it learns the patterns in the MNIST data more efficiently.

## Discussion and conclusion

The CNN achieved the better result, reaching 98.85% test accuracy compared with 97.22% for the MLP. This improvement is consistent with the spatial inductive bias of convolutional layers, which are designed to recognize local structures and patterns in image data. By applying filters across the image, the CNN is better able to capture the visual features that distinguish handwritten digits.

The MLP was faster and simpler to train, but it flattened the image into a vector and did not preserve the spatial relationships between pixels. As a result, it was less effective at learning the structure of the digits. The CNN used more trainable parameters and required longer training time, but that additional complexity translated into better generalization on this task.

Overall, the CNN was the stronger model for this assignment. It produced both higher accuracy and lower training loss, which makes it the better choice for MNIST digit classification in this experiment.

## Development environment and code agent

This project was developed in VS Code using the Copilot SDK AI coding agent. The implementation was run in a local Python 3.10+ virtual environment (.venv) on the Windows environment used for the project.

## GitHub repository

The source code and project files are available at: https://github.com/taddei68/MNIST.git
