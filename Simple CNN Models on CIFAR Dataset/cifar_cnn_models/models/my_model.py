


import torch
import torch.nn as nn


def hello_do_you_copy():
    """
    This is a sample function that we will try to import and run to ensure that
    our environment is correctly set up on Google Colab.
    """
    print("Roger that from my_model.py!")


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        #############################################################################
        # Initialize the network weights                                      #
        #############################################################################


        # convolutional block 1
        # in: 3x32x32
        # conv1_1: 64x32x32
        # conv1_2: 64x32x32
        # pool1: 64x16x16
        self.conv1_1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(64)
        self.relu1_1 = nn.ReLU()
        self.conv1_2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(64)
        self.relu1_2 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # convolutional block 2
        # in: 64x16x16
        # conv2_1: 128x16x16
        # conv2_2: 128x16x16
        # pool2: 128x8x8
        self.conv2_1 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(128)
        self.relu2_1 = nn.ReLU()
        self.conv2_2 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(128)
        self.relu2_2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # convolutional block 3
        # in: 128x8x8
        # conv3_1: 256x8x8
        # conv3_2: 256x8x8
        # pool3: 256x4x4
        self.conv3_1 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(256)
        self.relu3_1 = nn.ReLU()
        self.conv3_2 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(256)
        self.relu3_2 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # fully connected layers
        # 256 channels * 4 (height) * 4 (width) = 4096 features
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.relu_fc = nn.ReLU()
        self.fc2 = nn.Linear(512, 10) # 10 classes for CIFAR-10


        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################

    def forward(self, x):
        outs = None
        #############################################################################
        # Implement forward pass of the network                               #
        #############################################################################

        # pass through block 1
        outs = self.conv1_1(x)
        outs = self.bn1_1(outs)
        outs = self.relu1_1(outs)
        outs = self.conv1_2(outs)
        outs = self.bn1_2(outs)
        outs = self.relu1_2(outs)
        outs = self.pool1(outs)

        # pass through block 2
        outs = self.conv2_1(outs)
        outs = self.bn2_1(outs)
        outs = self.relu2_1(outs)
        outs = self.conv2_2(outs)
        outs = self.bn2_2(outs)
        outs = self.relu2_2(outs)
        outs = self.pool2(outs)

        # pass through block 3
        outs = self.conv3_1(outs)
        outs = self.bn3_1(outs)
        outs = self.relu3_1(outs)
        outs = self.conv3_2(outs)
        outs = self.bn3_2(outs)
        outs = self.relu3_2(outs)
        outs = self.pool3(outs)

        # flatten the output
        outs = outs.view(outs.size(0), -1)

        
        outs = self.fc1(outs)
        outs = self.relu_fc(outs)
        outs = self.fc2(outs)
        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################
        return outs
