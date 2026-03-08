

import torch
import torch.nn as nn


def hello_do_you_copy():
    """
    This is a sample function that we will try to import and run to ensure that
    our environment is correctly set up on Google Colab.
    """
    print("Roger that from cnn.py!")



class VanillaCNN(nn.Module):
    def __init__(self):
        super().__init__()
        #############################################################################
        #  Initialize the Vanilla CNN                                          #
        #       Conv: 7x7 kernel, stride 1 and no padding                           #
        #       Max Pooling: 2x2 kernel, stride 2                                   #
        #############################################################################

        self.conv1 = nn.Conv2d(in_channels = 3, out_channels = 32, kernel_size = 7, stride = 1, padding = 0)

        self.relu = nn.ReLU()

        self.maxpool = nn.MaxPool2d(kernel_size = 2, stride = 2)

        self.fc = nn.Linear( 32 * 13 * 13 , 10)

        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################

    def forward(self, x):
        outs = None
        #############################################################################
        # Implement forward pass of the network                               #
        #############################################################################


        outs = self.conv1(x)

        outs = self.relu(outs)

        outs = self.maxpool(outs)

        outs = outs.view(outs.size(0) , -1)

        outs = self.fc(outs)


        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################

        return outs
