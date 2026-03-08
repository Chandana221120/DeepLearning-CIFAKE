"""
Two Layer Network Model.
"""

import torch
import torch.nn as nn


def hello_do_you_copy():
    """
    This is a sample function that we will try to import and run to ensure that
    our environment is correctly set up on Google Colab.
    """
    print("Roger that from twolayer.py!")


class TwoLayerNet(nn.Module):
    def __init__(self, input_dim, hidden_size, num_classes):
        """
        :param input_dim: input feature dimension
        :param hidden_size: hidden dimension
        :param num_classes: total number of classes
        """
        super().__init__()
        #############################################################################
        # TODO: Initialize the TwoLayerNet, use sigmoid activation between layers   #
        #############################################################################

        self.fc1 = nn.Linear(input_dim, hidden_size)

        self.sigmoid = nn.Sigmoid()

        self.fc2 = nn.Linear(hidden_size, num_classes)
        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################

    def forward(self, x):
        out = None
        #############################################################################
        # TODO: Implement forward pass of the network                               #
        #############################################################################

        batch_size = x.size(0)
        out = x.view(batch_size, -1)

        out = self.fc1(out)
        out = self.sigmoid(out)

        out = self.fc2(out)
        
        #############################################################################
        #                              END OF YOUR CODE                             #
        #############################################################################
        return out
