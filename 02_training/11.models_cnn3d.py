import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN3DModel(nn.Module):
    def __init__(self, input_channels, seq_len, input_height, input_width):
        super(CNN3DModel, self).__init__()

        self.input_channels = input_channels
        self.seq_len = seq_len
        self.input_height = input_height
        self.input_width = input_width

        # 3D Convolutional Block
        # Input shape expected by Conv3d: (batch_size, C_in, D_in, H_in, W_in)
        # Our input will be permuted to (batch_size, input_channels, seq_len, input_height, input_width)

        self.conv_block = nn.Sequential(
            # Layer 1
            nn.Conv3d(in_channels=input_channels, out_channels=32, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)), # Pool spatially, keep temporal

            # Layer 2
            nn.Conv3d(in_channels=32, out_channels=64, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)), # Pool spatially, keep temporal

            # Layer 3
            nn.Conv3d(in_channels=64, out_channels=128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)) # Pool temporally and spatially
        )

        # Calculate the size of the flattened features dynamically
        # Create a dummy tensor to pass through conv_block to get output shape
        with torch.no_grad():
            dummy_input = torch.zeros(1, input_channels, seq_len, input_height, input_width)
            dummy_output = self.conv_block(dummy_input)
            self.flattened_features = dummy_output.view(dummy_output.size(0), -1).size(1)

        # Fully Connected Layers
        self.fc_block = nn.Sequential(
            nn.Linear(self.flattened_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1) # Single output for regression
        )

    def forward(self, x):
        # Input x shape: (batch_size, seq_len, input_channels, input_height, input_width)
        # Permute to (batch_size, input_channels, seq_len, input_height, input_width) for Conv3d
        x = x.permute(0, 2, 1, 3, 4)

        x = self.conv_block(x)
        x = x.view(x.size(0), -1) # Flatten the output of convolutional block
        x = self.fc_block(x)

        return x.squeeze(-1) # Squeeze to (batch_size,) for regression output

# Example instantiation (using CMIP5 spatial data dimensions)
# input_channels = 2 (sst, t300)
# seq_len = 12
# input_height = 13
# input_width = 33

# cnn3d_model = CNN3DModel(input_channels=2, seq_len=12, input_height=13, input_width=33)
# print("3D-CNN Model defined successfully!")
# print(cnn3d_model)
