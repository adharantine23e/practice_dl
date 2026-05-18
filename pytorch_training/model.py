import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pytorch_lightning as pl

class CNN_Basic_Block(nn.Module):

    def __init__(self, in_channels, 
                 out_channels, 
                 kernel_size,
                 stride = 1,
                 padding= "same"):
        super(CNN_Basic_Block, self).__init__()
        self.conv_layer = nn.Conv2d(in_channels= in_channels,
                                    out_channels= out_channels,
                                    kernel_size= kernel_size,
                                    stride= stride,
                                    padding= padding)
        self.bn_layer = nn.BatchNorm2d(out_channels)
        self.activation_layer = nn.ReLU()
        

    def forward(self, x):
        x= self.conv_layer(x)
        x = self.bn_layer(x)
        x = self.activation_layer(x)
        return x
        
class Model(pl.LightningModule):
    def __init__(self,in_channels = 1, 
                 base_channels = 16,
                 out_channels = 24, 
                 kernel_size = 3,
                 stride = 1,
                 padding= "same"):
        super(Model, self).__init__()
        self.lr = 1e-4
        self.weight_decay = 1e-2
        self.block_1 = CNN_Basic_Block(in_channels= in_channels,
                                       out_channels= base_channels * 4,
                                       kernel_size= kernel_size,
                                       stride= stride,
                                       padding= padding)
        self.mp_1 = nn.MaxPool2d(kernel_size= 2,
                                 stride= 2)
        self.block_2 = CNN_Basic_Block(in_channels= base_channels * 4,
                                       out_channels= base_channels * 2,
                                       kernel_size= kernel_size,
                                       stride= stride,
                                       padding= padding)
        self.mp_2 = nn.MaxPool2d(kernel_size= 2,
                                 stride= 2)
        self.block_3 = CNN_Basic_Block(in_channels= base_channels * 2,
                                       out_channels= base_channels,
                                       kernel_size= kernel_size,
                                       stride= stride,
                                       padding= padding)
        self.mp_3 = nn.MaxPool2d(kernel_size= 2,
                                 stride= 2)
        
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.2)
        self.classification_layer = nn.Linear(in_features= 144,
                                                out_features= out_channels)
        
        self.sequential = nn.Sequential(
            self.block_1,
            self.mp_1,
            self.block_2,
            self.mp_2,
            self.block_3,
            self.mp_3,
            self.flatten,
            self.dropout,
            self.classification_layer
            )

    def forward(self, x):    
        x= self.sequential(x)
        return x
    
    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr= self.lr, weight_decay= self.weight_decay)
        return optimizer

    def training_step(self, batch, batch_idx):
        data, label = batch
        out = self.sequential(data)
        loss_score = F.cross_entropy(out, label)
        self.log("train_loss", loss_score)
        return loss_score
    
    def validation_step(self, batch, batch_idx):
        data, label = batch
        out = self.sequential(data)
        loss_score = F.cross_entropy(out, label)
        self.log("val_loss", loss_score)
        return loss_score
    
if __name__ == "__main__":
    from torchinfo import summary
    model = Model()
    summary(model= model, input_size= (32, 1, 28, 28))