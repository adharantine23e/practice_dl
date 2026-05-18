from dotenv import load_dotenv
import os
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

import torchvision.transforms as T
from data_load import create_dataloader
from model import Model
load_dotenv(".env")

def training(train_path: str, 
             val_path: str):
    
    train_transform = T.Compose([
        T.RandomRotation(degrees= 10),
        T.RandomAffine(degrees= 0, translate= (0.1, 0.1)),
        T.ToTensor()
    ])

    val_transform = T.Compose([
        T.ToTensor()
    ])


    train_loader, val_loader = create_dataloader(train_path= train_path,
                                                 val_path= val_path,
                                                 train_transform= train_transform,
                                                 val_transform= val_transform)
    
    logger = TensorBoardLogger(save_dir="logs/", name="sign_mnist")

    checkpoint_callback = ModelCheckpoint(
        monitor= "val_loss",
        dirpath= "checkpoints/",
        filename= "best_model",
        save_top_k= 1,
        mode= "min"        
    )

    early_stopping = EarlyStopping(
        monitor= "val_loss",
        patience= 5,
        mode= "min"
    )
    model = Model()
    trainer = pl.Trainer(accelerator= "gpu",
                         strategy= "auto",
                         devices= "auto",
                         max_epochs= 100,
                         callbacks= [checkpoint_callback, early_stopping],
                         logger= logger
                         )
    
    trainer.fit(model= model,
                train_dataloaders= train_loader,
                val_dataloaders= val_loader)
    
    

if __name__ == "__main__":
    training(train_path= os.getenv("TRAIN_DATA_PATH"),
             val_path= os.getenv("TEST_DATA_PATH"))