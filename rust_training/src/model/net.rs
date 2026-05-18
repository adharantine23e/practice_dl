use crate::data_load::CSVBatchItem;

use super::block::{CNNBasicBlock, FlattenLayer};
use burn::{
    module::Module, 
    nn::{
        Dropout, DropoutConfig, Linear, LinearConfig, loss::CrossEntropyLossConfig, pool::{MaxPool2d, MaxPool2dConfig}
    }, 
    tensor::{
        Device, Tensor, backend::{AutodiffBackend, Backend}
    }, 
    train::{
        ClassificationOutput, InferenceStep, TrainOutput, TrainStep, metric::{AccuracyInput, Adaptor, LossInput}
    }   
};


#[derive(Module, Debug)]
pub struct Net<B: Backend> {
    block_1: CNNBasicBlock<B>,
    mp_1: MaxPool2d,
    block_2: CNNBasicBlock<B>,
    mp_2: MaxPool2d,
    block_3: CNNBasicBlock<B>,
    mp_3: MaxPool2d,
    flatten: FlattenLayer,
    dropout: Dropout,
    classification_layer: Linear<B>
}

impl<B: Backend> Net<B> {
    pub fn new(
        in_channels: usize, 
        base_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        device: &Device<B>
        ) -> Self {
        
        let block_1 = CNNBasicBlock::new(
                                        in_channels, 
                                        base_channels* 4, 
                                        kernel_size, 
                                        stride, 
                                        device);
        let mp_1_config = MaxPool2dConfig::new([2, 2]);
        let mp_1 = mp_1_config.init();
        let block_2 = CNNBasicBlock::new(
                                        base_channels* 4, 
                                        base_channels* 2, 
                                        kernel_size, 
                                        stride, 
                                        device);
        let mp_2_config = MaxPool2dConfig::new([2, 2]);
        let mp_2 = mp_2_config.init();
        let block_3 = CNNBasicBlock::new(
                                        base_channels* 2, 
                                        base_channels, 
                                        kernel_size, 
                                        stride, 
                                        device);
        let mp_3_config = MaxPool2dConfig::new([2, 2]);
        let mp_3 = mp_3_config.init();
        let flatten = FlattenLayer::new();
        let dropout_config = DropoutConfig::new(0.2);
        let dropout = dropout_config.init();
        let classification_layer_config = LinearConfig::new(144, out_channels);
        let classification_layer = classification_layer_config.init(device);
        Self {  
            block_1, 
            mp_1, 
            block_2,
            mp_2,
            block_3,
            mp_3,
            flatten,
            dropout,
            classification_layer
            }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        let out = self.block_1.forward(x);
        let out = self.mp_1.forward(out);
        let out = self.block_2.forward(out);
        let out = self.mp_2.forward(out);
        let out = self.block_3.forward(out);
        let out = self.mp_3.forward(out);
        let out = self.flatten.forward(out);
        let out = self.dropout.forward(out);
        self.classification_layer.forward(out)
    }

    pub fn forward_step(&self, x: Tensor<B, 4>, labels: Tensor<B, 1>) -> ClassificationOutput<B> {
        let logits = self.forward(x);
        let loss = CrossEntropyLossConfig::new()
            .init(&logits.device())
            .forward(logits.clone(), labels.clone().int());
        ClassificationOutput {  loss, 
                                output: logits, 
                                targets: labels.int() } 
    }
}

impl<B: AutodiffBackend> TrainStep for Net<B> {
    type Input = CSVBatchItem<B>;
    type Output = ClassificationOutput<B>;
    fn step(&self, item: CSVBatchItem<B>) -> TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_step(item.features, item.labels);
        TrainOutput::new(self, item.loss.backward(),item)
    }
}

impl<B: AutodiffBackend> InferenceStep for Net<B> {
    type Input = CSVBatchItem<B>;
    type Output = ClassificationOutput<B>;

    fn step(&self, item: CSVBatchItem<B>) -> ClassificationOutput<B> {
        self.forward_step(item.features, item.labels)
    }
}

impl<B: Backend> Net<B> {
    pub fn version_1(num_classes: usize, device: &Device<B>) -> Self {
        Self::new(1,
                16, 
                num_classes, 
                3, 
                1, 
                device)
    }
}