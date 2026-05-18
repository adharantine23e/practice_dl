use burn::{
    module::Module,
    tensor::{
        backend::Backend,
        Tensor,
        Device
    },
    nn::{
        conv::{Conv2d, Conv2dConfig},
        pool::{MaxPool2d, MaxPool2dConfig},
        BatchNorm, BatchNormConfig, 
        PaddingConfig2d,
        Relu,
        Dropout,
        Linear, LinearConfig
    }
};

#[derive(Module, Debug, Clone)]
pub struct FlattenLayer;

impl FlattenLayer {
    pub fn new() -> Self {
        Self
    }

    pub fn forward<B:Backend>(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        x.flatten(1, 3)
    }  
}


#[derive(Module, Debug)]
pub struct CNNBasicBlock<B: Backend> {
    conv_layer: Conv2d<B>,
    bn_layer: BatchNorm<B>,
    activation_layer: Relu
}

impl<B:Backend> CNNBasicBlock<B> {
    pub fn new (
            in_channels: usize, 
            out_channels: usize, 
            kernel_size: usize,
            stride: usize,
            device: &Device<B>) -> Self {
        
        let conv_layer= Conv2dConfig::new([in_channels, out_channels], [kernel_size, kernel_size])
                                        .with_stride([stride, stride])
                                        .with_padding(PaddingConfig2d::Same)
                                        .with_bias(false)
                                        .init(device);
        
        let bn_layer = BatchNormConfig::new(out_channels).init(device);
        let activation_layer = Relu::new();

        Self { conv_layer, bn_layer, activation_layer }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let out = self.conv_layer.forward(x);
        let out = self.bn_layer.forward(out);
        self.activation_layer.forward(out)
    }
}
