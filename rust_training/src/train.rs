use burn::{
        tensor::backend::{AutodiffBackend, Device},    
        optim::{AdamW, AdamWConfig}, 
        train::{
            Learner, 
            SupervisedTraining,
            metric::{AccuracyMetric, LearningRateMetric, LossMetric}
        },
        prelude::*};
use crate::data_load::create_dataloader;

#[derive(Config, Debug)]
pub struct ExpConfig {
    #[config(default= 100)]
    pub num_epochs: usize,

    #[config(default= 2)]
    pub num_workers: usize,

    #[config(default = 42)]
    pub seeds: usize,

    #[config(default = 32)]
    pub batch_size: usize,

    pub optimizer: AdamWConfig
}

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

pub fn run<B: AutodiffBackend>(artifact_dir: &str, device: B::Device) {
    create_artifact_dir(artifact_dir);

    // Config
    let optimizer = AdamWConfig::new().with_weight_decay(1e-2);
}

