use burn::{
    data::{
        dataloader::{DataLoader, DataLoaderBuilder, batcher::Batcher},
        dataset::{Dataset, InMemDataset}
    }, 
    tensor::{Int, Tensor, TensorData, backend::Backend},
};
use csv::{Reader};
use std::{
    collections::HashSet, 
    error::Error,
    marker::PhantomData, sync::Arc};
type MyBackend = burn::backend::Wgpu;

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
pub struct CSVItem {
    pub features: Vec<f64>,
    pub labels: i8
}

#[derive(Clone, Debug)]
pub struct CSVBatchItem<B: Backend> {
    pub features: Tensor<B, 4>,  // [Batch size, 1, 28, 28]
    pub labels: Tensor<B, 1>  // [Batch size, 1]
}

#[derive(Clone)]
pub struct CSVBatcher<B: Backend> {
    _b: PhantomData<B>
}
// PhantomData is just there to keep the compiler happy about the unused B.
impl<B: Backend> CSVBatcher<B> {
    pub fn new() -> Self {
        Self { _b: PhantomData }
    }
}

impl<B: Backend> Batcher<B, CSVItem, CSVBatchItem<B>> for CSVBatcher<B> {
    fn batch(&self, items: Vec<CSVItem>, device: &burn::prelude::Device<B>) -> CSVBatchItem<B> {
        let batch_size = items.len();
        
        // Flatten input
        let flatten_features: Vec<f64> = items.iter()
                .flat_map(|item| item.features.clone())
                .collect();
        
        // Flatten label
        let flatten_labels: Vec<f32> = items.iter()
                .map(|item| item.labels.clone() as f32)
                .collect();

        
        let features = Tensor::<B, 1>::from_floats(flatten_features.as_slice(), device)
            .reshape([batch_size, 1, 28, 28]);

        let labels = Tensor::<B, 1>::from_floats(flatten_labels.as_slice(), device);

        CSVBatchItem { features, labels }
    }   
}

pub fn data_processing(path: &str) -> Result<InMemDataset<CSVItem>, Box<dyn Error>>  {
        // let mut X: Vec<Vec<f64>> = Vec::new();
        // let mut y: Vec<i8> = Vec::new();
    let mut items =  Vec::new();

    let mut data: Reader<std::fs::File> = Reader::from_path(path).unwrap();
    
    let header = data.headers().unwrap();
    
    let label_idx = header.iter().position(|h| h == "label").unwrap();
    

    for record in data.records() {
        let result = record.unwrap();

        // Feature
        let feature: Vec<f64> = result.iter()
                                        .enumerate()
                                        .filter(|(i, _)| *i != label_idx)
                                        .map(|(_, val)| val.parse::<f64>().unwrap())
                                        .collect();
        // X.push(features);                       

        // Label
        let value = result[label_idx]
                                .to_string()
                                .parse::<i8>()
                                .map(|x| if x > 8 {x - 1} else {x})
                                .expect("Not valid number");
        // y.push(value);

        items.push(CSVItem {
            features: feature,
            labels: value
        });

    }
    // Ok((X, y))
    Ok(InMemDataset::new(items))
}


pub fn create_dataloader(train_path: &str,
                        val_path: &str) -> Result<
                                                (
                                                    Arc<dyn DataLoader<MyBackend, CSVBatchItem<MyBackend>>>, 
                                                    Arc<dyn DataLoader<MyBackend, CSVBatchItem<MyBackend>>>
                                                ), 
                                            Box<dyn Error>> {
    const BATCH_SIZE: usize = 32;
    // Define my backend

    let train_dataset: InMemDataset<CSVItem> = data_processing(train_path).unwrap();
    let val_dataset: InMemDataset<CSVItem> = data_processing(val_path).unwrap();

    let train_batcher = CSVBatcher::<MyBackend>::new();
    let train_loader = DataLoaderBuilder::new(train_batcher)
                            .batch_size(BATCH_SIZE)
                            .shuffle(42)
                            .num_workers(1)
                            .build(train_dataset);
    
    let val_batcher = CSVBatcher::<MyBackend>::new();
    let val_loader = DataLoaderBuilder::new(val_batcher)
                            .batch_size(BATCH_SIZE)
                            .num_workers(1)
                            .build(val_dataset);

    Ok((train_loader, val_loader))
}

fn main ()  {
    let start = std::time::Instant::now();
    let path = r"C:\Users\ADMIN\Documents\practice_DL\data\sign_mnist_test.csv";
    // let (X, y) = data_processing(path).unwrap();
    let elapsed = start.elapsed();

    println!("Time: {:.4}s", elapsed.as_secs_f64());
}


