class Config:
    datasets = ["MSL", "SMAP"]
    models = ["timesnet", "mamba"]
    
    window_size = 100
    batch_size = 64
    epochs = 30
    learning_rate = 1e-4
    
    device = "cuda"
    
    model_configs = {
        "timesnet": {
            "d_model": 256,
            "d_ff": 1024,
            "top_k": 3,
            "num_kernels": 4,
            "e_layers": 2,
            "dropout": 0.1
        },
        "mamba": {
            "d_model": 128,
            "d_state": 16,
            "d_conv": 4,
            "expand": 2,
            "n_layers": 2,
            "dropout": 0.1
        }
    }
    
    data_path = "./Datasets"
    save_path = "./checkpoints"
    results_path = "./results"