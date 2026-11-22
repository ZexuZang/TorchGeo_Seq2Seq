# TorchGeo Seq2Seq Prototype

## 1. Current Progress
A unified **sequence-to-sequence forecasting** implementation in PyTorch, supporting four architecture choices: **RNN, GRU, LSTM, and Transformer**. The implementation and tests were developed as an extension of the unfinished Seq2Seq work proposed for TorchGeo.

### 1.1 Model Implementation
The implementation includes a unified Encoder/Decoder structure, Transformer positional embeddings, causal masking, cross-attention, and autoregressive forecasting.

### 1.2 Testing System: Beyond Tensor Shapes

The unit tests cover not only tensor shapes but also key algorithmic behaviors:

- Output tensor shapes and backward propagation.
- Temporal alignment of Teacher Forcing.
- Model behavior when Teacher Forcing is disabled.
- Verification that inference does not use ground-truth future data.
- Transformer Causal Mask.
- Transformer Target Shift during training.
- Backward compatibility of the default LSTM API.

### Phase 1: Improve Model Design and Testing
=======
### 1.3 TempCNN Implementation

Implemented a configurable Temporal Convolutional Neural Network (TempCNN) for time-series forecasting.

- Supports configurable convolutional layers, hidden channels, and kernel sizes.
- Uses Conv1d layers with ReLU activation for temporal feature extraction.
- Uses adaptive average pooling and a fully connected layer for direct multi-step forecasting.
- Supports variable-length input sequences without requiring an Encoder-Decoder architecture.
- Provides a CNN-based baseline for comparison with RNN, GRU, LSTM, and Transformer.

### 1.4 Real-World Forecasting Experiments

Evaluated five neural network architectures (RNN, GRU, LSTM, Transformer, and TempCNN) on the TorchGeo AirQuality dataset.
>>>>>>> 824b92a (Add TempCNN and AirQuality forecasting experiments)

**Experimental Setup:**
- Dataset: TorchGeo AirQuality
- Input: 24 historical time steps
- Prediction: 6 future time steps
- Feature: PT08.S1(CO)
- Data split: Chronological 70% / 15% / 15% (Train / Validation / Test), with gaps between windows
- Optimizer: Adam
- Learning rate: 0.001
- Training epochs: 20
- Evaluation metrics: MAE and RMSE



<<<<<<< HEAD
### Phase 2: Real-World Experiments and TorchGeo Integration
=======
## 2. Experimental Results
>>>>>>> 824b92a (Add TempCNN and AirQuality forecasting experiments)

We evaluated five neural network architectures (RNN, GRU, LSTM, Transformer, and TempCNN) against a Persistence Baseline on the TorchGeo AirQuality dataset.

### 2.1 Quantitative Results

| Model | Test MAE ↓ | Test RMSE ↓ |
|---|---:|---:|
| Persistence Baseline | 131.6625 | 182.2797 |
| RNN | 90.3773 | 122.4614 |
| GRU | 87.4302 | 115.7801 |
| LSTM | 87.5504 | 116.1843 |
| Transformer | 90.0515 | 121.1307 |
| **TempCNN** | **84.2038** | **112.1256** |

### 2.2 Model Comparison

The following figure compares the prediction errors of all six methods.

![AirQuality Model Comparison](src/model_comparison.png)

### 2.3 Key Findings

- **All five neural network architectures outperform the Persistence Baseline** in both MAE and RMSE, demonstrating improved multi-step forecasting performance under the current experimental setup.
- **TempCNN achieves the best overall performance**, with the lowest Test MAE (84.2038) and RMSE (112.1256).
- **GRU and LSTM achieve competitive results**, with Test MAE values of 87.4302 and 87.5504, respectively.
- **Transformer achieves the lowest training loss among the four Seq2Seq architectures**, but exhibits larger fluctuations in validation performance, suggesting a potential discrepancy between teacher-forced training and autoregressive inference.
- The experiments demonstrate that recurrent, attention-based, and convolutional architectures can all be applied to multi-step time-series forecasting within the developed framework.

### 2.4 Limitations

- **Single-run evaluation:** Results are based on initial experiments without repeated random seeds. Additional runs are required to evaluate statistical stability.
- **Potential data leakage:** The TorchGeo AirQuality dataset applies interpolation to the full time series before dataset splitting. A leakage-safe preprocessing pipeline is needed for rigorous benchmarking.
- **Limited forecasting scope:** Experiments currently use one sensor feature, 24 historical time steps, and a 6-step prediction horizon.
- **Model capacity differences:** The architectures have different parameter counts, so equal hidden dimensions do not necessarily imply equal model complexity.
- **Further validation required:** Additional datasets, prediction horizons, and hyperparameter experiments are needed to assess generalization.


## 3. Questions for Discussion

1. **Unified Encoder/Decoder Architecture**
   - Is the unified Encoder/Decoder design appropriate for TorchGeo?

2. **API Design**
   - Should the public API use `network_type` or retain the original `rnn_type`?

3. **Teacher Forcing**
   - Should Teacher Forcing be unified across RNN, GRU, LSTM, and Transformer?

4. **Benchmark Dataset**
   - Which real-world time-series dataset should be used to evaluate the four architectures?

5. **Contribution Strategy**
   - Should we continue the existing Seq2Seq Pull Request or create a new PR?


## Key Features

- Unified `Seq2Seq` architecture supporting RNN, GRU, LSTM, and Transformer.
- Configurable `TempCNN` with Conv1d layers for direct multi-step forecasting.
- Teacher forcing during training and autoregressive inference for Seq2Seq.
- Unit tests covering tensor shapes, gradients, causal masking, and model behavior.
- Training and evaluation on the TorchGeo AirQuality dataset.
- Comparison of five neural networks against a Persistence Baseline using MAE and RMSE.
- All five models outperform Persistence in initial experiments, with TempCNN achieving the lowest prediction error.
- Visualization of experimental results with plots and tables.



## Proposed Next Steps

1. Extend experiments to multiple random seeds and forecasting horizons.
2. Evaluate the models on additional real-world time-series datasets.
3. Adapt Seq2Seq and TempCNN to TorchGeo coding conventions, documentation, and testing requirements.
4. Discuss the API design and existing Seq2Seq PR with TorchGeo maintainers before submitting a contribution.