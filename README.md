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

## 2. Development Roadmap

### Phase 1: Prepare a Reviewable Project

**Goal:** Prepare the implementation for the upcoming meeting.

**Main Tasks:**

- [ ] Fix remaining issues in `seq2seq.py`.
- [ ] Run and verify all unit tests locally.
- [ ] Organize the project into a reproducible Python repository.
- [ ] Complete the `README.md` documentation.
- [ ] Push the project to GitHub.
- [ ] Prepare a live demonstration of at least one model.
- [ ] Explain input/output formats and differences between the four architectures.

### Phase 2: Improve Model Design and Testing

**Goal:** Develop a reliable candidate contribution to TorchGeo.

**Main Tasks:**

- [ ] Discuss whether a unified `network_type` API is appropriate.
- [ ] Determine whether Teacher Forcing should use a consistent interface across recurrent and Transformer architectures.
- [ ] Improve input validation and error handling.
- [ ] Support variable-length time series.
- [ ] Implement Padding Masks.
- [ ] Introduce actual temporal encoding for irregular observations.
- [ ] Support different input and prediction feature dimensions.
- [ ] Expand unit tests and verify code coverage.

### Phase 3: Real-World Experiments and TorchGeo Integration

**Goal:** Transform the prototype into a merge-ready TorchGeo contribution.

**Main Tasks:**

- [ ] Select a meaningful time-series forecasting dataset.
- [ ] Establish consistent training, validation, and test splits.
- [ ] Compare RNN, GRU, LSTM, and Transformer under consistent training budgets.
- [ ] Define appropriate evaluation metrics.
- [ ] Conduct experiments and analyze model performance.
- [ ] Adapt the implementation to TorchGeo coding conventions.
- [ ] Integrate model exports and documentation.
- [ ] Configure and validate Continuous Integration (CI).
- [ ] Prepare a Pull Request (PR) to the official TorchGeo repository.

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

## Key features

- A shared `Seq2Seq` interface with `Encoder` and `Decoder` classes.
- RNN / GRU / LSTM: final encoder hidden states initialize a recurrent autoregressive decoder.
- Transformer: encoder memory, learnable positional embeddings, causal masked target self-attention, and cross-attention in the decoder.
- Recurrent teacher forcing with a configurable probability; full shifted-target teacher forcing for Transformer training when future labels are supplied.
- Autoregressive inference without access to future ground truth.
- Unit tests for tensor shapes, forward/backward passes, teacher forcing, causal masking, error handling, and legacy API compatibility.
- Small end-to-end sine forecasting experiment with a persistence baseline and optional plots.


## Proposed next steps

1. Review unified Encoder/Decoder API design and align with maintainer expectations.
2. Confirm teacher forcing semantics across architectures and add any missing tests.
3. Benchmark on a meaningful time-series dataset (preferably remote-sensing time series).
4. Integrate into TorchGeo conventions (imports, documentation, linting, broader test matrix) and prepare a PR when appropriate.
