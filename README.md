# JKMNet: A configurable neural-network framework for environmental time-series prediction

`JKMNet` is a C++20 project for training and applying **feed-forward neural networks (MLP)** to environmental and time-series data.  
The framework supports **parallel ensemble training**, **Adam optimizer**, and **post-hoc prediction from saved weights**.

---

## ✨ Main Features
- Multi-layer perceptron (MLP) implementation with customizable architecture  
- Parallel ensemble training using OpenMP  
- Multiple training modes: online, batch, epoch-based  
- Transformations of inputs/outputs (e.g. MinMax, Z-score)  
- Saving and reloading of model weights for later predictions  
- CSV-based input/output for easy integration with other tools

---

## 📦 Requirements
- Linux or macOS (tested on Ubuntu 22.04)  
- `g++` with C++20 support  
- [OpenMP](https://www.openmp.org/) for parallel processing  
- [Eigen](https://eigen.tuxfamily.org/) for linear algebra (header-only library)  
- `make`

---

## 🧰 Installation

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/JKMNet.git
cd JKMNet
```

### 2. Compile the project
```bash
make
```
This will:
- create the `obj` and `bin` directories
- build the executable at `bin/JKMNet`

If you want to clean the build:
```bash
make clean
```

---

## 🧪 Running the program

### 🔹 1. Training + Testing Mode

To train an ensemble of MLPs and test it on other data:

```bash
./bin/JKMNet [threads]
```

Example:
```bash
./bin/JKMNet 4
```
This will train using 4 threads and save:
- trained weights  
- calibration and validation predictions  
- metrics per run  
- log files in `data/outputs/`

---

### 🔹 2. Prediction Mode

Once the model has been trained and weights are saved, you can run the prediction mode:

```bash
./bin/JKMNet predict
```
This will use the **default weights file** path specified in `settings/config_model.ini`.

You can also specify a custom weights file:

```bash
./bin/JKMNet predict data/outputs/weights/weights_final_1.csv
```

Optionally, you can specify the number of threads:
```bash
./bin/JKMNet predict data/outputs/weights/weights_final_1.csv 4
```

If the weight file doesn’t exist, the program will exit cleanly with a clear error message.

---

## ⚙️ Configuration

All model and training settings are specified in:
```
settings/config_model.ini
```

Example parameters:
```ini
[data]
data_file = data/inputs/input_data.csv
columns = T1, T2, T3, moisture

[model]
architecture = 8, 6, 4
activation = RELU
trainer = online

[training]
ensemble_runs = 20
max_iterations = 500
learning_rate = 0.001
train_fraction = 0.8
shuffle = true                 ; reorder the training patterns before every epoch
oversample_quantile = 0        ; 0 disables it; otherwise use 0 < q < 1
oversample_multiplier = 1      ; total occurrences of each selected output pattern

[paths]
weights_csv = data/outputs/weights/weights_final.csv
```

`shuffle` controls the logical training order. When enabled, each epoch uses a new
random permutation of the training patterns; validation and metric evaluation remain
in their original order. Oversampling is output-driven: the quantile is computed from
all finite `Y_train` entries, and a pattern is repeated when at least one output value
is above that quantile. `oversample_multiplier = 10` gives each selected pattern ten
total occurrences (the original plus nine copies) in every epoch. Validation patterns
are never duplicated.

The experimental `BIGTANH` activation is available in per-layer `activation` lists:
```ini
activation = BIGTANH, LINEAR
```
It computes `3t * tanh(x / (3t))`, with derivative `1 - tanh(x / (3t))^2`.
The positive `t` is the maximum absolute value in the **transformed calibration
inputs** (minimum `1e-8`), is shared by the ensemble, and is saved with the model
weights. For LSTM models it applies to the readout MLP, not to the LSTM cells;
past and future calibration windows are used to determine it.

### Persistence Index variants

Two persistence metrics are written for each output horizon. `PI` retains the
original rolling baseline, which uses the preceding observed series value for
every prediction. `PI_fixed` instead takes the last target observed before each
pattern's forecast origin and holds it constant across the complete forecast
horizon. It therefore evaluates a true fixed-origin multi-step prediction without
using future observations as baseline inputs. Both are available in final metric
files and `*_epochs` files; calibration baselines follow the same chronological
unshuffling as calibration predictions. For MLP models, the baseline comes from
the latest negative target-input offset (for example `-3` in `-10:-3`), or from
raw target offset `-1` if the target-input slot is empty. Samples with an invalid
baseline, observation, or prediction are skipped individually rather than turning
the entire `PI_fixed` value into NaN.

---

## 🧠 Example Workflow

1. Prepare your dataset as a CSV file.  
2. Configure the model architecture and paths in `config_model.ini`.  
3. Run training and testing:
   ```bash
   ./bin/JKMNet 4
   ```
4. Use the trained weights for prediction:
   ```bash
   ./bin/JKMNet predict
   ```
5. Check outputs in `data/outputs/`:
   - `weights/` — saved model weights  
   - `metrics/` — calibration and validation metrics  
   - `logs/` — per-run log files  
   - `*.csv` — predicted values

---

## 🧭 Project Structure

```
JKMNet/
├── src/                    # C++ source files
├── include/                # Header files
├── data/
│   ├── inputs/             # Input data
│   └── outputs/            # Outputs, logs, metrics
├── settings/               # Configuration files
├── Makefile
├── README.md
└── bin/                    # Compiled binary
```

---

## 🧑‍💻 Development Notes
- The modular structure allows easy extension with new optimizers or layer types (e.g., CNN or hybrid models).  
- Parallelization is handled via OpenMP (`#pragma omp parallel for`) for ensemble training.

---

## 📜 License
MIT License.  

---
