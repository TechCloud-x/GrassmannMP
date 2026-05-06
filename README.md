# GrassmannMP: Grassmann Manifold Learning for Multi-player Stackelberg Games

## 📖 Teaser

![kg_translator](./assets/teaser.png)



## ⚙️ Environment

1. **Install requirements:**

```bash
conda create -n GrassmannMP python=3.11
conda activate GrassmannMP
pip install -r requirements.txt
```


## 📁 Data
-   create `saved_data` to save the experiment results
-   create `saved_models` to save the `.pkl` model

## 🔍 GrassmannMP and 📊 Evaluation

### multi-player NPG

Run `run_main_muti_npg.sh` to train and test on **multi-player NPG**

```bash
sbatch run_main_muti_npg.sh

```

### multi-player R1 Stackelberg

Run `run_main_muti_stack1.sh` to train and test on **multi-player R1 Stackelberg**

```bash
sbatch rrun_main_muti_stack1.sh

```
