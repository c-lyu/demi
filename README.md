<h1 style="text-align: center;">A Diffusion-based Expectation-Maximization Framework for Probabilistic Traffic Data Imputation</h1>


<img src="assets/em.png" alt="EM Framework" style="display: block; margin-left: auto; margin-right: auto; width: 100%; max-width: 800px;">


## Setup

1. **Install dependencies**. To install the required dependencies, run the following command:

    ```bash
    pip install -r requirements.txt
    ```

2. **Prepare datasets**. 

    - [METR-LA](https://graphmining.ai/temporal_datasets/METR-LA.zip)
    - [MADRID](https://datos.madrid.es/egob/catalogo/208627-0-transporte-ptomedida-historico)

    Extract and process the datasets in the `data/` directory. The resulting file structure should look like this:

    ```
    data/
    ├── madridspeed/
    │   ├── sensors_locations.csv
    │   ├── madrid_speed.h5
    │   ├── madrid_dist.npy
    ├── metr_la/
    │   ├── locations.csv
    │   ├── metr_la.h5
    │   ├── metr_la_dist.npy
    ```

## Usage

1. **Training**.

    ```bash
    python train.py --ckpt-dir ./models --model-config ./configs/model/embedformer.yaml --diffusion-config ./configs/diffusion/default.yaml --task-config ./configs/task/madv-3.yaml --training-config ./configs/training/default.yaml
    ```

2. **Evaluation**.

    ```bash
    python eval.py --em-iter 15 --ckpt-dir ./models --model-config ./configs/model/embedformer.yaml --diffusion-config ./configs/diffusion/default.yaml --task-config ./configs/task/madv-3.yaml --training-config ./configs/training/default.yaml
    ```

<img src="assets/arch.png" alt="algorithm" style="display: block; margin-left: auto; margin-right: auto; width: 100%; max-width: 800px;">

## References

If you find it helpful, please cite the following paper:

```bibtex
@article{lyu:demi-2025,
  title = {A Diffusion-based Expectation-Maximization Framework for Probabilistic Traffic Data Imputation},
  author = {Lyu, Cheng and Antoniou, Constantinos},
  year = {2025},
  journal = {IEEE Internet of Things Journal},
  doi = {https://doi.org/10.1109/JIOT.2025.3594996},
}
```
