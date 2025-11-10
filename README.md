# pFedMMA with Dynamic Shared Adapter Aggregation (DSA)

An improved version of **pFedMMA: Personalized Federated Fine-Tuning with Multi-Modal Adapter for Vision-Language Models** that incorporates **Dynamic Shared Adapter Aggregation (DSA)** — a novel approach to intelligently combine client updates based on their data similarity, making federated learning more accurate and robust.

Original paper: [[pFedMMA]](https://arxiv.org/pdf/2507.05394)

![pFedMMA-pipeline](pFedMMA.png "pFedMMA-pipeline")

## 🚀 Novel Contribution: Dynamic Shared Adapter Aggregation (DSA)

This implementation extends the original pFedMMA framework with **Dynamic Shared Adapter Aggregation (DSA)**, which:

- **Intelligently aggregates client updates** based on data distribution similarity rather than simple averaging
- **Adaptively weights contributions** from different clients to improve global model quality
- **Enhances robustness** to non-IID (non-independent and identically distributed) data across clients
- **Improves convergence** and final model accuracy in heterogeneous federated learning scenarios

The DSA mechanism analyzes the statistical properties of client data and dynamically adjusts aggregation weights, ensuring that similar clients have more influence on each other's model updates while maintaining personalization benefits.
## 📋 Requirements

- Python 3.8+
- PyTorch 1.10+
- CUDA (for GPU acceleration)
- Additional dependencies listed in requirements (if available)

## 🎯 How to Run

You can run `federated_main.py` with specified arguments to train the model with DSA aggregation.

## 📊 Data Preparation

Please follow the instructions at [CoOp](https://github.com/KaiyangZhou/CoOp/blob/main/DATASETS.md) to prepare the following datasets:
- SUN397
- Caltech101
- OxfordPets
- Flowers102
- Food101
- DTD
- UCF101

### CIFAR Datasets
For **CIFAR-10** and **CIFAR-100** datasets:
- Download and unzip data under the `DATA/` directory, OR
- Simply run experiments — the program will download data automatically

### Domain Shift Datasets
For **DomainNet** and **Office-Caltech10** datasets, please follow the dataset instructions described in [FedBN](https://github.com/med-air/FedBN/blob/master/README.md). 

## 🔧 Training

### Configuration
- `--root`: Path to the dataset directory
- `--config-file`: Specifies which configuration file to use

You can customize training parameters such as:
- Number of shots
- Number of users/clients
- Learning rate
- Communication rounds

Modify the `cfg` settings in the scripts or pass custom arguments directly.

### 🚀 Running Examples

#### Base-to-Novel Class Generalization
```bash
bash scripts/base2new.sh
```

#### Model Evaluation on Feature & Label Shifts
```bash
bash scripts/DomainNet.sh
```

#### CIFAR-10/CIFAR-100 Experiments
```bash
bash scripts/pfedmma_cifar.sh
```

## 📈 Expected Improvements with DSA

The Dynamic Shared Adapter Aggregation mechanism provides:
- **Better accuracy** on heterogeneous (non-IID) data distributions
- **Faster convergence** compared to vanilla federated averaging
- **Improved personalization** while maintaining global knowledge
- **Enhanced robustness** to client data variability

## 🙏 Acknowledgement

We would like to thank the authors for releasing the public repositories:
- [MMA (Multi-Modal Adapter)](https://github.com/ZjjConan/VLM-MultiModalAdapter)
- [FedPGP](https://github.com/TianyuCuiOvO/FedPGP/tree/main)
- [CoOp](https://github.com/KaiyangZhou/CoOp)

This work builds upon and extends the original pFedMMA framework with novel Dynamic Shared Adapter Aggregation.

## 📝 Citation

If you find this project helpful, please consider citing the original pFedMMA paper:

```bibtex
@article{ghiasvand2025pfedmma,
  title={pFedMMA: Personalized Federated Fine-Tuning with Multi-Modal Adapter for Vision-Language Models},
  author={Ghiasvand, Sajjad and Alizadeh, Mahnoosh and Pedarsani, Ramtin},
  journal={arXiv preprint arXiv:2507.05394},
  year={2025}
}
```

## 📧 Contact

For questions about the DSA implementation or issues with the code, please open an issue in this repository.

## 📄 License

This project follows the same license as the original pFedMMA implementation.
