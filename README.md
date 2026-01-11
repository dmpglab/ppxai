# Privacy Preserving XAI
Source code for reproducing the experiments in [Towards Integration of Privacy Enhancing Technologies in Explainable AI](https://doi.org/10.1016/j.knosys.2025.115235) published in Elsevier Knowledge Based Systems.

## Dependencies
`innvestigate==2.1.2`, `shap==0.42.1`,`lime==0.2.0.1`, `quantus==0.5.3`,`sdv==1.10.0`,`numpy==1.23.5`, `pandas==1.5.3`,  `scikit-learn==1.2.0`,   `tensorflow==2.14.0`, `tensorflow-privacy==0.8.12`,`keras==2.14.0`

## Datasets and Target Models
The `./datasets` folder contains the raw data files of the Adult, Credit, Compas and Hospital datasets used in the experiments. 
The synthetic datasets using CTGAN, TVAE and Gaussian Copula methods can be generated using `SynDataGen_SDV` notebook.
The following notebooks can be used to generate the respective target models:
1. `BaselineNN` notebook to generate the non-private baseline neural networks.
2. `SynNN` notebook for models trained on synthetic data.
3. `DPNN` notebook for models trained with differential privacy.  

## XAI Methods
The following notebooks can be used to generate the respective XAI outputs:
1. `GradientExpl` for integrated gradients and SmoothGrad.
2. `ShapExpl` for SHAP.
3. `LimeExpl` for LIME.

## XAI Metrics
`XAIMetrics` notebook can be used to load the respective models and XAI for computation of faithfulness metrics.

## Post Model Noise
`PostModelNoise` notebook can be used to add noise to the explanations in the post-model stage.

## Citation
If you use the code in this repository, please cite our paper.

```bibtex
@article{allana2025pets,
  title={Towards integration of Privacy Enhancing Technologies in Explainable Artificial Intelligence},
  author={Allana, Sonal and Dara, Rozita and Lin, Xiaodong and Xiong, Pulei},
  journal={Knowledge-Based Systems},
  pages={115235},
  year={2025},
  publisher={Elsevier}
}
```