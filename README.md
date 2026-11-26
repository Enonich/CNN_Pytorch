# PyTorch Image Classification Projects

This codebase is a collection of four independent Jupyter notebook projects exploring image classification with PyTorch. The projects progress from a fully connected network to convolutional and transfer-learning approaches, using MNIST digits, CIFAR-10 objects, and flower photographs.

## Project gallery

<table>
  <tr>
    <td align="center"><img src="./cifar-cnn/notebook_ims/cifar_data.png" width="300" alt="Example CIFAR-10 classes"><br>CIFAR-10 classes</td>
    <td align="center"><img src="./cifar-cnn/notebook_ims/2_layer_conv.png" width="300" alt="Convolution and pooling layers"><br>CNN feature extraction</td>
    <td align="center"><img src="./transfer_learning/flower_photos/test/daisy/14350958832_29bdd3a254.jpg" width="300" alt="Daisy from the flower dataset"><br>Flower classification data</td>
    <td align="center"><img src="./transfer_learning/notebook_ims/vgg_16_architecture.png" width="300" alt="VGG-16 architecture"><br>VGG16 transfer learning</td>
  </tr>
</table>

## Projects

### MNIST: Multi-Layer Perceptron

[`mnist-mlp/mnist_mlp.ipynb`](./mnist-mlp/mnist_mlp.ipynb) trains a multi-layer perceptron to classify handwritten digits. It includes data inspection, training, test evaluation, per-class accuracy, and a validation-based training/checkpoint workflow.

### CIFAR-10: Convolutional Neural Network

[`cifar-cnn/cifar10_cnn_.ipynb`](./cifar-cnn/cifar10_cnn_.ipynb) builds a CNN with convolution, max-pooling, fully connected, and dropout layers to classify ten categories of small color images. It includes data augmentation, validation-based checkpointing, test metrics, and prediction visualization.

### Transfer Learning: Flower Classification with VGG16

[`transfer_learning/Transfer_Learning.ipynb`](./transfer_learning/Transfer_Learning.ipynb) adapts an ImageNet-pretrained VGG16 model to classify five flower categories. The convolutional feature extractor is frozen, and the classifier is adapted and trained for the flower task.

### Transfer-Learning Experiment: VGG16 vs. ResNet-18

[`transfer_learning/Transfer_Learning_colab.ipynb`](./transfer_learning/Transfer_Learning_colab.ipynb) is the Colab-based experiment notebook. It compares transfer learning with ImageNet-pretrained VGG16 and ResNet-18, including improved image transforms, fine-tuning, early stopping, test evaluation, and side-by-side confusion matrices.

## Running the notebooks

Install the shared Python dependencies:

```bash
python -m pip install torch torchvision numpy matplotlib jupyter
```

Start Jupyter from the project directory so its relative data and image paths resolve correctly. For example:

```bash
cd mnist-mlp
jupyter notebook mnist_mlp.ipynb
```

For CIFAR-10, enter `cifar-cnn` and run `jupyter notebook cifar10_cnn_.ipynb`. For flower classification, enter `transfer_learning` and run `jupyter notebook Transfer_Learning.ipynb`. To reproduce the extended Colab experiment and VGG16/ResNet-18 comparison, open `Transfer_Learning_colab.ipynb` in Google Colab or Jupyter.

MNIST and CIFAR-10 are loaded through torchvision. The flower notebook expects a local `flower_photos/` directory beside the notebook, with `train/` and `test/` subdirectories and one folder per class. See that notebook for the dataset source and expected class folders.

The notebooks use CUDA when available where GPU support is configured; otherwise, they can run on CPU. The first run may download datasets or pretrained VGG16/ResNet-18 weights.
