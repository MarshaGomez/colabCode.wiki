# LAB 6: Multimedia Information Retrieval and Computer Vision

## Transfer learning with tensorflow keras

* It is rarely necessary to train a CNN from scratch, typically we start from a pre-trained network on a large dataset such as ImageNet.
* Possible approaches:
  * Use the CNN as feature extractor and train a linear classifier (e.g. Linear SVM or Softmax classifier) on the features extracted from the new dataset
  * Fine-tune the weights of the pretrained CNN by continuing the backpropagation
* It is motivated by the observation that the earlier features of a CNN contain more generic features (e.g. edge detectors or color blob detectors) that should be useful to many tasks, but later layers of the CNN becomes progressively more specific to the details of the classes contained in the original dataset.

## Machine learning Python frameworks
* **Scikit-Learn** implements many Machine Learning algorithms efficiently and is very easy to use.

* **TensorFlow** is a more complex library for distributed numerical computation created at Google. It makes it possible to train and run very large neural networks efficiently by distributing the computations across potentially hundreds of multi-GPU servers.

* **Keras** is a high-level Deep Learning API that makes it very simple to train and run neural networks. It can run on top of either TensorFlow, Theano or Microsoft Cognitive Toolkit (formerly known as CNTK). However, now it is the official interface of TensorFlow 2.

### Scikit-Learn

### TensorFlow

### Keras
It is included in TensorFlow 2 is a complete ecosystem comprised of TensorFlow Lite and TensorFlow Extended for development production machine learning pipelines.

#### The typical transfer-learning workflow

* Instantiate a base model and load pre-trained weights into it.
* Freeze all layers in the base model by setting trainable = False.
* Create a new model on top of the output of one (or several) layers from the base model.
* Train your new model on your new dataset.


#### Fine-tuning
* Once your model has converged on the new data, you can try to unfreeze all or part of the base model and retrain the whole model end-to-end with a very low learning rate.
* This is an optional last step that can potentially give you incremental improvements.
* It could also potentially lead to quick overfitting -- keep that in mind.

## Exercise 6
* Data for the Lab exercises: [Link](https://drive.google.com/u/0/uc?id=1p1KT-zvt6GjbmfP4biJFltIHv0SbGOJO&export=download)
* Exercise done: [Link](https://github.com/MarshaGomez/colabCode/blob/main/Code/Exercise6.ipynb)
* Complete the parking occupancy detenction CNN

* Objective: Vacant or Occupied?



*
*
*
*
*


