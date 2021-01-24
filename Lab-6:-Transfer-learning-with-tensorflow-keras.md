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

Everything you need to know to use Keras to build real-world machine learning solutions on this [link](https://keras.io/getting_started/intro_to_keras_for_engineers/)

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

* The main idea is to recognize if the parking car is with a vacant and where are occupied

![Free Bussy](https://github.com/MarshaGomez/colabCode/blob/main/Material/img/free-bussy.png)

* Train a CNN (binary classifier) that decides for each image extracted from each parking stall whether it is free or occupied
* Use transfer learning

![transfer data](https://github.com/MarshaGomez/colabCode/blob/main/Material/img/Transfer-data.png)


* For start, mount your drive to colab environment 

```py
#MIRCV 2021
from google.colab import drive
drive.mount('/content/gdrive')
```


* The main idea is to transform the class "Free" and "Bussy" in numeric 0, 1, etc

```py
import glob
import os
import numpy as np
import PIL

import tensorflow as tf
from tensorflow.keras import layers as L
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.preprocessing.image import load_img

from IPython.display import display
from tqdm.notebook import tqdm

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.svm import SVC, LinearSVC

np.random.seed(42)
tf.random.set_seed(42)

BASE_DIR = '/content/gdrive/My Drive/mircv2021/data/learning'
TRAIN_DATA_DIR = os.path.join(BASE_DIR, 'CNRPark')
TEST_DATA_DIR = os.path.join(BASE_DIR, 'CNRParkTest')

with open(os.path.join(BASE_DIR, "imagenet-classes.txt")) as f:
  CLASS_NAMES = f.read().splitlines()

TEST_IMAGE = os.path.join(BASE_DIR, 'cat.jpg')

BATCH_SIZE = 32
```

## Classification using the pretrained MobileNetV2 model

* In this exercise we will use the pretrained MobileNetV2 on the ImageNet dataset (a compact network pretrained on ImageNet (ILSVRC-2012) -- to classify an image.)

```py
model = tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3),
    include_top=True
)

model.summary()
```

* Printing input and output shapes

```py
print(model.input.shape)
print(model.output.shape)

input_size = model.input.shape[1:3]
```

The pretrained MobileNetV2 accepts `224 x 224` `float32` images with pixel values in the range `[-1, 1]`. Once we loaded the image into a uint8 numpy array, the line

```py
from tensorflow.keras.applications import mobilenet_v2

x = mobilenet_v2.preprocess_input(x)
```

* Converts it in `float32` in the pixel range `[-1, 1]`, that is equivalent to:

```py
x = (x / 127.5) - 1
```

* Load the image with Pillow package and classify it

```py
pil_image = load_img(TEST_IMAGE, target_size=input_size)
display(pil_image)

np_image = np.array(pil_image)  # uint8, [0, 255]
x = tf.keras.applications.mobilenet_v2.preprocess_input(np_image)  # float32, [-1, 1]
x = np.expand_dims(x, axis=0)  # add batch dimension
x.shape
```

* Training an image classifier with Tensorflow

```py
# classification with Tensorflow
predictions = model.predict(x)[0]  # there is only 1 image in the batch

# print the top 5 predictions
top5 = np.argsort(predictions)[::-1][:5]
top5_probabilities = predictions[top5]
for index, probability in zip(top5, top5_probabilities):
  print('{:.2f} {} (#{})'.format(probability, CLASS_NAMES[index], index))
```

* Dataset preparation:
* Load the images along with labels (subdirectory names) Train Test
* Split the Train dataset in train (80%) and validation (20%)
* Model A -- Fixed layers of pretrained MobileNetV2 + new fully-connected classifier on top
* Model B -- SVM on extracted features from pretrained MobileNetV2
* Model C – Fine-tune all layers of the pretrained MobileNetV2 network