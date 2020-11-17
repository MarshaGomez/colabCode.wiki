# LAB 3: Multimedia Information Retrieval and Computer Vision

## Content Based Image Retrieval with Whoosh

### Surrogate Text Representation (STR)

The STR of an object is a space-separated concatenation of some alphanumeric codeword selected from a pre-defined dictionary. We will use Whoosh to develop a Content Based Image Retrieval index using Surrogate Text Representation (STR) on deep convolutional features:

* Reference objects (Pivots) and STR
* Whoosh Indexing
* Whoosh Searching

#### STR technique

* Randomly select from a feature dataset a subset of reference objects and assign them a sequential id.

![str](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/str.PNG)

* For each image feature _O_ to index use the sequential scan to find the kx Nearest Neighbor pivots. The codewords in the codebook in this example are just numbers. However, any unique alphanumeric string is fine.

![KNN_pivots](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/KNN_pivots.PNG)

* Create a text document by repeating pivot codewords according to their ranking.

![text_document](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/text_document.PNG)





