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

* Index images using their Surrogate Text Representation with the *KeywordAnalyzer* analyzer.
* For querying you must exploit the same procedure of STR generation using *kq* Nearest Neighbor pivots.

## Exercise 3

* Generate 100 *(NUM_PIVOTS)* random pivots from image features of the dataset. 
   * Create a list of random pivots descriptors (the `pivots` variable)
   * Use the `np.random.choice` function of the `numpy` library to generate a random sample of *NUM_PIVOTS* from the dataset
   * We then save the privots features and id in *PIVOTS_FILE* and *PIVOTS_ID_FILE*, respectively

```py
#TODO: STEP 0

#make pivots
# get NUM_PIVOTS integers between 0 and len(descriptors)-1 without repetitions
# use the pivot array indices as pivot ids
if not os.path.exists(PIVOTS_FILE):

  pivots = None
  pivot_ids = None

  np.savetxt(PIVOTS_FILE, pivots)
  np.savetxt(PIVOTS_ID_FILE, pivot_ids)
```

* Index (with whoosh) the whole dataset using permutation-based indexes and *kx-NN* on pivots, *KX=10*
* Query whoosh index using permutation-based indexes for queries, kq= 10, visually compare result versus sequential scan. Try to increase kx and/or kq and visually compare results
* We reuse the code of the previous Lab Session


