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

* Data for the Lab exercises: [Link](https://drive.google.com/u/0/uc?id=1p1KT-zvt6GjbmfP4biJFltIHv0SbGOJO&export=download)
* Exercise done: [Link](https://github.com/MarshaGomez/collabCode/blob/main/Code/Exercise3.ipynb)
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

* Complete the function `feature_2_text` using the function search of the previous lab session
   * `def features_2_text(img_f, top_k)`
   * It transforms (and returns) an image feature in STR form
      * _img_f_: feature image to be transformed
      * _top_k_: kx

```py
#TODO: STEP 1

pivots = np.loadtxt(PIVOTS_FILE)
pivot_ids = np.loadtxt(PIVOTS_ID_FILE)


def search(queryF, dataset, ids, k):
    cos_similarities = np.dot(dataset, queryF)
    result = zip(cos_similarities, ids)
    res = sorted(result, reverse=True)[:k]
    return res

#use pivots to transform features to Surrogare Text Representation (STR)
def features_2_text(img_f, top_k):
  #generate and return the STR of the img_f feature.
  #use the search function to retrieve the top_k nearest neighbor pivots
```

* Index (with whoosh) the whole dataset using permutation-based indexes and *kx-NN* on pivots, *KX=10*
   * Read the two numpy arrays _descriptors_ and _ids_, and
      * Generate the corresponding STR (by means of `features_2_text`)
      * Index them using a two-fielded whoosh schema with _TEXT_ `(analyzer=KeywordAnalyzer)` and _ID_

```py
#TODO: STEP 2

#Whoosh indexing
#Initialize the Whoosh index (see Exercise1)
#call features_2_text to transform the image features to STR
#index the STR of all images into the Whoosh index
```

* Query whoosh index using permutation-based indexes for queries, kq= 10, visually compare result versus sequential scan. Try to increase kx and/or kq and visually compare results
   * Basic (simple search SRT)
      * Modify the search of Lab 1 to search Img using STR
   * Advanced (reordering)
      * Solution 1 + reorder the result set using the original features
   * Expert (SRT + metadata and reordering)
      * Solution 2 + merge in whoosh the image metadata

```py
#TODO: STEP 3

#Whoosh searching
img_query = IMG_FOLDER + "/000000321557.jpg"
#Extract the feetures of img_query.
#Transform the features to STR
#Perform a Whoosh search and call display_results to show the search results
```

* We reuse the code of the previous Lab Session
* Optional step: reorder results set
   * Try to reorder the result set based on the “real” distances of the features with the query

```py
# Optional reordering task

#get the IDs of images found by whoosh in hit
#transforms IDs into index positions in the results_descriptors
#to get the corresponding image features
#reorder the features using the search and
#show the result

display_results(reordered)
```

