# LAB 1: Multimedia Information Retrieval and Computer Vision

## Whoosh indexing and searching
### Text retrieval with whoosh

This section designed a full-text retrieval method for spatial attribute data and document information to improve the efficiency of searching. Introduced the full-text retrieval technology and Whoosh full-text retrieval engine at first. The results show that the retrieval efficiency of Whoosh full-text retrieval engine is higher than the database fuzzy query method, which can prove the feasibility of Whoosh for searching unstructured spatial data.

#### What is Whoosh?

* Whoosh is a fast, pure Python search engine library.
* Whoosh is not really a search engine, it’s a programmer library for creating a search engine.
* You can read more about [Whoosh](https://whoosh.readthedocs.io/en/latest/intro.html).

#### Whoosh schema

* The schema specifies the fields of documents in an index.
* Each document can have multiple fields, such as title, content, url, date, etc.

```py
# 1 name - 2 Type - 3 Attribute
schema = Schema(from_addr=ID(stored=True),
                to_addr=ID(stored=True),
                subject=TEXT(stored=True),
                body=TEXT(analyzer=StemmingAnalyzer()),
                tags=KEYWORKD)
```

* Attributes of the fields can be
  * **Indexed,** so that can be searched
  * **Stored,** so that the field value is available in search results
  * **Analyzer,** *(if indexed)*
  
* Multiple attributes are also allowed:

```py
body=TEXT(analyzer=StemmingAnalyzer(), stored=TRUE)
```

##### TEXT field type

* This type is for full text
* Text *analysis*:
  * it uses *StandardAnalyzer* by default. To specify a different analyzer: 

```py
body=TEXT(TEXT(analyzer=analysis.StemmingAnalyzer(), stored=TRUE)
```

* Phrases
  * By default, TEXT fields *store position information* for each indexed term, to allow you to search for phrases (by enclosing the text in quotation marks). If you want to turn it off use `TEXT(phrase=False)`

* Storing 
  * By default, TEXT fields are *not stored.* Use `TEXT(stored=True)` to specify that the text should be stored in the index.

##### ID field type

* The ID field type simply indexes the entire value of the field as a single unit (that is, it doesn’t break it up into individual terms).
* It is searchable
  * Use ID for fields like *url or path* (the URL or file path of a document)
* By default, ID fields are *not stored*

##### Other built-in field types

* `whoosh.fields.NUMERIC`:
  * This field stores int, long, or floating-point numbers in a compact, sortable format
* `whoosh.fields.DATETIME`:
  * This field stores datetime objects in a compact, sortable format.
* `whoosh.fields.BOOLEAN`:
  * This simple filed indexes boolean values and allows users to search for *yes, no, true, false, 1, 0, t or f*.

#### Creating a Schema

```py
from whoosh.fields import Schema, TEXT, KEYWORD, ID, STORED
from whoosh.analysis import StemmingAnalyzer

schema = Schema(from_addr=ID(stored=True),
                to_addr=ID(stored=True),
                subject=TEXT(stored=True),
                body=TEXT(analyzer=StemmingAnalyzer()))
```

#### Create/Open Index

* To create an *index* in a directory of your filesystem:

```py
index.create_in
```

* To open an existing index in a directory:

```py
index.open_dir
```

Example:

```py
import os, os.path
from whoosh import index

if not os.path.exists("indexdir"):

os.mkdir("indexdir")

# Creating index object
ix = index.create_in("indexdir", schema)
```

#### Indexing documents

* To *add documents* to the just created index use an *IndexWriter* object.
* The easiest way to get the *IndexWriter* is to call `Index.writer()`:

```py
# Index object
writer = ix.writer()
```

* The IndexWriter’s to add documents method (`writer.add_document()`) accepts *keyword* arguments to specify the field name and the corrisponding value:

```py
writer.add_document(title=u"My document", 
                    content=u"This is my document!", 
                    path=u"/a", 
                    tags=u"first short",
                    icon=u"/icons/star.png")
```

* Calling `commit()` on the *IndexWriter* saves the added documents to the index:

```py
writer.commit()
```

#### How to search

* Once you’ve created an index and added documents to it, you can search for those documents.

```py
try:
  # Index Object
  searcher = ix.searcher()
  ...
finally:
  searcher.close()
```

* Also, more compact form:

```py
with ix.searcher() as searcher:
  ...
```

* Example:
```py
from whoosh.qparser import QueryParser

# Default field to look for
qp = QueryParser("title",schema=ix.schema)
q = qp.parse(u"hello world")

with ix.searcher() as searcher:
  # Result Object and query object
  results = searcher.search(q)
```

## Dummy example step by step

* Data for the Lab exercises: [Link](https://drive.google.com/u/0/uc?id=1p1KT-zvt6GjbmfP4biJFltIHv0SbGOJO&export=download)

* Dummy exercise done: [Link](https://github.com/MarshaGomez/collabCode/blob/main/Code/Dummy1.ipynb).

* For start, download the data for this exercise, create the base folder **mircv2021** on the root of your drive.
* Then, mount your drive in [Google Colab](https://colab.research.google.com/):

```py
#MIRCV 2021
from google.colab import drive
drive.mount('/content/gdrive')
```

* Install whoosh

```py
!pip install whoosh
```

* Create the index

```py
from whoosh import index
from whoosh.fields import *
from whoosh.analysis import *
from whoosh import qparser
import os, os.path

BASE_DIR = '/content/gdrive/My Drive/mircv2021'
INDEX_NAME = 'coco'

schema = Schema(text=TEXT(analyzer=KeywordAnalyzer(),vector=True,stored=True), id=ID(stored=True))

if not os.path.exists(BASE_DIR + "/out"):
  os.mkdir(BASE_DIR + "/out")

if not os.path.exists(BASE_DIR + "/out/prova"):
  os.mkdir(BASE_DIR + "/out/prova")

ix = index.create_in(BASE_DIR + "/out/prova", schema)

print('creating' + INDEX_NAME + 'index...')
```

* Indexing a record

```py
writer = ix.writer()

ID = '12345'
writer.add_document(text=u"hello world!", id=ID)

print(ID+' indexed')
writer.commit()

print('indexing done')
```

* The search

```py
searcher = ix.searcher()

# Field to look for. For instance: text:hello title:red you can also use and or not logic operators 
txt = 'text:hello'

# Group: Default logic operator
# Text: Default field
parser = qparser.QueryParser("text", ix.schema, group=qparser.AndGroup)
txt_query = parser.parse(txt)
res = searcher.search(txt_query)

print(res[0])
print(res[0].score)
```

* In general, make a for loop over the hit list to get all items

```py
for hit in res:
  score = hit.score 
  id = hit["id"]
  text = hit["text"]
  print(id,":",text,'score: ', score)
```

## Exercise 1

* Exercise done: [Link](https://github.com/MarshaGomez/collabCode/blob/main/Code/Exercise1.ipynb).

* Index a whole set of Images text metadata using Whoosh
* Try to query
* Try different queries:
  * Boolean, phrases, etc
* Use **mircv2021** dataset, image folder **mircv2021>data>coco_img**. You can see the filename are 12 characters (.e.g. *0000000267300.jpg*)

![coco_img](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/dataset.PNG)

* Text folder **mircv2021>data>txt**. The filename is *captions.properties*. Tip: use the zfill method to fill with zeros.

![Txt](https://github.com/MarshaGomez/collabCode/blob/main/Material/img/txt.PNG)

* Create a new index called *coco*
* Open and read line-by-line the line-based file captions.properties
* For each line insert a new Whoosh doc composed of two fields:
  * **ID**: (the id of the image, i.e., the number before the *=*)
  * **TEXT**: the line in *captions.properties*
* To read line-by-line a text file, you can use the built-in Python functionality that allows one to read and iterate over text files.
* Complete the cell containing the search
* Put the query in a string, eg: `query = "people dog"`
* Use the whoosh search method invoke the query
* Get the hits in res and show the first k results:
  * The title of the record *(ID + score)*
  * The image (build the path of the image from the ID and use matplotlib to show the image)
  
```py
img = plt.imread(filepath)
plt.imshow(img)
plt.show()
```

* The caption (i.e., the text field)
* Try different queries: Boolean queries using AND, OR, NOT; Phrase queries using " "; Try different analyzers
* Add in the index another field called *annotation* and import the text in file annotations.properties
* And make multifield queries: `query = "text:people annotations:dog"`
* Use the functions display_result to generate a nice HTML view of the results
