# Objective:
To create vector representation of characters in Shakespeare plays using Tensorflow, and find the similarity between them based on their corresponding vectors.

## Doc2Vec:
This is an extension of the famous Word2Vec concept by Mikolov et al. Neural networks are used to create vector representation of documents based on its words. Mikolov et al [1] proposed two different methods of creating Doc2Vec:
* PVDM (Distributed Memory for Paragraph Vectors) - In this method the vector representation of document, along with the vectors for each word in a window is combined to predict the next word in the text window. The vector that most accurately predicts the next word in the sequence, is the most suited representation for that document. 
* PV-DBOW (Paragraph vector using document bag of words) - In this method the document vector does not have the support of any word vectors to predict the next word in the sequence. A random sample of words of window size W is sampled from the document. Then the document vector is made to predict the central word form the window. Although, in the project, the document is made the predict all the words in the window.
Mikolov, in his paper has recommended using a combination of PVDM and PV-DBOW to get the document vectors.

## Implementation:
The implementation of PVDM and PV-DBOW made in this project, heavily leans on the prior works by [2] and [3]. The PVDM method is implemented by [3] and is used as is. I have implemented PV-DBOW using tensorflow api.

### Data Collection:
Beautiful Soup package was used to scrape all the play's from http://shakesphere.mit.edu. There are two parts to this data collection:<P/>
1) Identifying all the play's from the home page.<P/>
2) Parsing each play's text and loading into a dataframe.

Every line of a character's speech is stored as a record in the dataframe.

The final table has the following structure:
<table align="left">
<th>PLAY </th>
<th>ACT </th>
<th>SCENE </th>
<th>CHARACTER </th>
<th>SPEECH </th>
</table>

This table is then written to a csv file for use downstream. Only if this file is not present, will the extract process gather data.

### Character's By Play



 


![](https://github.com/aswinsourav/shakespeare_characters/blob/master/hamlet.png)



References:
[1] https://cs.stanford.edu/~quocle/paragraph_vector.pdf
[2] https://github.com/tensorflow/tensorflow/blob/r1.2/tensorflow/examples/tutorials/word2vec/word2vec_basic.py
[3] https://github.com/wangz10/tensorflow-playground/blob/master/doc2vec.py
[4] http://ruder.io/word-embeddings-1/index.html