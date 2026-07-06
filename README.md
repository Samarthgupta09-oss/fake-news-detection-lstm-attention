# Fake News Detection using LSTM + Attention

This is my mini project where I built a model that checks if a news statement 
is credible or not, using the LIAR dataset from Kaggle.

## What is this project about?

Fake news is a big problem these days and it spreads really fast on social media. 
So I tried to build something that can look at a short news statement and predict 
whether it's likely to be true or false, using deep learning (LSTM + Attention).

## Dataset used

I used the LIAR dataset (available on Kaggle). It has around 12.8K short 
statements collected from PolitiFact, and each one is labeled into 6 categories:
pants-fire, false, barely-true, half-true, mostly-true, true.

Since 6 classes was getting too complex and the results weren't great, I 
converted it into a simpler binary problem:
- Real -> true, mostly-true, half-true
- Fake -> false, barely-true, pants-fire

## How the model works

Basic flow:
Text -> Tokenizer (converts words to numbers) -> Embedding layer -> 
Bidirectional LSTM -> Attention layer -> Dense layers -> Final prediction (Real/Fake)

The attention part is the interesting bit - it lets the model "focus" more on 
certain important words in the sentence instead of treating every word equally. 
I even visualized which words got the highest attention for a few sample statements.

## Results

Got around 62% accuracy on the test set. Not super high, but honestly this 
matches what most research papers also report for this dataset - LIAR is known 
to be a genuinely hard dataset because the statements are short and don't have 
much context.

Full precision/recall/f1 numbers are in the notebook output.

## Folder structure
data/ -> train/valid/test tsv files (LIAR dataset)
notebooks/ -> all the code, step by step
model/ -> saved model, tokenizer, and graphs

## How to run this

1. Create a virtual environment
python -m venv venv

2. Activate it, then install requirements
pip install -r requirements.txt

3. Open the notebooks folder and run the notebook cells in order