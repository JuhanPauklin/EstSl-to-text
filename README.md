# EstSL to text

The goal is to translate Estonian sign language movements into written Estonian. 

## Data exploration

`notebooks/01_estsl_exploration.ipynb` looks at the files, plots the coordinates and animates a clip.

There are 242 clips, about 38 minutes in total, but only 171 distinct texts. Some sentences have several recordings. Each frame has 33 body points, 21 points per hand and 478 face points. 

The main problem is the amount of different text. There are 755 lemma labels, but about 70% appear in only one distinct text. There are also similar sentence templates, like flight announcements with different reasons for a delay.

## Retrieval baseline

`notebooks/02_retrieval_baseline.ipynb` finds the closest training clip and returns its text. It compares average poses with movement sequences resampled to 32 or 64 frames. No translation model has been trained yet.

The split is roughly 70/15/15 by distinct text, saved in `splits/manifest.json`. Recordings of the same text stay together

The 64-frame version did best on validation. Test results:

| Method | chrF | BLEU |
| --- | ---: | ---: |
| Retrieval, 64 frames | 19.10 | 2.17 |
| Most frequent training sentence | 5.82 | 0.00 |

Matching clips by movement scored 19.10 chrF. Randomly swapping those answers between clips scored about 14.00 though, which means that some points come from shared wording between a lot of the answers, even when the answer belongs to the wrong clip.

## What to do

We could move on to a model that actually writes new sentences. One option is a small model that learns movement patterns from our coordinates, connected to **mT5**, a text model already trained on languages including Estonian. We would still need to teach the connection between the movements and the text.

**SignCLIP** could help with the movement side. It was trained to match signing with text and has seen EstSL examples already. It doesn’t write translations, but we could use what it learned instead of learning everything from our small dataset. Worth comparing both approaches.

## Getting more data

Biggest issue is the data though. We have barely any of it, but i've found some ideas:

We could make slightly faster/slower versions of clips and add small coordinate changes. That gives more variation, but no new vocabulary. 

For more real data, **SignVerse** has about 33.5 minutes of EstSL with subtitles, so not a lot but its something. We need to check the subtitles and their timing before using it. 

**Sign-Bibles** has about 2h40 of EstSL and already includes coordinates. Its text is English and covers whole passages. We could find the corresponding Estonian Bible text, but matching individual sentences to the movements would take more work.

**ERR** also has news in sign language with subtitles. A lot of potential data, but probably not that feasible to extract it for our use.

We should also try a harder test split later. Right now, similar sentence templates can appear in both training and test, so the results may look better than they would on completely unfamiliar content.



Model/data links: [SignCLIP](https://aclanthology.org/2024.emnlp-main.518/), [mT5](https://huggingface.co/google/mt5-small), [Open Sign Bibles](https://huggingface.co/datasets/bible-nlp/sign-bibles), [ERR](https://jupiter.err.ee/1038581/ak-viipekeeles).

