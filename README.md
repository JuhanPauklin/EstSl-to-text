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

| Method                          |  chrF | BLEU |
| ------------------------------- | ----: | ---: |
| Retrieval, 64 frames            | 19.10 | 2.17 |
| Most frequent training sentence |  5.82 | 0.00 |

Matching clips by movement scored 19.10 chrF. Randomly swapping those answers between clips scored about 14.00 though, which means that some points come from shared wording between a lot of the answers, even when the answer belongs to the wrong clip.

## What to do

First we could try **Uni-Sign**, an existing model that takes body and hand movement coordinates and generates text. It uses **mT5**, a model already trained on written text in many languages, including Estonian, to generate the sentences. The parts are already connected, so we could adapt the existing model using our coordinate sequences and their Estonian translations.

For the original studio data, we still need to check the input format. Uni-Sign expects 2D coordinates and confidence scores, while those files contain 3D coordinates. We need to work out whether we can convert these properly. It also hasn’t been shown to translate EstSL, so that would be our experiment.

**SignCLIP** is another model we could try. It has been trained to match sign language movements with text descriptions, including EstSL examples. It doesn’t generate sentences itself, but we could connect it to a text-generation model such as mT5. That would take more work than adapting Uni-Sign, so we could leave it as a later comparison.

## Getting more data

Biggest issue is the data though. We have barely any of it, but i've found some ideas:

We could make slightly faster/slower versions of clips and add small coordinate changes. That gives more variation, but no new vocabulary.

For more real data, **SignVerse** has about 33.5 minutes of EstSL with subtitles, so not a lot but its something. We need to check the subtitles and their timing before using it.

**Sign-Bibles** has about 2h40 of EstSL and already includes coordinates. Its text is English and covers whole passages. We could find the corresponding Estonian Bible text, but matching individual sentences to the movements would take more work.

**ERR** has news in sign language with subtitles. We extracted the first batch; details below.

We should also try a harder test split later. Right now, similar sentence templates can appear in both training and test, so the results may look better than they would on completely unfamiliar content.

Model/data links: [Uni-Sign](https://github.com/ZechengLi19/Uni-Sign), [SignCLIP](https://aclanthology.org/2024.emnlp-main.518/), [mT5](https://huggingface.co/google/mt5-base), [Open Sign Bibles](https://huggingface.co/datasets/bible-nlp/sign-bibles), [ERR](https://jupiter.err.ee/1038581/ak-viipekeeles).

## ERR first batch

73 episodes, about 7 hours of footage, 785,408 frames for the coordinates and 593 story/text pairs. Extracted with Uni-Sign's lightweight pose extractor.

The text comes from automatic subtitles. Some clips include cutaways or unrelated hand movements, but manually looking at some of it it, it seems like its atleast 90% accurate. If this shows promising results, I can get more data and clean it up better. Need a beefier GPU though, this took 9 hours of running to get. In total there are about 218 hours (currently only 7 is extracted) of footage we could possibly get

`err_estsl_v1.tar.gz` is [ħere](https://drive.google.com/file/d/1J67zpWnQRaCkfC2aJT1EYX49MlolQByT/view?usp=sharing). Extract it into `data/`, giving `data/err_estsl_v1/`. The fixed split is in `splits/err_v1/`: 410 train / 89 val / 94 test pairs, split by episode and date.

```python
from src.err_data import ERRDataset

train = ERRDataset("data/err_estsl_v1", split="train")
sample = train[0]  # keypoints, scores, timestamps, text and flags
```

For Uni-Sign, `make_unisign_dataset(root, "train", upstream=datasets)` uses its own pose preprocessing and batching (`datasets` is Uni-Sign's module). Use pose-only mode: no RGB videos or gloss labels here. The adapter keeps every frame unless we set `stride` or `max_frames`; these stories are much longer than the usual 256-frame input. This still needs wiring into the training script, and no translation model has been trained yet.

# Preliminary results

On 7h of ERR footage, extracted with Unisign's Pose Extractor and then training with story level pairs, and also sentence level pairs. To get Sentence level pairs, I used https://github.com/J22Melody/SEA to split the story level paring to subtitle level, and merged subtitles until either ". , ! ?" Altough SEA uses MediaPipe outputs as inputs, small conversion to RTMPose outputs, and using it gave a very similar segmentation compared to MediaPipe on a test episode.

The sentence level may have been noisy, since there is no ground truth to check against (and we don't speak sign language), so it is hard to know if the sign sequence really does match up well with the sentence. If we trust results posted in (SEA)[https://github.com/J22Melody/SEA], it should work well enough, however. Also the subtitles are automatically generated from speech, which are not always perfect.

| Experiment                                        | Pose      | Blind | Conclusion                                |
| ------------------------------------------------- | --------- | ----- | ----------------------------------------- |
| Overfit, 10 stories                               | chrF 96.8 | 24.8  | Pipeline works; the model _can_ use poses |
| Overfit, 50 sentences                             | 39.2      | 19.7  | Also at sentence level                    |
| Full, story level (val)                           | 23.4      | 25.9  | No transfer to unseen stories             |
| Full, sentence level + text cap + stride 1 (test) | 17.93     | 18.15 | No transfer to unseen sentences           |
| Same, mT5 slowed 10× (test)                       | 9.19      | 18.15 | Forcing reliance on poses hurts           |
| Pose learning rate 10× (overfit 50)               | 21.6      | 19.7  | Breaks the pretrained encoder             |

The results are clear, the model can memorize the connection between a pose and a sentence. But 7h of noisy ERR data, even split at the sentence level, is not enough to generalize. A blind model, which isn't given any pose data, does just as well. The predictions were mainly just repeating stock phrases - it learns the ERR news "language", but not the connection to poses. More data is needed or we need to change our approach.

# Prelimiary results on studio data

The studio data (original coloured videos) acquired from our project contact, was also ran through Unisign's Pose Extractor, available [here](https://drive.google.com/drive/folders/1obev2cjHpsQ-WG8CJmj7AwW8stlxj9Ln?usp=sharing). Hopes are that it can be considered high quality, ground truth data. 

Training UniSign on it did not yield better results than with ERR data, but actually worse - test chrF of 6.18, BLEU 0.046, which is substantially worse (higher chrF = better) than both the ERR blind and sentence level results. Most predictions include repeating "ja".

TODO
- Try training again with --fresh-mt5=true
- Train using data augmentation to gain more samples.
- Run overfit check
- Run blind run.
