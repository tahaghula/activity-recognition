# Can a phone tell what a stranger is doing?

A phone on your waist can guess whether you're walking, on the stairs, sitting, standing or lying down. The useful
question is how well that works for a person the model has never met.

**About 95% of the time: 2,799 of 2,947 readings from nine new people.** With only nine people the real figure could
reasonably be anywhere from 91% to 98%.

![Three models score about 98% when people are mixed across folds, and 92 to 93% on new people](results/leak.png)

## The trap

This data has about 340 readings from each person. If you shuffle them all together, the model is tested on people it
has already learned, and the three models I tried that way score about 98%. Keep each person in one fold and the same three
score 92 to 93%. That gap of 5 to 6 points is the model recognising the person, not the activity.

## What I compared

Eleven models and a baseline, by cross-validation on 21 people, with each person kept in one fold.

| Model | New people in each fold | Nine people held back |
|---|---|---|
| Always say the most common activity | 19.1% | 18.2% |
| Random forest, default settings | 91.7% | 92.6% |
| Neural network, default settings | 93.1% | 95.1% |
| **Logistic regression, C 0.1 (chosen)** | **93.5%** | **95.0%** |

Logistic regression won by a hair and is the simplest of them. The neural network did four readings better on the nine
people. I kept the choice made before looking, and with nine people a gap that small means nothing. All twelve scores are
in [results/results.json](results/results.json).

## Where it goes wrong

![Most mistakes are between sitting and standing](results/confusion.png)

Just over half the mistakes (77 of 148) are between sitting and standing. A phone on the waist points the same way in both.

![Accuracy for each of the nine people runs from 83% to nearly 100%](results/people.png)

The average hides people. For one of the nine it was right 83% of the time, for another almost always. I'd want to know why
before using this for anything that matters, such as noticing that somebody has stopped moving.

## Run it

You need Python 3.12 or newer. The data is a 60 MB download.

```
git clone https://github.com/tahaghula/activity-recognition
cd activity-recognition
python -m pip install -r requirements.txt
mkdir data
curl --location --output data/har.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
python analyse.py
```

The script stops if the file isn't the one it was written for. The results here came from the
[GitHub Actions run](.github/workflows/analyse.yml) in this repository, not from my own machine.

[How it was measured](docs/how-it-was-measured.md) goes through it step by step, with what isn't measured.

## Limits

- Thirty volunteers aged 19 to 48 followed a script in a lab, with the phone on the waist. Pockets, bags and real life
  will be harder.
- The largest C I tried for logistic regression was the best one, so a larger one might do better still.
- This grew out of university coursework in 2025 that scored two default models on the same nine people. They're new to
  the model, not to me.
- It uses the 561 features that come with the data, so it says nothing about working from the raw sensors.

## Data and licence

Reyes-Ortiz, Anguita, Ghio, Oneto and Parra,
[Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones),
UCI Machine Learning Repository, CC BY 4.0. The code is MIT.
