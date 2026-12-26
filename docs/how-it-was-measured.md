# How it was measured

Run on 25 December 2026 on GitHub's Linux machine, from [this workflow](../.github/workflows/analyse.yml), with the versions in
[requirements.txt](../requirements.txt). The scores in the README come from [results.json](../results/results.json).
[check_readme.py](../check_readme.py) compares the main ones on every pull request.

## Steps

1. The published data comes already divided: 21 people to learn from, 9 held back. Nobody is in both; the script stops if somebody is.
2. Eleven models and a baseline were compared on the 21 people, in five folds. Each person stays in one fold, so a fold is always
   scored on people the model hasn't seen.
3. The model with the best average was chosen: logistic regression, C 0.1.
4. It was trained on all 21 people and scored on the 9.
5. Three others were scored on the 9 as well, for comparison: the baseline, the random forest and the neural network with default
   settings. The choice stayed as it was, although the neural network got four more readings right.

**The 98%.** Three models were scored a second time with the readings shuffled, so that one person's readings fall into several
folds. That is the mistake the README warns about.

**The range, 91% to 98%.** The nine people were drawn again 5,000 times, with repeats, and scored each time. The range holds the
middle 95%. Drawing single readings instead would give a much narrower range, because one person's readings resemble each other.

## What is not measured

- **Anyone outside the lab.** Thirty volunteers followed a script, with the phone on the waist.
- **Speed, battery, or running on a phone.**
- **The raw sensor signal.** The 561 features came with the data.
- **Why one person came out at 83%.** The data says who, not why.
- **A second random seed.** Everything ran once, with seed 42.

## Corrected since

- 26 December 2026: the README said every model scores about 98% when people are mixed. Only three were tested that way. The figures
  didn't change.
- 27 December 2026: the README gave the drop as 92 to 94%. The three averages are 91.7, 93.1 and 93.5%, so 92 to 93%. Writing the
  check found it.
