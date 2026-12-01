# EXP-004 results: Outfit engine, which clothes go together

Model: fashion-clip. Train: 3000 outfits, 10199 items. Held out: 3000 outfits (727 menswear-friendly), 10263 items.

## Menswear-friendly held-out outfits

| setup                  |   pair_auc |   fitb_acc |   outfit_auc |   n_pairs |   n_fitb |   n_outfits |
|:-----------------------|-----------:|-----------:|-------------:|----------:|---------:|------------:|
| image / cosine         |     0.6206 |     0.4993 |       0.7183 |      5842 |      727 |        1454 |
| image / pair-lr        |     0.6998 |     0.564  |       0.8246 |      5842 |      727 |        1454 |
| image / pair-mlp       |     0.6819 |     0.5296 |       0.7979 |      5842 |      727 |        1454 |
| attr / cosine          |     0.5679 |     0.3425 |       0.617  |      5842 |      727 |        1454 |
| attr / pair-lr         |     0.6085 |     0.4223 |       0.6877 |      5842 |      727 |        1454 |
| attr / pair-mlp        |     0.6439 |     0.4691 |       0.7336 |      5842 |      727 |        1454 |
| hybrid / cosine        |     0.6021 |     0.4237 |       0.6772 |      5842 |      727 |        1454 |
| hybrid / pair-lr       |     0.7031 |     0.5695 |       0.8273 |      5842 |      727 |        1454 |
| hybrid / pair-mlp      |     0.6911 |     0.542  |       0.8086 |      5842 |      727 |        1454 |
| hybrid+text / cosine   |     0.6231 |     0.4649 |       0.7056 |      5842 |      727 |        1454 |
| hybrid+text / pair-lr  |     0.7113 |     0.5791 |       0.8281 |      5842 |      727 |        1454 |
| hybrid+text / pair-mlp |     0.7037 |     0.5722 |       0.8191 |      5842 |      727 |        1454 |

## All held-out outfits

| setup                  |   pair_auc |   fitb_acc |   outfit_auc |   n_pairs |   n_fitb |   n_outfits |
|:-----------------------|-----------:|-----------:|-------------:|----------:|---------:|------------:|
| image / cosine         |     0.6185 |     0.473  |       0.7059 |     25874 |     3000 |        6000 |
| image / pair-lr        |     0.6984 |     0.557  |       0.8067 |     25874 |     3000 |        6000 |
| image / pair-mlp       |     0.6826 |     0.521  |       0.7888 |     25874 |     3000 |        6000 |
| attr / cosine          |     0.5761 |     0.363  |       0.6246 |     25874 |     3000 |        6000 |
| attr / pair-lr         |     0.6221 |     0.4303 |       0.709  |     25874 |     3000 |        6000 |
| attr / pair-mlp        |     0.6493 |     0.462  |       0.7395 |     25874 |     3000 |        6000 |
| hybrid / cosine        |     0.6062 |     0.425  |       0.6738 |     25874 |     3000 |        6000 |
| hybrid / pair-lr       |     0.7026 |     0.5573 |       0.8114 |     25874 |     3000 |        6000 |
| hybrid / pair-mlp      |     0.6878 |     0.533  |       0.795  |     25874 |     3000 |        6000 |
| hybrid+text / cosine   |     0.6246 |     0.4647 |       0.701  |     25874 |     3000 |        6000 |
| hybrid+text / pair-lr  |     0.7045 |     0.5693 |       0.8081 |     25874 |     3000 |        6000 |
| hybrid+text / pair-mlp |     0.698  |     0.5593 |       0.8034 |     25874 |     3000 |        6000 |

Chance: pair AUC 0.5, FITB 0.25 (4 candidates of the same type), outfit AUC 0.5. Targets on the menswear subset: pair_auc >= 0.7, fitb_acc >= 0.5, outfit_auc >= 0.7

Best on menswear by FITB: **hybrid+text / pair-lr** (pair AUC 0.7113, FITB 0.5791, outfit AUC 0.8281). Targets met: yes.

## FITB accuracy by type of the hidden item (all held-out)

| setup                |   bottom |   outerwear |   shoes |   top |
|:---------------------|---------:|------------:|--------:|------:|
| attr/cosine          |    0.338 |       0.438 |   0.392 | 0.335 |
| attr/pair-lr         |    0.393 |       0.462 |   0.449 | 0.436 |
| attr/pair-mlp        |    0.457 |       0.448 |   0.484 | 0.451 |
| hybrid+text/cosine   |    0.454 |       0.495 |   0.5   | 0.432 |
| hybrid+text/pair-lr  |    0.546 |       0.528 |   0.593 | 0.581 |
| hybrid+text/pair-mlp |    0.51  |       0.555 |   0.582 | 0.582 |
| hybrid/cosine        |    0.402 |       0.465 |   0.47  | 0.392 |
| hybrid/pair-lr       |    0.53  |       0.545 |   0.573 | 0.57  |
| hybrid/pair-mlp      |    0.514 |       0.555 |   0.541 | 0.536 |
| image/cosine         |    0.484 |       0.472 |   0.463 | 0.473 |
| image/pair-lr        |    0.535 |       0.535 |   0.584 | 0.559 |
| image/pair-mlp       |    0.482 |       0.512 |   0.536 | 0.544 |

## Run details

Run on Google Colab (GPU, ~199 images/s, embedding took 2 minutes) with a Kaggle copy of Polyvore Outfits. Scores here were re-computed on 2026-12-01 from the same Colab embeddings after fixing menswear detection (the Colab summary counted 1,143 menswear outfits because it missed category names such as `heels` and `male jeans`).


```
{
 "model": "fashion-clip",
 "seed": 42,
 "embed_sec": 0.0,
 "text_variant": true,
 "n_train_outfits": 3000,
 "n_train_items": 10199,
 "n_test_outfits": 3000,
 "n_test_items": 10263,
 "n_test_menswear_outfits": 727,
 "n_train_pairs": 25412,
 "n_test_pairs": 25874,
 "n_fitb": 3000,
 "n_outfit_tests": 6000,
 "fit_eval_sec": {
  "image/cosine": 1.1,
  "image/pair-lr": 2.5,
  "image/pair-mlp": 7.2,
  "attr/cosine": 0.3,
  "attr/pair-lr": 1.0,
  "attr/pair-mlp": 2.5,
  "hybrid/cosine": 0.4,
  "hybrid/pair-lr": 2.7,
  "hybrid/pair-mlp": 7.8,
  "hybrid+text/cosine": 0.5,
  "hybrid+text/pair-lr": 4.6,
  "hybrid+text/pair-mlp": 13.2
 }
}
```
