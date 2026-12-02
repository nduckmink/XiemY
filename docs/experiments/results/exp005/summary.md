# EXP-005 results: Outfit engine v0 on sample men's wardrobes

100 wardrobes, each the pooled items of 10 held-out menswear-friendly Polyvore outfits. Compatibility model: pair-lr on the hybrid embedding (EXP-004).

## A. Compatibility: do real outfits come out on top? (top x bottom x shoes)

| scorer   |   real_in_top10 |   chance_in_top10 |   real_percentile |   n_outfits |   n_real |
|:---------|----------------:|------------------:|------------------:|------------:|---------:|
| cosine   |            0.89 |             0.105 |             0.666 |     1117.58 |    11.94 |
| pair-lr  |            1.65 |             0.105 |             0.787 |     1117.58 |    11.94 |
| random   |            0.12 |             0.105 |             0.496 |     1117.58 |    11.94 |

`real_in_top10`: real outfits among the 10 best-scored combinations; `chance_in_top10`: same for a random pick; `real_percentile`: where real outfits land (1 = very top).

## B. Taste: re-ranking with 5 likes + 5 dislikes

|                 |   taste_percentile |   compat_percentile |   real_in_top10 |
|:----------------|-------------------:|--------------------:|----------------:|
| ('named', 0.0)  |              0.512 |               0.996 |           1.767 |
| ('named', 0.5)  |              0.726 |               0.985 |           1.307 |
| ('named', 1.0)  |              0.828 |               0.952 |           0.947 |
| ('named', 2.0)  |              0.881 |               0.878 |           0.627 |
| ('named', 4.0)  |              0.906 |               0.777 |           0.387 |
| ('random', 0.0) |              0.505 |               0.996 |           1.767 |
| ('random', 0.5) |              0.682 |               0.985 |           1.348 |
| ('random', 1.0) |              0.755 |               0.958 |           0.938 |
| ('random', 2.0) |              0.801 |               0.893 |           0.707 |
| ('random', 4.0) |              0.82  |               0.795 |           0.497 |

`taste_percentile` / `compat_percentile`: where the top-10 outfits sit among all combinations for the user's hidden taste / for compatibility (0.5 = average, 1 = best).

## C. Context rules (filters only)

| scenario      |   model_alone_breaks_rule_top10 |   n_outfits_after_filter |   compat_kept |   share_wardrobes_with_no_outfit |
|:--------------|--------------------------------:|-------------------------:|--------------:|---------------------------------:|
| cool-weekend  |                           0.808 |                  1185.04 |         0.913 |                             0.04 |
| formal-dinner |                           0.95  |                    44.28 |         0.743 |                             0.21 |
| gym           |                           0.691 |                   260.55 |         0.91  |                             0.01 |
| hot-office    |                           0.915 |                    55.03 |         0.768 |                             0.03 |
| rain          |                           0.824 |                  1730.73 |         0.91  |                             0.05 |

`model_alone_breaks_rule_top10`: share of the model's top 10 (no rules) that would break the situation's rule; `compat_kept`: compatibility of the filtered top 10 relative to the unfiltered top 10.

## Run details

```
{
 "exp004_dir": "EXP-004 Colab run (emb_image.npy, emb_text.npy, items.csv; not in git)",
 "n_items": 20462,
 "n_wardrobes": 100,
 "outfits_per_wardrobe": 10,
 "n_personas": 25,
 "taste_wardrobes": 30,
 "seed": 42,
 "seconds": 9.7,
 "predicted_attributes_top": {
  "category": {
   "t-shirt": 2707,
   "sneakers": 2676,
   "jeans": 2139,
   "shorts": 2079,
   "trousers": 2021,
   "jacket": 1968,
   "sandals": 1819,
   "sweatshirt": 1247
  },
  "style": {
   "casual": 10209,
   "sporty": 6897,
   "formal": 3356
  }
 }
}
```
