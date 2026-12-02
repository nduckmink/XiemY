# EXP-008 results: occasion scored by a model, compared with the EXP-007 rules

Main method: **learned**. Learned occasions: cool-weekend, gym, hot-office.

## New FPI wardrobes, (varied) top 3 per occasion

|                                      |   n_outfits |   shop_sports_share |   shop_formal_share |   breaks_table_v1 |   taste_pct |   compat_pct |   shared_items |
|:-------------------------------------|------------:|--------------------:|--------------------:|------------------:|------------:|-------------:|---------------:|
| ('hot-office', 'rules (EXP-007)')    |      41.688 |               0.006 |               0.315 |             0.035 |       0.59  |        0.721 |          1.953 |
| ('hot-office', 'zero-shot')          |     209.375 |               0.053 |               0.27  |             0.492 |       0.618 |        0.843 |          1.914 |
| ('hot-office', 'learned')            |     209.375 |               0.043 |               0.401 |             0.294 |       0.562 |        0.871 |          1.912 |
| ('cool-weekend', 'rules (EXP-007)')  |     148.875 |               0.081 |               0.187 |             0.03  |       0.671 |        0.81  |          1.946 |
| ('cool-weekend', 'zero-shot')        |     328.125 |               0.057 |               0.18  |             0.246 |       0.649 |        0.895 |          1.916 |
| ('cool-weekend', 'learned')          |     328.125 |               0.118 |               0.152 |             0.298 |       0.656 |        0.836 |          1.908 |
| ('rain', 'rules (EXP-007)')          |     118.75  |               0.162 |               0.078 |             0.041 |       0.641 |        0.818 |          1.921 |
| ('rain', 'zero-shot')                |     328.125 |               0.088 |               0.223 |             0.643 |       0.639 |        0.872 |          1.93  |
| ('rain', 'learned')                  |     328.125 |               0.088 |               0.223 |             0.643 |       0.639 |        0.872 |          1.93  |
| ('formal-dinner', 'rules (EXP-007)') |      13.625 |               0     |               0.502 |             0.13  |       0.496 |        0.591 |          1.983 |
| ('formal-dinner', 'zero-shot')       |     537.5   |               0.026 |               0.392 |             0.761 |       0.596 |        0.909 |          1.917 |
| ('formal-dinner', 'learned')         |     537.5   |               0.026 |               0.392 |             0.761 |       0.596 |        0.909 |          1.917 |
| ('gym', 'rules (EXP-007)')           |      11.125 |               0.283 |               0     |             0.021 |       0.496 |        0.621 |          1.947 |
| ('gym', 'zero-shot')                 |     209.375 |               0.173 |               0.164 |             0.76  |       0.624 |        0.794 |          1.911 |
| ('gym', 'learned')                   |     209.375 |               0.151 |               0.143 |             0.799 |       0.629 |        0.762 |          1.89  |

`shop_sports_share` / `shop_formal_share`: share of items in the top 3 that the shop labels Sports / Formal (no method saw these labels). Lower Sports is better for office and dinner; higher Sports is better for the gym. `breaks_table_v1`: share breaking the EXP-007 table (the rules method is built on it, so this favours it).

## Wardrobes lacking something for the occasion (main method)

| occasion      |   share_lacking | example                                 |
|:--------------|----------------:|:----------------------------------------|
| hot-office    |          0.75   | Gợi ý mua: quần (trousers)              |
| cool-weekend  |          0.75   | Gợi ý mua: áo khoác (jacket)            |
| rain          |          0.375  | Gợi ý mua: giày (loafers, formal shoes) |
| formal-dinner |          0.5    | Gợi ý mua: quần (trousers)              |
| gym           |          0.3125 | Gợi ý mua: giày (sneakers, sandals)     |

## Needs: same occasion, different need (named users, zero-shot)

| need        |   shop_formal_share |   shop_casual_share |   shop_sports_share |   neutral_colour_share |   top3_changed |   taste_pct |   compat_pct | expected                                     |
|:------------|--------------------:|--------------------:|--------------------:|-----------------------:|---------------:|------------:|-------------:|:---------------------------------------------|
| none        |               0.265 |               0.666 |               0.069 |                  0.681 |          0     |       0.674 |        0.875 | (baseline)                                   |
| boss        |               0.378 |               0.581 |               0.041 |                  0.676 |          0.666 |       0.583 |        0.898 | formal share up                              |
| youthful    |               0.27  |               0.691 |               0.037 |                  0.645 |          0.711 |       0.642 |        0.883 | formal share down                            |
| comfortable |               0.252 |               0.691 |               0.053 |                  0.668 |          0.683 |       0.649 |        0.858 | formal share down, casual or sports share up |
| impressive  |               0.378 |               0.581 |               0.04  |                  0.672 |          0.659 |       0.579 |        0.888 | formal share up                              |
| simple      |               0.324 |               0.638 |               0.035 |                  0.675 |          0.654 |       0.618 |        0.889 | neutral colour share up                      |

Shares are over items in the varied top 3, averaged over occasions. `top3_changed`: share of top-3 outfits that differ from the no-need top 3. `expected`: direction written down before the run (shop labels are a rough proxy: there is no label for 'youthful' or 'boss').

## Polyvore held-out outfits: occasion from the title

| occasion      |   heldout_pos |   heldout_titled |   auc_zero_shot |   auc_learned |
|:--------------|--------------:|-----------------:|----------------:|--------------:|
| hot-office    |            94 |             3000 |           0.529 |         0.796 |
| cool-weekend  |           102 |             3000 |           0.587 |         0.611 |
| rain          |             8 |             3000 |           0.893 |       nan     |
| formal-dinner |            23 |             3000 |           0.738 |       nan     |
| gym           |            52 |             3000 |           0.877 |         0.91  |

| occasion      |   train_outfits_with_word |   titled_outfits |
|:--------------|--------------------------:|-----------------:|
| hot-office    |                        92 |             6000 |
| cool-weekend  |                       121 |             6000 |
| rain          |                        18 |             6000 |
| formal-dinner |                        17 |             6000 |
| gym           |                        60 |             6000 |

## Run details

```
{
 "threshold_exp007": 0.5,
 "fit_pct": 0.7,
 "titles": "/content/titles/polyvore_outfit_titles.json",
 "title_coverage": 1.0,
 "learned_occasions": [
  "cool-weekend",
  "gym",
  "hot-office"
 ],
 "main_method": "learned",
 "prompts": {
  "hot-office": "a photo of a men's outfit for the office on a hot summer day",
  "cool-weekend": "a photo of a casual men's outfit for a cool autumn weekend",
  "rain": "a photo of a men's outfit for a rainy day",
  "formal-dinner": "a photo of a formal men's outfit for an elegant evening dinner party",
  "gym": "a photo of a men's sportswear outfit for the gym"
 },
 "need_prompts": {
  "boss": "a photo of a sharp, authoritative men's outfit of a boss",
  "youthful": "a photo of a youthful, trendy men's outfit",
  "comfortable": "a photo of a relaxed, comfortable men's outfit",
  "impressive": "a photo of an elegant, impressive men's outfit",
  "simple": "a photo of a simple, understated men's outfit"
 },
 "n_wardrobes": 16,
 "tuning_items": 1012,
 "n_personas": 15,
 "lookbooks": [
  "wardrobe.png",
  "lookbook_thanh-lich.png",
  "lookbook_nang-dong.png",
  "lookbook_toi-gian.png",
  "lookbook_needs.png"
 ],
 "seed": 42,
 "seconds": 65.3
}
```

## Independent check: FashionStylist men's outfits (stylist labels)

| stylist_label   | occasion      |   outfits |   others |   zero_shot_auc |   learned_auc |
|:----------------|:--------------|----------:|---------:|----------------:|--------------:|
| Business        | hot-office    |         0 |      300 |         nan     |       nan     |
| Social          | formal-dinner |        58 |      242 |           0.643 |       nan     |
| Sports          | gym           |        10 |      290 |           0.613 |         0.828 |

Occasion counts: {"Home": 108, "Travel": 86, "Social": 58, "School": 38, "Sports": 10}. Items are embedded from their text (no photos in the release), so this is a rough check. AUC 0.5 = no better than chance.
