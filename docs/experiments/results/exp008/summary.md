# EXP-008 results: occasion scored by a model, compared with the EXP-007 rules

Main method: **zero-shot**. Learned occasions: none (no outfit titles).

## New FPI wardrobes, (varied) top 3 per occasion

|                                      |   n_outfits |   shop_sports_share |   shop_formal_share |   breaks_table_v1 |   taste_pct |   compat_pct |   shared_items |
|:-------------------------------------|------------:|--------------------:|--------------------:|------------------:|------------:|-------------:|---------------:|
| ('hot-office', 'rules (EXP-007)')    |      41.688 |               0.006 |               0.315 |             0.035 |       0.59  |        0.721 |          1.953 |
| ('hot-office', 'zero-shot')          |     209.375 |               0.053 |               0.27  |             0.492 |       0.618 |        0.843 |          1.914 |
| ('cool-weekend', 'rules (EXP-007)')  |     148.875 |               0.081 |               0.187 |             0.03  |       0.671 |        0.81  |          1.946 |
| ('cool-weekend', 'zero-shot')        |     328.125 |               0.057 |               0.18  |             0.246 |       0.665 |        0.895 |          1.916 |
| ('rain', 'rules (EXP-007)')          |     118.75  |               0.162 |               0.078 |             0.041 |       0.641 |        0.818 |          1.921 |
| ('rain', 'zero-shot')                |     328.125 |               0.088 |               0.223 |             0.643 |       0.657 |        0.872 |          1.93  |
| ('formal-dinner', 'rules (EXP-007)') |      13.625 |               0     |               0.502 |             0.13  |       0.496 |        0.591 |          1.983 |
| ('formal-dinner', 'zero-shot')       |     537.5   |               0.026 |               0.392 |             0.761 |       0.6   |        0.909 |          1.917 |
| ('gym', 'rules (EXP-007)')           |      11.125 |               0.283 |               0     |             0.021 |       0.496 |        0.621 |          1.947 |
| ('gym', 'zero-shot')                 |     209.375 |               0.173 |               0.164 |             0.76  |       0.624 |        0.794 |          1.911 |

`shop_sports_share` / `shop_formal_share`: share of items in the top 3 that the shop labels Sports / Formal (no method saw these labels). Lower Sports is better for office and dinner; higher Sports is better for the gym. `breaks_table_v1`: share breaking the EXP-007 table (the rules method is built on it, so this favours it).

## Wardrobes lacking something for the occasion (main method)

| occasion      |   share_lacking | example                                 |
|:--------------|----------------:|:----------------------------------------|
| hot-office    |          1      | Gợi ý mua: giày (loafers, sandals)      |
| cool-weekend  |          0.9375 | Gợi ý mua: giày (loafers, boots)        |
| rain          |          0.625  | Gợi ý mua: giày (loafers, formal shoes) |
| formal-dinner |          0.25   | Gợi ý mua: giày (formal shoes, loafers) |
| gym           |          0.875  | Gợi ý mua: giày (sneakers, sandals)     |

## Needs: same occasion, different need (named users, zero-shot)

| need        |   shop_formal_share |   shop_casual_share |   shop_sports_share |   neutral_colour_share |   top3_changed |   taste_pct |   compat_pct | expected                                     |
|:------------|--------------------:|--------------------:|--------------------:|-----------------------:|---------------:|------------:|-------------:|:---------------------------------------------|
| none        |               0.247 |               0.683 |               0.069 |                  0.679 |          0     |       0.692 |        0.88  | (baseline)                                   |
| boss        |               0.364 |               0.587 |               0.047 |                  0.674 |          0.654 |       0.591 |        0.897 | formal share up                              |
| youthful    |               0.265 |               0.69  |               0.044 |                  0.642 |          0.686 |       0.649 |        0.879 | formal share down                            |
| comfortable |               0.245 |               0.695 |               0.054 |                  0.668 |          0.655 |       0.659 |        0.85  | formal share down, casual or sports share up |
| impressive  |               0.364 |               0.591 |               0.042 |                  0.672 |          0.651 |       0.592 |        0.882 | formal share up                              |
| simple      |               0.309 |               0.649 |               0.039 |                  0.67  |          0.621 |       0.628 |        0.884 | neutral colour share up                      |

Shares are over items in the varied top 3, averaged over occasions. `top3_changed`: share of top-3 outfits that differ from the no-need top 3. `expected`: direction written down before the run (shop labels are a rough proxy: there is no label for 'youthful' or 'boss').

## Run details

```
{
 "threshold_exp007": 0.5,
 "fit_pct": 0.7,
 "titles": "None",
 "learned_occasions": [],
 "main_method": "zero-shot",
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
 "seconds": 81.4
}
```
