# EXP-006 results: Outfit engine v0 on sample men's wardrobes (real product photos)

20 wardrobes of about 20 men's items from Fashion Product Images, never seen as outfits. Compatibility model: pair-lr trained on Polyvore (EXP-004). The engine sees only the photos.

## A. Predicted labels vs shop labels (new photos)

| attribute   |   n |   agreement |
|:------------|----:|------------:|
| group       | 598 |       0.985 |
| category    | 598 |       0.92  |
| color       | 598 |       0.823 |
| style       | 596 |       0.834 |

## B/C. Per situation

| scenario      |   n_outfits |   taste_pct_before |   taste_pct_after |   compat_pct_after |   leak_top3 |   share_no_outfit |
|:--------------|------------:|-------------------:|------------------:|-------------------:|------------:|------------------:|
| any           |      559.5  |              0.493 |             0.759 |              0.876 |       0.016 |              0    |
| hot-office    |       31.9  |              0.449 |             0.572 |              0.68  |       0.149 |              0    |
| cool-weekend  |      158.95 |              0.477 |             0.701 |              0.828 |       0.048 |              0.05 |
| rain          |      121    |              0.49  |             0.666 |              0.812 |       0.059 |              0.1  |
| formal-dinner |       22.85 |              0.452 |             0.535 |              0.626 |       0.255 |              0.05 |
| gym           |       36.2  |              0.446 |             0.534 |              0.711 |       0.04  |              0    |

`leak_top3`: share of the top 3 outfits that still break the situation's rule by the shop labels (the filter used predicted labels). `taste_pct_before/after`: where the top 10 sit for the user's hidden taste (0.5 = average, 1 = best) without / with the 20-card onboarding. `compat_pct_after`: same for compatibility.

## C. Taste by user type

| kind   |   taste_pct_before |   taste_pct_after |   compat_pct_after |
|:-------|-------------------:|------------------:|-------------------:|
| named  |              0.488 |             0.668 |              0.767 |
| random |              0.457 |             0.607 |              0.75  |

## D. Lookbooks

- wardrobe.png
- lookbook_thanh-lich.png
- lookbook_nang-dong.png
- lookbook_toi-gian.png

## Run details

```
{
 "exp004_dir": "/content/drive/MyDrive/XiemY/exp004",
 "fpi_root": "/content/fpi",
 "model": "fashion-clip",
 "catalog_items": 10301,
 "n_wardrobes": 20,
 "catalog_groups": {
  "top": 6292,
  "shoes": 3719,
  "bottom": 249,
  "outerwear": 41
 },
 "wardrobe_groups": {
  "top": 8,
  "bottom": 5,
  "shoes": 5,
  "outerwear": 2
 },
 "mean_wardrobe_size": 20.0,
 "onboarding_cards": 20,
 "likes": 5,
 "n_personas": 15,
 "excluded_head_training_items": 4799,
 "lookbooks": [
  "wardrobe.png",
  "lookbook_thanh-lich.png",
  "lookbook_nang-dong.png",
  "lookbook_toi-gian.png"
 ],
 "seed": 42,
 "seconds": 36.5
}
```
