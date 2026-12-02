# EXP-009 results: filter + model, occasion learned from swipes

## All occasions

| method                               |   n_outfits |   hidden_taste_pct |   shop_sports_share |   shop_formal_share |   compat_pct |   shared_items |
|:-------------------------------------|------------:|-------------------:|--------------------:|--------------------:|-------------:|---------------:|
| rules only                           |      66.812 |              0.48  |               0.075 |               0.3   |        0.833 |          1.892 |
| rules + 0 swipes                     |      66.812 |              0.523 |               0.082 |               0.297 |        0.764 |          1.941 |
| rules + 5 swipes                     |      66.812 |              0.531 |               0.101 |               0.261 |        0.724 |          1.943 |
| rules + 10 swipes                    |      66.812 |              0.516 |               0.097 |               0.292 |        0.73  |          1.944 |
| rules + 20 swipes                    |      66.812 |              0.553 |               0.082 |               0.29  |        0.736 |          1.944 |
| no rules + 20 swipes                 |     322.5   |              0.698 |               0.069 |               0.281 |        0.876 |          1.914 |
| rules + 0 swipes (learned start)     |      67.229 |              0.55  |               0.109 |               0.267 |        0.755 |          1.925 |
| rules + 5 swipes (learned start)     |      67.229 |              0.568 |               0.127 |               0.222 |        0.714 |          1.938 |
| rules + 10 swipes (learned start)    |      67.229 |              0.532 |               0.105 |               0.264 |        0.738 |          1.943 |
| rules + 20 swipes (learned start)    |      67.229 |              0.577 |               0.104 |               0.255 |        0.742 |          1.933 |
| no rules + 20 swipes (learned start) |     248.958 |              0.692 |               0.095 |               0.232 |        0.841 |          1.916 |

## Per occasion

|                                                          |   n_outfits |   hidden_taste_pct |   shop_sports_share |   shop_formal_share |   compat_pct |   shared_items |
|:---------------------------------------------------------|------------:|-------------------:|--------------------:|--------------------:|-------------:|---------------:|
| ('hot-office', 'rules only')                             |      41.688 |              0.488 |               0     |               0.41  |        0.879 |          1.812 |
| ('hot-office', 'rules + 0 swipes')                       |      41.688 |              0.562 |               0.014 |               0.451 |        0.786 |          1.979 |
| ('hot-office', 'rules + 5 swipes')                       |      41.688 |              0.498 |               0.006 |               0.406 |        0.767 |          1.962 |
| ('hot-office', 'rules + 10 swipes')                      |      41.688 |              0.556 |               0.003 |               0.457 |        0.754 |          1.942 |
| ('hot-office', 'rules + 20 swipes')                      |      41.688 |              0.596 |               0     |               0.494 |        0.785 |          1.958 |
| ('hot-office', 'no rules + 20 swipes')                   |     209.375 |              0.749 |               0.006 |               0.462 |        0.907 |          1.921 |
| ('cool-weekend', 'rules only')                           |     148.875 |              0.505 |               0.048 |               0.292 |        0.972 |          1.905 |
| ('cool-weekend', 'rules + 0 swipes')                     |     148.875 |              0.54  |               0.03  |               0.22  |        0.9   |          1.833 |
| ('cool-weekend', 'rules + 5 swipes')                     |     148.875 |              0.639 |               0.1   |               0.107 |        0.747 |          1.867 |
| ('cool-weekend', 'rules + 10 swipes')                    |     148.875 |              0.542 |               0.064 |               0.221 |        0.826 |          1.933 |
| ('cool-weekend', 'rules + 20 swipes')                    |     148.875 |              0.637 |               0.055 |               0.17  |        0.806 |          1.91  |
| ('cool-weekend', 'no rules + 20 swipes')                 |     328.125 |              0.619 |               0.06  |               0.138 |        0.858 |          1.91  |
| ('rain', 'rules only')                                   |     118.75  |              0.484 |               0.119 |               0.125 |        0.959 |          1.857 |
| ('rain', 'rules + 0 swipes')                             |     118.75  |              0.494 |               0.125 |               0.131 |        0.865 |          1.929 |
| ('rain', 'rules + 5 swipes')                             |     118.75  |              0.523 |               0.146 |               0.13  |        0.858 |          1.971 |
| ('rain', 'rules + 10 swipes')                            |     118.75  |              0.515 |               0.183 |               0.115 |        0.835 |          1.914 |
| ('rain', 'rules + 20 swipes')                            |     118.75  |              0.529 |               0.105 |               0.102 |        0.837 |          1.929 |
| ('rain', 'no rules + 20 swipes')                         |     328.125 |              0.541 |               0.065 |               0.212 |        0.896 |          1.881 |
| ('formal-dinner', 'rules only')                          |      13.625 |              0.499 |               0     |               0.574 |        0.648 |          1.976 |
| ('formal-dinner', 'rules + 0 swipes')                    |      13.625 |              0.535 |               0     |               0.576 |        0.63  |          2     |
| ('formal-dinner', 'rules + 5 swipes')                    |      13.625 |              0.516 |               0     |               0.566 |        0.629 |          1.981 |
| ('formal-dinner', 'rules + 10 swipes')                   |      13.625 |              0.516 |               0     |               0.56  |        0.602 |          1.986 |
| ('formal-dinner', 'rules + 20 swipes')                   |      13.625 |              0.518 |               0     |               0.571 |        0.623 |          2     |
| ('formal-dinner', 'no rules + 20 swipes')                |     537.5   |              0.87  |               0.004 |               0.498 |        0.951 |          1.958 |
| ('gym', 'rules only')                                    |      11.125 |              0.406 |               0.263 |               0     |        0.68  |          1.933 |
| ('gym', 'rules + 0 swipes')                              |      11.125 |              0.466 |               0.303 |               0     |        0.616 |          1.967 |
| ('gym', 'rules + 5 swipes')                              |      11.125 |              0.475 |               0.321 |               0     |        0.591 |          1.927 |
| ('gym', 'rules + 10 swipes')                             |      11.125 |              0.425 |               0.297 |               0     |        0.613 |          1.947 |
| ('gym', 'rules + 20 swipes')                             |      11.125 |              0.46  |               0.317 |               0     |        0.602 |          1.913 |
| ('gym', 'no rules + 20 swipes')                          |     209.375 |              0.684 |               0.208 |               0.067 |        0.766 |          1.896 |
| ('hot-office', 'rules + 0 swipes (learned start)')       |      41.688 |              0.608 |               0     |               0.507 |        0.785 |          1.938 |
| ('hot-office', 'rules + 5 swipes (learned start)')       |      41.688 |              0.576 |               0.003 |               0.483 |        0.781 |          1.967 |
| ('hot-office', 'rules + 10 swipes (learned start)')      |      41.688 |              0.602 |               0.003 |               0.486 |        0.759 |          1.967 |
| ('hot-office', 'rules + 20 swipes (learned start)')      |      41.688 |              0.603 |               0     |               0.503 |        0.786 |          1.967 |
| ('hot-office', 'no rules + 20 swipes (learned start)')   |     209.375 |              0.763 |               0.008 |               0.481 |        0.907 |          1.933 |
| ('cool-weekend', 'rules + 0 swipes (learned start)')     |     148.875 |              0.549 |               0.065 |               0.202 |        0.833 |          1.881 |
| ('cool-weekend', 'rules + 5 swipes (learned start)')     |     148.875 |              0.632 |               0.117 |               0.099 |        0.727 |          1.914 |
| ('cool-weekend', 'rules + 10 swipes (learned start)')    |     148.875 |              0.53  |               0.076 |               0.219 |        0.815 |          1.924 |
| ('cool-weekend', 'rules + 20 swipes (learned start)')    |     148.875 |              0.638 |               0.06  |               0.171 |        0.802 |          1.914 |
| ('cool-weekend', 'no rules + 20 swipes (learned start)') |     328.125 |              0.622 |               0.064 |               0.132 |        0.855 |          1.933 |
| ('gym', 'rules + 0 swipes (learned start)')              |      11.125 |              0.469 |               0.323 |               0     |        0.61  |          1.967 |
| ('gym', 'rules + 5 swipes (learned start)')              |      11.125 |              0.476 |               0.321 |               0     |        0.598 |          1.927 |
| ('gym', 'rules + 10 swipes (learned start)')             |      11.125 |              0.434 |               0.29  |               0     |        0.609 |          1.933 |
| ('gym', 'rules + 20 swipes (learned start)')             |      11.125 |              0.46  |               0.311 |               0     |        0.601 |          1.907 |
| ('gym', 'no rules + 20 swipes (learned start)')          |     209.375 |              0.684 |               0.208 |               0.069 |        0.763 |          1.883 |

`hidden_taste_pct`: where the top 10 sit for the simulated users' hidden taste for the occasion (0.5 = average, 1 = best). The hidden taste is written from shop labels, so the Sports / Formal shares are not independent of it here. `no rules`: weather safety only.

## Run details

```
{
 "threshold_exp007": 0.5,
 "swipes": [
  0,
  5,
  10,
  20
 ],
 "simulated_users": 5,
 "noise": 0.5,
 "hidden_taste": {
  "hot-office": {
   "style": {
    "formal": 1.0,
    "sporty": -1.5
   },
   "season": {
    "summer": 0.5
   }
  },
  "cool-weekend": {
   "style": {
    "casual": 1.0,
    "formal": -0.5
   },
   "season": {
    "fall": 1.0,
    "winter": 1.0,
    "summer": -1.0
   }
  },
  "rain": {
   "season": {
    "fall": 0.5,
    "winter": 0.5,
    "summer": -0.5
   }
  },
  "formal-dinner": {
   "style": {
    "formal": 2.0,
    "sporty": -2.0
   }
  },
  "gym": {
   "style": {
    "sporty": 2.0,
    "formal": -2.0
   }
  }
 },
 "n_wardrobes": 16,
 "swipe_pool_items": 1210,
 "occasions": 5,
 "zero_shot_shape": [
  1,
  5
 ],
 "lookbooks": [
  "lookbook_swipes.png"
 ],
 "seed": 42,
 "titles": "/content/titles/polyvore_outfit_titles.json",
 "learned_start": [
  "hot-office",
  "cool-weekend",
  "gym"
 ],
 "seconds": 72.9
}
```
