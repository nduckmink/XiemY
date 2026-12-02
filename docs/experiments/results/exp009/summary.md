# EXP-009 results: filter + model, occasion learned from swipes

## All occasions

| method               |   n_outfits |   hidden_taste_pct |   shop_sports_share |   shop_formal_share |   compat_pct |   shared_items |
|:---------------------|------------:|-------------------:|--------------------:|--------------------:|-------------:|---------------:|
| rules only           |      66.812 |              0.48  |               0.075 |               0.3   |        0.833 |          1.892 |
| rules + 0 swipes     |      66.812 |              0.523 |               0.082 |               0.297 |        0.764 |          1.941 |
| rules + 5 swipes     |      66.812 |              0.536 |               0.093 |               0.276 |        0.747 |          1.956 |
| rules + 10 swipes    |      66.812 |              0.53  |               0.09  |               0.302 |        0.757 |          1.944 |
| rules + 20 swipes    |      66.812 |              0.546 |               0.082 |               0.301 |        0.761 |          1.953 |
| no rules + 20 swipes |     322.5   |              0.698 |               0.072 |               0.319 |        0.901 |          1.919 |

## Per occasion

|                                           |   n_outfits |   hidden_taste_pct |   shop_sports_share |   shop_formal_share |   compat_pct |   shared_items |
|:------------------------------------------|------------:|-------------------:|--------------------:|--------------------:|-------------:|---------------:|
| ('hot-office', 'rules only')              |      41.688 |              0.488 |               0     |               0.41  |        0.879 |          1.812 |
| ('hot-office', 'rules + 0 swipes')        |      41.688 |              0.562 |               0.014 |               0.451 |        0.786 |          1.979 |
| ('hot-office', 'rules + 5 swipes')        |      41.688 |              0.533 |               0.007 |               0.442 |        0.786 |          1.958 |
| ('hot-office', 'rules + 10 swipes')       |      41.688 |              0.572 |               0.004 |               0.469 |        0.782 |          1.95  |
| ('hot-office', 'rules + 20 swipes')       |      41.688 |              0.601 |               0.001 |               0.486 |        0.792 |          1.962 |
| ('hot-office', 'no rules + 20 swipes')    |     209.375 |              0.762 |               0.006 |               0.454 |        0.915 |          1.908 |
| ('cool-weekend', 'rules only')            |     148.875 |              0.505 |               0.048 |               0.292 |        0.972 |          1.905 |
| ('cool-weekend', 'rules + 0 swipes')      |     148.875 |              0.54  |               0.03  |               0.22  |        0.9   |          1.833 |
| ('cool-weekend', 'rules + 5 swipes')      |     148.875 |              0.624 |               0.077 |               0.131 |        0.811 |          1.91  |
| ('cool-weekend', 'rules + 10 swipes')     |     148.875 |              0.543 |               0.042 |               0.217 |        0.876 |          1.952 |
| ('cool-weekend', 'rules + 20 swipes')     |     148.875 |              0.589 |               0.039 |               0.193 |        0.881 |          1.91  |
| ('cool-weekend', 'no rules + 20 swipes')  |     328.125 |              0.56  |               0.046 |               0.181 |        0.924 |          1.876 |
| ('rain', 'rules only')                    |     118.75  |              0.484 |               0.119 |               0.125 |        0.959 |          1.857 |
| ('rain', 'rules + 0 swipes')              |     118.75  |              0.494 |               0.125 |               0.131 |        0.865 |          1.929 |
| ('rain', 'rules + 5 swipes')              |     118.75  |              0.513 |               0.126 |               0.138 |        0.872 |          1.99  |
| ('rain', 'rules + 10 swipes')             |     118.75  |              0.512 |               0.157 |               0.138 |        0.859 |          1.91  |
| ('rain', 'rules + 20 swipes')             |     118.75  |              0.52  |               0.113 |               0.132 |        0.866 |          1.967 |
| ('rain', 'no rules + 20 swipes')          |     328.125 |              0.539 |               0.056 |               0.268 |        0.931 |          1.952 |
| ('formal-dinner', 'rules only')           |      13.625 |              0.499 |               0     |               0.574 |        0.648 |          1.976 |
| ('formal-dinner', 'rules + 0 swipes')     |      13.625 |              0.535 |               0     |               0.576 |        0.63  |          2     |
| ('formal-dinner', 'rules + 5 swipes')     |      13.625 |              0.524 |               0     |               0.568 |        0.632 |          1.99  |
| ('formal-dinner', 'rules + 10 swipes')    |      13.625 |              0.54  |               0     |               0.576 |        0.625 |          1.99  |
| ('formal-dinner', 'rules + 20 swipes')    |      13.625 |              0.529 |               0     |               0.584 |        0.629 |          1.99  |
| ('formal-dinner', 'no rules + 20 swipes') |     537.5   |              0.916 |               0.007 |               0.546 |        0.954 |          1.946 |
| ('gym', 'rules only')                     |      11.125 |              0.406 |               0.263 |               0     |        0.68  |          1.933 |
| ('gym', 'rules + 0 swipes')               |      11.125 |              0.466 |               0.303 |               0     |        0.616 |          1.967 |
| ('gym', 'rules + 5 swipes')               |      11.125 |              0.474 |               0.325 |               0     |        0.61  |          1.92  |
| ('gym', 'rules + 10 swipes')              |      11.125 |              0.46  |               0.315 |               0     |        0.619 |          1.907 |
| ('gym', 'rules + 20 swipes')              |      11.125 |              0.471 |               0.325 |               0     |        0.612 |          1.927 |
| ('gym', 'no rules + 20 swipes')           |     209.375 |              0.676 |               0.239 |               0.122 |        0.787 |          1.912 |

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
 "seconds": 61.8
}
```
