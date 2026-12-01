# EXP-003 results: Style model (embedding quality + preference learning)

Model: fashion-clip. Items: 5997 (train 4198, test 1799).

## A1. Nearest neighbours: share of the K most similar test items with the same label (precision@K)

| label    |   n_items |   chance |   base@5 |   base@10 |   attr@5 |   attr@10 |   hybrid@5 |   hybrid@10 |
|:---------|----------:|---------:|---------:|----------:|---------:|----------:|-----------:|------------:|
| style    |      1794 |   0.542  |   0.8688 |    0.8534 |   0.866  |    0.8636 |     0.8717 |      0.8651 |
| category |      1799 |   0.1082 |   0.9012 |    0.8857 |   0.9152 |    0.9063 |     0.9205 |      0.9131 |
| color    |      1793 |   0.1517 |   0.4705 |    0.4433 |   0.6958 |    0.6686 |     0.6684 |      0.6381 |
| pattern  |       533 |   0.2578 |   0.7336 |    0.7008 |   0.8308 |    0.8113 |     0.8259 |      0.7983 |
| season   |      1798 |   0.419  |   0.5515 |    0.5302 |   0.4772 |    0.479  |     0.516  |      0.5004 |

`chance` = what random neighbours would give. `season` was never used to train anything.

## A2. Clustering (k-means with k = number of labels)

| label    |   n_items |   n_clusters |   base_nmi |   base_silhouette |   attr_nmi |   attr_silhouette |   hybrid_nmi |   hybrid_silhouette |
|:---------|----------:|-------------:|-----------:|------------------:|-----------:|------------------:|-------------:|--------------------:|
| style    |      1794 |            3 |     0.0451 |            0.071  |     0.5585 |            0.2115 |       0.1008 |              0.1624 |
| category |      1799 |           15 |     0.8023 |            0.1412 |     0.7438 |            0.3779 |       0.8286 |              0.3082 |
| color    |      1793 |            9 |     0.1513 |           -0.0367 |     0.1498 |            0.0931 |       0.1717 |              0.0505 |

NMI: 0 = clusters unrelated to labels, 1 = clusters match labels exactly. Silhouette: > 0 means items sit closer to their own label than to others.

## B. Preference learning, 5 named personas: precision@10 (columns = likes + dislikes given)

| setup             |   1+1 |   3+3 |   5+5 |   10+10 |
|:------------------|------:|------:|------:|--------:|
| attr / centroid   | 0.572 | 0.68  | 0.728 |   0.74  |
| attr / logreg     | 0.572 | 0.684 | 0.72  |   0.78  |
| base / centroid   | 0.508 | 0.604 | 0.72  |   0.728 |
| base / logreg     | 0.508 | 0.604 | 0.72  |   0.724 |
| hybrid / centroid | 0.604 | 0.676 | 0.72  |   0.76  |
| hybrid / logreg   | 0.604 | 0.672 | 0.712 |   0.764 |

## B. Preference learning, 5 named personas: auc (columns = likes + dislikes given)

| setup             |   1+1 |   3+3 |   5+5 |   10+10 |
|:------------------|------:|------:|------:|--------:|
| attr / centroid   | 0.746 | 0.821 | 0.839 |   0.87  |
| attr / logreg     | 0.746 | 0.821 | 0.844 |   0.876 |
| base / centroid   | 0.7   | 0.77  | 0.791 |   0.827 |
| base / logreg     | 0.7   | 0.772 | 0.796 |   0.835 |
| hybrid / centroid | 0.742 | 0.818 | 0.834 |   0.866 |
| hybrid / logreg   | 0.742 | 0.819 | 0.838 |   0.871 |

Chance precision@10 for 5 named personas: 0.152

## B. Preference learning, random users: precision@10 (columns = likes + dislikes given)

| setup             |   1+1 |   3+3 |   5+5 |   10+10 |
|:------------------|------:|------:|------:|--------:|
| attr / centroid   | 0.46  | 0.528 | 0.572 |   0.658 |
| attr / logreg     | 0.46  | 0.524 | 0.568 |   0.658 |
| base / centroid   | 0.382 | 0.456 | 0.504 |   0.566 |
| base / logreg     | 0.382 | 0.458 | 0.5   |   0.565 |
| hybrid / centroid | 0.448 | 0.516 | 0.579 |   0.647 |
| hybrid / logreg   | 0.448 | 0.519 | 0.575 |   0.649 |

## B. Preference learning, random users: auc (columns = likes + dislikes given)

| setup             |   1+1 |   3+3 |   5+5 |   10+10 |
|:------------------|------:|------:|------:|--------:|
| attr / centroid   | 0.64  | 0.709 | 0.733 |   0.765 |
| attr / logreg     | 0.64  | 0.711 | 0.737 |   0.775 |
| base / centroid   | 0.597 | 0.662 | 0.677 |   0.714 |
| base / logreg     | 0.597 | 0.663 | 0.679 |   0.72  |
| hybrid / centroid | 0.635 | 0.704 | 0.727 |   0.76  |
| hybrid / logreg   | 0.635 | 0.705 | 0.73  |   0.767 |

Chance precision@10 for random users: 0.150

## Timing

```
{
 "model": "fashion-clip",
 "n_items": 5997,
 "n_train": 4198,
 "n_test": 1799,
 "embed_sec": 0.0,
 "part_a_sec": 5.3,
 "part_b_sec": 93.9
}
```
