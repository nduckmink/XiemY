# EXP-002 results: zero-shot vs linear probe

## Macro F1 on held-out test images

| row                                |   group |   category |   color |   pattern |   style |
|:-----------------------------------|--------:|-----------:|--------:|----------:|--------:|
| fashion-clip / linear-probe        |  0.9744 |     0.9008 |  0.7442 |    0.9028 |  0.8673 |
| fashion-clip / zero-shot           |  0.9289 |     0.8244 |  0.6255 |    0.8035 |  0.6908 |
| marqo-fashionsiglip / linear-probe |  0.9688 |     0.8868 |  0.7339 |    0.9052 |  0.8741 |
| marqo-fashionsiglip / zero-shot    |  0.8997 |     0.8235 |  0.604  |    0.863  |  0.7731 |

Images per attribute (train / test): category=4799/1198, color=4778/1194, group=4799/1198, pattern=1366/360, style=4784/1194

## Size and speed (embedding step)

| model               |   approx_params_m |   images_per_sec |
|:--------------------|------------------:|-----------------:|
| fashion-clip        |               150 |              5.3 |
| marqo-fashionsiglip |               200 |              2.6 |

Targets (end of Q2): category >= 0.9, color >= 0.75, pattern >= 0.65, style >= 0.65
