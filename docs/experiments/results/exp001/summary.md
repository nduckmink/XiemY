# EXP-001 results (1000 images)

## Macro F1

| model               |   group |   category |   color |   pattern |   style |
|:--------------------|--------:|-----------:|--------:|----------:|--------:|
| clip-b32            |  0.9269 |     0.7445 |  0.4259 |    0.6839 |  0.2509 |
| fashion-clip        |  0.9263 |     0.812  |  0.6456 |    0.8102 |  0.4895 |
| marqo-fashionsiglip |  0.9101 |     0.832  |  0.6288 |    0.8468 |  0.5508 |
| siglip2-base        |  0.9383 |     0.8295 |  0.5833 |    0.8413 |  0.5848 |

Images with a label per attribute: category=1000, color=997, group=1000, pattern=299, style=1000

## Size and speed

| model               |   approx_params_m |   images_per_sec |   cpu_images_per_sec |
|:--------------------|------------------:|-----------------:|---------------------:|
| clip-b32            |               150 |             12.5 |                 14.1 |
| fashion-clip        |               150 |             14.4 |                 13.8 |
| marqo-fashionsiglip |               200 |              3.4 |                  3.5 |
| siglip2-base        |               375 |              2.9 |                  2.6 |

Targets (end of Q2, after linear probe/LoRA): category >= 0.9, color >= 0.75, pattern >= 0.65, style >= 0.65
