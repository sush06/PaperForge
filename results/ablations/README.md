# Development validation

| Run | Clean F1 | Blur F1 | Low resolution F1 | Overall F1 | Unsupported | Abstained | Visible omissions | Visible recall | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [E0](E0.json) | 1.0000 | 0.8250 | 0.8233 | 0.8859 | 1.0000 | 0.0000 | 0.0000 | 0.9175 | 0 |
| [E1](E1.json) | 0.9983 | 0.8400 | 0.8233 | 0.8950 | 0.9950 | 0.0050 | 0.0000 | 0.9268 | 0 |
| [E2](E2.json) | 0.9983 | 0.8817 | 0.8600 | 0.9110 | 1.0000 | 0.0000 | 0.0000 | 0.9436 | 0 |
| [E3](E3.json) | 0.9983 | 0.9100 | 0.9000 | 0.9244 | 0.9950 | 0.0000 | 0.0000 | 0.9564 | 1 |
| [E4](E4.json) | 0.9983 | 0.8717 | 0.8567 | 0.9407 | 0.0000 | 1.0000 | 0.0000 | 0.9407 | 0 |
| [E5](E5.json) | 0.9983 | 0.8800 | 0.8617 | 0.9110 | 1.0000 | 0.0000 | 0.0000 | 0.9436 | 0 |

500 pages from 100 paired sources. Unsupported answers and abstentions use 200 hidden targets. Visible omissions and recall use 2,800 visible targets. Failed calls receive no abstention credit. See each JSON for per-condition scores and source-clustered intervals.
