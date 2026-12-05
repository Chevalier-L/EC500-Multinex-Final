# Redistributable examples

Both source photographs are CC0. The two files are release-validation inputs based on photos outside the LOL-v2-real benchmark.

| Release input | Source and credit | Transformation |
|---|---|---|
| `coffee_low.png` | scikit-image `coffee.png`, Rachel Michetti, courtesy of Pikolo Espresso Bar | Resize RGB to 300×200 with Lanczos, multiply the sRGB channel codes by 0.18, then round to RGB8 |
| `chelsea_low.png` | scikit-image `chelsea.png`, Stefan van der Walt | Resize RGB to 300×200 with Lanczos, multiply the sRGB channel codes by 0.08, then round to RGB8 |

[Source documentation and author statements](https://scikit-image.org/docs/0.24.x/api/skimage.data.html#skimage.data.coffee) · [Chelsea license statement](https://scikit-image.org/docs/0.24.x/api/skimage.data.html#skimage.data.chelsea) · [CC0](https://creativecommons.org/publicdomain/zero/1.0/)

The [comparison](comparison.png) shows each darkened input, the five frozen model outputs, and the resized original photograph. Only panel presentation is resized after inference. The visual results are examples of running the software, with no measured claim about the benchmark from these two inputs.
