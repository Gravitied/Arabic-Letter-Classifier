# Arabic-Letter-Classifier
Takes in any 32x32 Arabic letter and classifies it using a trained neural net

Trained on a set of 600 of each Arabic letter, decided to invert all of them and add the inverted to the dataset to account for any color changes.
Takes any ingested image and greyscales it to make sure the model doesn't predict off color.


initially had a larger 500k parameter model, but figured it was overparameterized and chose to go with 174870 parameters instead

Uses pytorch and torchvision

Input: batch, 3, 32, 32 RGB images
Conv1: 3 → 10 channels, 5×5 kernels
Conv2: 10 → 20 channels, 5×5 kernels
Fully connected: 500 → 256 → 128 → 50 → 28
Output: 28 letter classes
Total parameters: 174,870

Used SILU as the activation function.
Used ADAMw as the optimizer
Used Cross-Entropy Loss function

The model has 28 Arabic letter classes:

## Arabic Letter Classes

| Index # | Letter | Arabic |
|------:|--------|:------:|
| 0 | Alef | ا |
| 1 | Reh | ر |
| 2 | Zain | ز |
| 3 | Seen | س |
| 4 | Sheen | ش |
| 5 | Sad | ص |
| 6 | Dad | ض |
| 7 | Tah | ط |
| 8 | Zah | ظ |
| 9 | Ain | ع |
| 10 | Ghain | غ |
| 11 | Beh | ب |
| 12 | Feh | ف |
| 13 | Qaf | ق |
| 14 | Kaf | ك |
| 15 | Lam | ل |
| 16 | Meem | م |
| 17 | Noon | ن |
| 18 | Heh | ه |
| 19 | Waw | و |
| 20 | Yeh | ي |
| 21 | Teh | ت |
| 22 | Theh | ث |
| 23 | Jeem | ج |
| 24 | Hah | ح |
| 25 | Khah | خ |
| 26 | Dal | د |
| 27 | Thal | ذ |

Trained on an RX 9070xt

30 Epochs of 60 passes for about 98% accuracy.
