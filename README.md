# Arabic-Letter-Classifier
Takes in any 32x32 Arabic letter and classifies it using a trained neural net

Trained on a set of 600 of each Arabic letter, decided to invert all of them and add the inverted to the dataset to account for any color changes.
Takes any ingested image and greyscales it to make sure the model doesn't predict off color.


initially had a larger 500k parameter model, but figured it was overparameterized and chose to go with 174870 parameters instead

Input: batch, 3, 32, 32 RGB images
Conv1: 3 → 10 channels, 5×5 kernels
Conv2: 10 → 20 channels, 5×5 kernels
Fully connected: 500 → 256 → 128 → 50 → 28
Output: 28 letter classes
Total parameters: 174,870

The model has 28 Arabic letter classes:

Index	Letter class	Arabic letter
0	alef	ا
1	reh	ر
2	zain	ز
3	seen	س
4	sheen	ش
5	sad	ص
6	dad	ض
7	tah	ط
8	zah	ظ
9	ain	ع
10	ghain	غ
11	beh	ب
12	feh	ف
13	qaf	ق
14	kaf	ك
15	lam	ل
16	meem	م
17	noon	ن
18	heh	ه
19	waw	و
20	yeh	ي
21	teh	ت
22	theh	ث
23	jeem	ج
24	hah	ح
25	khah	خ
26	dal	د
27	thal	ذ

Trained on an RX 9070xt
