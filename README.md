# Edge Detection

Compares three classic ways to find edges in a picture, and uses them for real jobs: finding lane lines,
scanning a sheet of paper and counting things. Written in Python with OpenCV.

![A drawn road, and its edges found with Sobel, Laplacian and Canny](docs/methods.jpg)

![Lane lines drawn on a road, a paper on a table and the same paper made straight, and seven numbered coins](docs/uses.jpg)

The pictures are drawn by `make_samples.py`. They are cleaner than real photos, so expect more mistakes with
your own.

## Try it

You need Python 3.11 or newer:

```
pip install -r requirements.txt
python detect.py samples                 # compares the three methods for every picture
python uses.py lanes samples/road.jpg    # draws the lane lines
python uses.py scan samples/paper.jpg    # cuts out the paper and makes it straight
python uses.py count samples/coins.jpg   # counts the coins
```

The results are saved in `results`. For a grainy photo, add `--clean 5` to the first command.

Or open `Edge_Detection.ipynb` in
[Google Colab](https://colab.research.google.com/github/Asadullahqadir-1/Edge-Detection/blob/main/Edge_Detection.ipynb)
and upload your own pictures. It shows the three methods for a road, an X-ray, a product, a document and fruit.

## The three methods

| Method | How it works | Good for |
|---|---|---|
| **Sobel** | Measures how fast the brightness changes | Seeing how strong each edge is |
| **Laplacian** | Measures where that change itself changes | Thin lines, but it shows noise as well |
| **Canny** | Thins the edges and keeps weak ones only next to strong ones | Clean outlines for further work |

Canny needs to know how strong an edge must be. A fixed number finds nothing in a dark photo, so this program
chooses it for each picture with Otsu's method.

## Limits

- **Not for driving.** The lane finder expects straight lines, daylight and a camera in the middle of the car.
- The scanner needs all four corners of the paper on a darker table.
- Things that touch each other are counted as one.
- It finds outlines. It does not know what the things are.
