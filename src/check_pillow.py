"""Regression check for the upstream Pillow fix in PR 10641."""
from PIL import Image, ImageMath


def check():
    a = Image.new("I", (1, 1), -(2**31))
    b = Image.new("I", (1, 1), -1)
    quotient = ImageMath.lambda_eval(lambda m: m["a"] / m["b"], a=a, b=b)
    remainder = ImageMath.lambda_eval(lambda m: m["a"] % m["b"], a=a, b=b)
    assert quotient.getpixel((0, 0)) == -(2**31)
    assert remainder.getpixel((0, 0)) == 0


if __name__ == "__main__":
    check()
