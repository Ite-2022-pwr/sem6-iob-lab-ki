import sys

import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt


# Wykorzystywane w zadaniach zdjęcie
image = cv.imread("images/example.jpg")

def init():
    global image
    # Ustawienie rozmarów wyświetlanych obrazów
    plt.rcParams["figure.figsize"] = (18, 8)

    # Sprawdzenie, czy obraz został poprawnie wczytany
    if image is None:
        print("Błąd: Nie można wczytać obrazu! - sprawdź ścieżkę")
        return

    image = cv.cvtColor(image, cv.COLOR_BGR2RGB)


def zad1():
    # Filtr gornoprzepustowy
    kernel = np.array([
        [-1, -1, -1],
        [-1, 8, -1],
        [-1, -1, -1],
    ], dtype=np.float32)

    # Zastosowanie filtra
    filtered_image = cv.filter2D(image, -1, kernel=kernel)

    plt.figure('Zad 1')
    # Wyświetlenie oryginalnego obrazu
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Oryginalny obraz")

    # Wyświetlenie przekształconego obrazu
    plt.subplot(1, 2, 2)
    plt.imshow(filtered_image)
    plt.title("Obraz po filtracji")

    plt.show()


def zad2():
    # Konwersja na float'a - liczby z przedzialu 0 - 1
    image_float_RGB = np.array(image, dtype='float32')
    image_float_RGB /= 255.0

    RGB_matrix = np.array([
            [0.393, 0.769, 0.189],
            [0.349, 0.689, 0.168],
            [0.272, 0.534, 0.131],
    ])

    # Przekształcenie obrazu
    image_float_RGB = np.dot(image_float_RGB, RGB_matrix.T)

    # Przycięcie wartości do zakresu [0,1]
    image_float_RGB = np.clip(image_float_RGB, 0, 1)

    plt.figure('Zad 2')
    # Wyświetlenie oryginalnego obrazu
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Oryginalny obraz")

    # Wyswietlenie przekształconego obrazu
    plt.subplot(1, 2, 2)
    plt.imshow(image_float_RGB)
    plt.title("Obraz po przekształceniu")

    plt.show()


def zad3(show=True):
    image_uint_ycbcr = np.array(image, dtype="uint8")

    ycbcr_matrix = np.array([
            [0.229, 0.587, 0.114],
            [0.500, -0.418, -0.082],
            [-0.168, -0.331, 0.500],
    ])

    # Przekształcenie kolorów do YcbCr
    for row in image_uint_ycbcr:
        for column in row:
            new_column = ycbcr_matrix.dot(column)
            column[0] = new_column[0]
            column[1] = new_column[1] + 128
            column[2] = new_column[2] + 128
    image_uint_ycbcr = np.clip(image_uint_ycbcr, 0, 255)

    # Konwersja odwrotna
    rollback_image = cv.cvtColor(image_uint_ycbcr, cv.COLOR_YCrCb2RGB)

    if not show:
        return image_uint_ycbcr

    plt.figure('Zad 3')
    # Wyświetlenie oryginalnego i przekształconego obrazu oraz po konwersji odwrotnej
    plt.subplot(2, 3, 1)
    plt.imshow(image)
    plt.title("Oryginalny obraz")
    plt.subplot(2, 3, 2)
    plt.imshow(image_uint_ycbcr)
    plt.title("Przekształcony obraz - YCbCr")
    plt.subplot(2, 3, 3)
    plt.imshow(rollback_image)
    plt.title("Konwersja odwrotna")

    # Wyświetlenie składowych Y Cb Cr
    plt.subplot(2, 3, 4)
    plt.imshow(image_uint_ycbcr[:, :, 0], cmap="Greys_r") # Y
    plt.title("Składowa Y")
    plt.subplot(2, 3, 5)
    plt.imshow(image_uint_ycbcr[:, :, 1], cmap="Greys_r") # Cb
    plt.title("Składowa Cb")
    plt.subplot(2, 3, 6)
    plt.imshow(image_uint_ycbcr[:, :, 2], cmap="Greys_r") # Cr
    plt.title("Składowa Cr")

    plt.show()


def zad4(show=True):
    image_ycbcr = zad3(False)

    # Downsampling
    CR = image_ycbcr[0::2, 0::2, 1]
    CB = image_ycbcr[0::2, 0::2, 2]

    cr_rows, cr_cols = CR.shape

    # Upsampling
    for row in range(0, cr_rows):
        for column in range(0, cr_cols):
            image_ycbcr[2 * row + 1, 2 * column, 1] = CR[row, column]
            image_ycbcr[2 * row + 1, 2 * column, 2] = CB[row, column]

            image_ycbcr[2 * row, 2 * column + 1, 1] = CR[row, column]
            image_ycbcr[2 * row, 2 * column + 1, 2] = CB[row, column]

            image_ycbcr[2 * row + 1, 2 * column + 1, 1] = CR[row, column]
            image_ycbcr[2 * row + 1, 2 * column + 1, 2] = CB[row, column]

    image_DVB = cv.cvtColor(image_ycbcr, cv.COLOR_YCrCb2RGB)

    if not show:
        return image_DVB

    plt.figure('Zad 4')
    # Wyświetlenie oryginalnego i przekształconego obrazu
    plt.subplot(2, 3, 1)
    plt.imshow(image)
    plt.title("Oryginalny obraz")
    plt.subplot(2, 3, 2)
    plt.imshow(image_ycbcr)
    plt.title("Obraz po down- oraz upsamplingu")
    plt.subplot(2, 3, 3)
    plt.imshow(image_DVB)
    plt.title("Obraz po transmisji")

    # Wyświetlenie składowych Y Cb Cr
    plt.subplot(2, 3, 4)
    plt.imshow(image_ycbcr[:, :, 0], cmap="Greys_r")  # Y
    plt.title("Składowa Y")
    plt.subplot(2, 3, 5)
    plt.imshow(image_ycbcr[:, :, 1], cmap="Greys_r")  # Cb
    plt.title("Składowa Cb")
    plt.subplot(2, 3, 6)
    plt.imshow(image_ycbcr[:, :, 2], cmap="Greys_r")  # Cr
    plt.title("Składowa Cr")

    plt.show()


def zad5():
    rollback_image = zad3(False)
    image_DVB = zad4(False)

    row, col, _ = rollback_image.shape
    n = row * col # Liczba pikseli
    m = 3 # Liczba kanałów
    mse = (1 / (m * n)) * np.sum((cv.cvtColor(rollback_image, cv.COLOR_YCrCb2RGB) - image_DVB) ** 2)
    print("Błąd średniokwadratowy (MSE): ", mse)


def main():
    init()

    print("Wybierz zadanie:")
    print("1. Filtr górnoprzepustowy")
    print("2. Zmiennoprzecinkowy RGB")
    print("3. Konwersja RGB na YCbCr")
    print("4. Symulacja transmisji obrazu w systemie DVB")
    print("5. Błąd średniokwadratowy (MSE)")
    print("Q. Wyjście")
    print("")

    while True:
        choice = input('Podaj polecenie: ')
        match choice:
            case "1":
                zad1()
            case "2":
                zad2()
            case "3":
                zad3()
            case "4":
                zad4()
            case "5":
                zad5()
            case "Q" | "q":
                break
            case _:
                print("Niepoprawny wybór!")


if __name__ == '__main__':
    main()