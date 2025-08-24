import cv2
import numpy as np
from matplotlib import pyplot as plt


def choose_struct_elem():
    print("Wybierz rodzaj elementu strukturalnego:")
    print("1. Krzyż 3x3")
    print("2. Kwadrat 3x3")
    print("3. Pionowa linia 7x1")
    print("4. \"Koło\" d = 7")

    while True:
        choice = input('Podaj numer: ')
        match choice:
            case "1":
                return  np.array([
                            [0, 1, 0],
                            [1, 1, 1],
                            [0, 1, 0]
                        ], dtype=np.uint8)
            case "2":
                return  np.array([
                            [1, 1, 1],
                            [1, 1, 1],
                            [1, 1, 1]
                        ], dtype=np.uint8)
            case "3":
                return  np.array([
                            [1],
                            [1],
                            [1],
                            [1],
                            [1],
                            [1],
                            [1]
                        ], dtype=np.uint8)
            case "4":
                return  np.array([
                            [0, 0, 0, 1, 0, 0, 0],
                            [0, 0, 1, 1, 1, 0, 0],
                            [0, 1, 1, 1, 1, 1, 0],
                            [1, 1, 1, 1, 1, 1, 1],
                            [0, 1, 1, 1, 1, 1, 0],
                            [0, 0, 1, 1, 1, 0, 0],
                            [0, 0, 0, 1, 0, 0, 0],
                        ], dtype=np.uint8)
            case _:
                print("Niepoprawny wybór!")


def show_result(images, titles):
    plt.figure(figsize=(18, 6))
    for i in range(len(images)):
        plt.subplot(1, len(images), i + 1)
        plt.imshow(images[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')
    plt.show()



def erode(binary_img, struct_elem):
    img_h, img_w = binary_img.shape
    str_h, str_w = struct_elem.shape
    pad_h, pad_w = str_h // 2, str_w // 2

    # Dodanie obramowania do obrazu - padding
    # mode='edge' - powielenie wartości brzegowych -> białe tło - padding '255', czarne tło - padding '0'
    padded = np.pad(binary_img, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')

    output = np.zeros_like(binary_img)

    for i in range(img_h):
        for j in range(img_w):
            # Okno o rozmiarze elementu strukturalnego
            window = padded[i:i + str_h, j:j + str_w]
            # Erozja - wszystkie 1-ki w elemencie strukturalnym muszą pokrywać się z 1-kami (255) w obrazie
            mask = struct_elem == 1             # Zamiana 1 na True, 0 na False w elemencie strukturalnym
            covered_pixels = window[mask]       # Wyciągnięcie pikseli, które są przykryte przez 1-ki z maski
            expected = struct_elem[mask] * 255  # Wzorzec -> [1, 1, 1, 1] * 255 = [255, 255, 255, 255]
            if np.array_equal(covered_pixels, expected):
                # 1-ki z elementu strukturalnego przykryły tylko piksele białe - zostaje biały piksel
                output[i, j] = 255
    return output



def zad1():
    # Binaryzacja obrazu
    # wartość piksela  > 127 -> ustaw 255 (biały)
    # wartość piksela <= 127 -> ustaw 0 (czarny)
    image = cv2.imread("images_original/test2.png", cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

    kernel = choose_struct_elem()
    print("Proszę czekać...")
    eroded = erode(binary, kernel)
    contour = cv2.subtract(binary, eroded)

    # Wyniki
    titles = ['Oryginał', 'Erozja', 'Kontur']
    images = [binary, eroded, contour]
    show_result(images, titles)


def dilate(binary_img, struct_elem):
    img_h, img_w = binary_img.shape
    str_h, str_w = struct_elem.shape
    pad_h, pad_w = str_h // 2, str_w // 2

    padded = np.pad(binary_img, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    output = np.zeros_like(binary_img)

    for i in range(img_h):
        for j in range(img_w):
            # Jeśli centrum elementu strukturalnego znajduje się na białym pikselu
            if padded[i + pad_h, j + pad_w] == 255:
                # Nałóż element strukturalny w tym miejscu
                for m in range(str_h):
                    for n in range(str_w):
                        if struct_elem[m, n] == 1:
                            # Pozycja w obrazie wynikowym
                            # (i, j) to środek elementu strukturalnego
                            y = i + (m - pad_h)
                            x = j + (n - pad_w)
                            # Sprawdzenie, czy mieści się w granicach (czy nie jest na paddingu)
                            if 0 <= y < img_h and 0 <= x < img_w:
                                output[y, x] = 255
    return output


def zad2():
    image = cv2.imread("images_original/test1.png", cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

    kernel = choose_struct_elem()
    print("Proszę czekać...")
    # Sama dylatacja
    dilated = dilate(binary, kernel)
    contour = cv2.subtract(dilated, binary)

    # Wyniki samej dylatacji
    titles = ['Oryginał', 'Dylatacja', 'Kontur']
    images = [binary, dilated, contour]
    show_result(images, titles)

    print("Proszę czekać...")
    # Erozja + dylatacja
    eroded = erode(binary, kernel)
    eroded_then_dilated = dilate(eroded, kernel)

    # Wyniki erozji + dylatacji
    titles = ['Oryginał', 'Erozja', 'Erozja + dylatacja']
    images = [binary, eroded, eroded_then_dilated]
    show_result(images, titles)


def zad3():
    image = cv2.imread("images_original/test3.png", cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

    kernel = choose_struct_elem()
    print("Proszę czekać...")

    # Dylatacja + erozja
    dilated = dilate(binary, kernel)
    dilated_then_eroded = erode(dilated, kernel)

    # Wyniki dylatacji + erozji
    titles = ['Oryginał', 'Dylatacja', 'Dylatacja + erozja']
    images = [binary, dilated, dilated_then_eroded]
    show_result(images, titles)


def zad4():
    image = cv2.imread("images_original/test3.png", cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

    kernel = choose_struct_elem()
    print("Proszę czekać...")

    # Erozja + dylatacja
    eroded = erode(binary, kernel)
    eroded_then_dilated = dilate(eroded, kernel)

    # Wyniki erozji + dylatacji
    titles = ['Oryginał', 'Erozja', 'Erozja + dylatacja']
    images = [binary, eroded, eroded_then_dilated]
    show_result(images, titles)


def gradient_with_internal_and_external(binary, kernel):
    dilated = dilate(binary, kernel)
    eroded = erode(binary, kernel)
    gradient = cv2.subtract(dilated, eroded)

    external_gradient = cv2.subtract(dilated, binary)
    internal_gradient = cv2.subtract(binary, eroded)

    return gradient, external_gradient, internal_gradient


def zad5():
    #
    # test1.png
    #
    image = cv2.imread("images_original/test1.png", cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

    kernel = choose_struct_elem()
    print("Proszę czekać...")

    # Gradient
    gradient, external_gradient, internal_gradient = gradient_with_internal_and_external(binary, kernel)

    titles = ['Oryginał', 'Gradient', 'Zewnętrzny gradient', 'Wewnętrzny gradient']
    images = [binary, gradient, external_gradient, internal_gradient]
    show_result(images, titles)
    print("Proszę czekać...")

    # Laplasjan
    laplacian = cv2.subtract(external_gradient, internal_gradient)
    titles = ['Oryginał', 'Laplasjan', 'Zewnętrzny gradient', 'Wewnętrzny gradient']
    images = [binary, laplacian, external_gradient, internal_gradient]
    show_result(images, titles)
    print("Proszę czekać...")

    #
    # test2.png
    #
    image = cv2.imread("images_original/test2.png", cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

    # Gradient
    gradient, external_gradient, internal_gradient = gradient_with_internal_and_external(binary, kernel)

    titles = ['Oryginał', 'Gradient', 'Zewnętrzny gradient', 'Wewnętrzny gradient']
    images = [binary, gradient, external_gradient, internal_gradient]
    show_result(images, titles)
    print("Proszę czekać...")

    # Laplasjan
    laplacian = cv2.subtract(external_gradient, internal_gradient)
    titles = ['Oryginał', 'Laplasjan', 'Zewnętrzny gradient', 'Wewnętrzny gradient']
    images = [binary, laplacian, external_gradient, internal_gradient]
    show_result(images, titles)


def test():
    image = cv2.imread("images_original/test1.png", cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

    kernel = choose_struct_elem()
    eroded = erode(binary, kernel)
    eroded = erode(eroded, kernel)
    contour = cv2.subtract(binary, eroded)

    # Wyniki
    titles = ['Oryginał', 'Erozja', 'Kontur']
    images = [binary, eroded, contour]
    show_result(images, titles)


def main():
    print("Wybierz zadanie:")
    print("1. Erozja")
    print("2. Dylatacja, erozja i dylatacja")
    print("3. Domknięcie")
    print("4. Otwarcie")
    print("5. Gradient i Laplasjan")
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
            # case "0":
            #     test()
            case "Q" | "q":
                break
            case _:
                print("Niepoprawny wybór!")


if __name__ == '__main__':
    main()