import cv2
from matplotlib import pyplot
import numpy


# Ustawienie rozmarów wyświetlanych obrazów
pyplot.rcParams["figure.figsize"] = (18, 9)

#
# Wczytanie obrazów źródłowych
#
# źródło grafiki colors.jpg: https://unsplash.com/photos/gT5kuls6Y6Q
# źródło grafiki gaclaw-na-kuchni.jpg: własne
#
image_from_file = cv2.imread('images/colors.jpg')
#image_from_file = cv2.imread('images/gaclaw-na-kuchni.jpg')
image_gray = cv2.cvtColor(image_from_file, cv2.COLOR_BGR2GRAY)
image_color = cv2.cvtColor(image_from_file, cv2.COLOR_BGR2RGB)
print('Rozmiar obrazka: ', image_from_file.shape)



def find_closest_palette_color_zad1(old_pixel):
    return round(old_pixel / 255) * 255


def zad1():
    output = numpy.copy(image_gray)
    output = output.astype(int)
    pic_height, pic_width = output.shape
    #
    # Algorytm
    #
    for y in range(pic_height):
        for x in range(pic_width):
            old_pixel = output[y][x]
            new_pixel = find_closest_palette_color_zad1(old_pixel)
            output[y][x] = new_pixel
            quant_error = old_pixel - new_pixel
            if x + 1 < pic_width:
                output[y    ][x + 1] = output[y][x + 1] + quant_error * 7 / 16
            if y + 1 < pic_height:
                output[y + 1][x] = output[y + 1][x] + quant_error * 5 / 16
                if x - 1 > 0:
                    output[y + 1][x - 1] = output[y + 1][x - 1] + quant_error * 3 / 16
                if x + 1 < pic_width:
                    output[y + 1][x + 1] = output[y + 1][x + 1] + quant_error * 1 / 16
    # Przekształcenie na wartość z zakresu 0 - 255
    numpy.clip(output, 0, 255)
    output = output.astype(dtype=numpy.uint8)
    #
    # Wyświetlenie
    #
    pyplot.imsave("wyniki/zad1.png", output, cmap='gray')
    pyplot.imshow(output, cmap='gray')
    pyplot.title("Dithering (algorytm Floyda–Steinberga) w skali szarości")
    pyplot.show()

    #
    # Histogram
    #
    histr = cv2.calcHist([output], [0], None, [256], [0, 256])
    pyplot.plot(histr)
    pyplot.xlim([-1, 256])
    pyplot.xlabel('Wartośc składowej koloru []')
    pyplot.ylabel('Liczba pikseli obrazu []')
    pyplot.show()


def find_closest_palette_color_zad2(old_pixel, k=5):
    to_return = [0, 0, 0]
    to_return[0] = round((k - 1) * (old_pixel[0] / 255)) * (255 / (k - 1))
    to_return[1] = round((k - 1) * (old_pixel[1] / 255)) * (255 / (k - 1))
    to_return[2] = round((k - 1) * (old_pixel[2] / 255)) * (255 / (k - 1))
    return to_return


def zad2():
    output = numpy.copy(image_color)
    output = output.astype(dtype=int)
    pic_height, pic_width, _ = output.shape
    reduced = numpy.copy(image_color)
    K = 10

    #
    # Algorytm
    #
    for y in range(pic_height - 1):
        for x in range(pic_width - 1):
            oldpixel = [output[y][x][0], output[y][x][1], output[y][x][2]]
            newpixel = find_closest_palette_color_zad2(oldpixel, K)
            reduced[y][x] = find_closest_palette_color_zad2(reduced[y][x], K)
            output[y][x] = newpixel
            for i in range(3):
                quant_error = oldpixel[i] - newpixel[i]
                output[y    ][x + 1][i] = output[y    ][x + 1][i] + quant_error * 7 / 16
                output[y + 1][x - 1][i] = output[y + 1][x - 1][i] + quant_error * 3 / 16
                output[y + 1][x    ][i] = output[y + 1][x    ][i] + quant_error * 5 / 16
                output[y + 1][x + 1][i] = output[y + 1][x + 1][i] + quant_error * 1 / 16
    # Przekształcenie na wartość z zakresu 0 - 255
    numpy.clip(output, 0, 255)
    output = output.astype(dtype=numpy.uint8)
    #
    # Wyświetlenie
    #
    pyplot.imsave("wyniki/zad2.png", output)
    pyplot.imsave("wyniki/zad2-redukcja.png", reduced)
    fig, ax = pyplot.subplots(1, 2)
    ax[0].set_title("Dithering (algorytm Floyda–Steinberga) w kolorze")
    ax[0].imshow(output)
    ax[1].set_title("Obrazek po samej redukcji barw")
    ax[1].imshow(reduced)
    pyplot.show()
    #
    # Histogram
    #
    color = ('r', 'g', 'b')

    for i, col in enumerate(color):
        histr = cv2.calcHist([output], [i], None, [256], [0, 256])
        pyplot.plot(histr, color=col)
        pyplot.xlim([-1, 256])
        pyplot.xlabel('Wartośc składowej koloru []')
        pyplot.ylabel('Liczba pikseli obrazu []')
    pyplot.show()


import math

#
# Przygotowanie płótna
#
width = 80
height = 60
image = numpy.zeros((height, width, 3), dtype=numpy.uint8)

def sign(x):
    if x == 0:
        return 0
    return math.copysign(1, x)


#
# Funkcja rysująca punkt
#
# NOTE(sdatko): punkt 0,0 to lewy dolny róg obrazu
#
def draw_point(image, x, y, color=(255, 255, 255)):
    image[image.shape[0] - 1 - y, x, :] = color


# Funkcja do wyznaczania pola = 1/2 * AC x AB, gdzie AC x AB to iloczyn wektorowy
def get_area(a, b, c):
    AB = [b[0] - a[0], b[1] - a[1]]
    AC = [c[0] - a[0], c[1] - a[1]]

    return (AC[0] * AB[1] - AB[0] * AC[1]) / 2


#
# Funkcja rysująca linię
#
def draw_line_zad3(image, x1, y1, x2, y2, col=(0, 255, 128)):
    # Algorytm Bresenhama
    # Wyznaczenie wielkości pomocniczych
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    col1 = numpy.asarray(col)

    Xi = 0 if dx == 0 else (x2 - x1) / dx
    Yi = 0 if dy == 0 else (y2 - y1) / dy

    # Określenie początkowej wartości błędu
    if dx > dy:
        d = 2 * dy - dx
    else:
        d = 2 * dx - dy

    # Rysowanie w punkcie początkowym
    x0, y0 = x1, y1
    draw_point(image, x0, y0, col1)

    # Powtarzanie w pętli aż do osiągnięcia punktu docelowego
    while x0 != x2 or y0 != y2:
        if dx > dy:
            x0 += Xi
            d += 2 * dy
            if d >= 0:
                y0 += Yi
                d -= 2 * dx
        else:
            y0 += Yi
            d += 2 * dx
            if d >= 0:
                x0 += Xi
                d -= 2 * dy
        draw_point(image, int(x0), int(y0), col1)


#
# Funkcja rysująca trójkąt
#
def draw_triangle_zad3(image, a, b, c, col=[255, 0, 128]):
    col1 = numpy.asarray(col)

    # Minimalne i maksymalne współrzędne - ograniczenie do prostokąta otaczającego trójkąt
    x_min = min(a[0], b[0], c[0])
    y_min = min(a[1], b[1], c[1])

    x_max = max(a[0], b[0], c[0])
    y_max = max(a[1], b[1], c[1])

    for x in range(x_min, x_max):
        for y in range(y_min, y_max):
            point = (x, y)  # Punkt w prostokącie

            # Pola trzech trójkątów
            p1 = get_area(a, b, point)
            p2 = get_area(b, c, point)
            p3 = get_area(c, a, point)

            # Jeśli znaki wyników są takie same to punkt P należy do trójkąta
            if sign(p1) == sign(p2) and sign(p2) == sign(p3) and sign(p1) == sign(p3):
                draw_point(image, x, y, col1)


def zad3():
    #
    # Rysowanie
    #
    draw_point(image, 70, 5)
    draw_line_zad3(image, 4, 10, 50, 18)
    draw_triangle_zad3(image, (15, 30), (50, 50), (60, 20))
    #
    # Wyświetlenie
    #
    pyplot.imsave("wyniki/zad3.png", image)
    pyplot.imshow(image)
    pyplot.show()



#
# Funkcja rysująca linię
#
def draw_line_zad4(image, x1, y1, x2, y2, col1=(64, 64, 64), col2=(255, 255, 255)):
    # Algorytm Bresenhama
    # Wyznaczenie wielkości pomocniczych
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    col1 = numpy.asarray(col1)
    col2 = numpy.asarray(col2)

    Xi = 0 if dx == 0 else (x2 - x1) / dx
    Yi = 0 if dy == 0 else (y2 - y1) / dy

    # Określenie początkowej wartości błędu
    if dx > dy:
        d = 2 * dy - dx
        diff = (col2 - col1) // dx
    else:
        d = 2 * dx - dy
        diff = (col2 - col1) // dy

    # Rysowanie w punkcie początkowym
    x0, y0 = x1, y1
    C = col1
    draw_point(image, x0, y0, col1)

    # Powtarzanie w pętli aż do osiągnięcia punktu docelowego
    while x0 != x2 or y0 != y2:
        C = numpy.clip(C + diff, 0, 255)
        if dx > dy:
            x0 += Xi
            d += 2 * dy
            if d >= 0:
                y0 += Yi
                d -= 2 * dx
        else:
            y0 += Yi
            d += 2 * dx
            if d >= 0:
                x0 += Xi
                d -= 2 * dy
        draw_point(image, int(x0), int(y0), C)


#
# Funkcja rysująca trójkąt
#
def draw_triangle_zad4(image, a, b, c, col1=[255, 0, 0], col2=[0, 255, 0], col3=[0, 0, 255]):
    col1 = numpy.asarray(col1)
    col2 = numpy.asarray(col2)
    col3 = numpy.asarray(col3)

    # Minimalne i maksymalne współrzędne - ograniczenie do prostokąta otaczającego trójkąt
    x_min = min(a[0], b[0], c[0])
    y_min = min(a[1], b[1], c[1])

    x_max = max(a[0], b[0], c[0])
    y_max = max(a[1], b[1], c[1])

    for x in range(x_min, x_max):
        for y in range(y_min, y_max):
            point = (x, y) # Punkt w prostokącie

            # Pola trzech trójkątów
            p1 = get_area(a, b, point)
            p2 = get_area(b, c, point)
            p3 = get_area(c, a, point)
            l = get_area(a, b, c)

            # Ważenie względem pól trójkątów
            w1 = p1 / l
            w2 = p2 / l
            w3 = p3 / l
            Cp = w1 * col1 + w2 * col2 + w3 * col3

            # Jeśli znaki wyników są takie same to punkt P należy do trójkąta
            if sign(p1) == sign(p2) and sign(p2) == sign(p3) and sign(p1) == sign(p3):
                draw_point(image, x, y, Cp)


def zad4():
    #
    # Rysowanie
    #
    draw_point(image, 70, 5)
    draw_line_zad4(image, 4, 10, 50, 18)
    draw_triangle_zad4(image, (15, 30), (50, 50), (60, 20))
    #
    # Wyświetlenie
    #
    pyplot.imsave("wyniki/zad4.png", image)
    pyplot.imshow(image)
    pyplot.show()


scale = 2
small_image = numpy.zeros((height, width, 3), dtype=numpy.uint8)
large_image = numpy.zeros((height * scale, width * scale, 3), dtype=numpy.uint8)


def ssaa(large_image, small_image, scale=2):
    # Zmniejszanie obrazu przez uśrednianie scale^2 pikseli -> 1 piksel
    for y in range(height):
        for x in range(width):
            # Wycięcie bloku o rozmiarze scale x scale
            block = large_image[y * scale:(y + 1) * scale, x * scale:(x + 1) * scale]
            # Uśrednienie koloru w bloku scale x scale
            avg_color = numpy.sum(block, axis=(0, 1)) / (scale * scale)
            small_image[y, x] = avg_color.astype(numpy.uint8)


def zad5():
    #
    # Rysowanie
    #
    draw_triangle_zad4(large_image, (15 * scale, 30 * scale), (50 * scale, 50 * scale), (60 * scale, 20 * scale))
    ssaa(large_image, small_image, scale)

    #
    # Wyświetlenie
    #
    pyplot.imsave("wyniki/zad5-original.png", large_image)
    pyplot.imshow(large_image)
    pyplot.title("Obraz roboczy w wyższej rozdzielczości")
    pyplot.show()
    pyplot.imsave("wyniki/zad5-downscaled.png", small_image)
    pyplot.imshow(small_image)
    pyplot.title("Wygładzone krawędzie w obrazie SSAA")
    pyplot.show()


def main():
    print("Wybierz zadanie:")
    print("1. Dithering (algorytm Floyda–Steinberga) w skali szarości")
    print("2. Dithering (algorytm Floyda–Steinberga) w kolorze")
    print("3. Rysowanie jednokolorowej linii i trójkąta")
    print("4. Rysowanie wielokolorowej linii i trójkąta")
    print("5. Wygładzanie krawędzi")
    print("Q. Wyjście")
    print("")

    while True:
        choice = input('Podaj polecenie: ')
        match choice:
            case "1":
                print("Proszę czekać...")
                zad1()
            case "2":
                print("Proszę czekać...")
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