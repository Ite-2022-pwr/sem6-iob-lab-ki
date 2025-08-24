import cv2
from matplotlib import pyplot
import numpy as np
from scipy.fftpack import dct
from scipy.fftpack import idct
import struct
import zlib


def zad1():
    #
    # PPM file header
    #
    ppm_ascii_header = 'P3 2 2 255 '
    ppm_binary_header = 'P6 2 2 255 '

    #
    # Image data
    #
    image = np.array([[0, 255, 0,  255, 0, 0,  0, 0, 255,  255, 255, 0]], dtype=np.uint8)

    #
    # Save the PPM image as an ASCII file
    #
    with open('lab4-ascii.ppm', 'w') as fh:
        fh.write(ppm_ascii_header)
        image.tofile(fh, sep=' ')
        fh.write('\n')

    #
    # Save the PPM image as a binary file
    #
    with open('lab4-binary.ppm', 'wb') as fh:
        fh.write(bytearray(ppm_binary_header, 'ascii'))
        image.tofile(fh)

    #
    # Display image
    #
    image_from_file = cv2.imread('lab4-ascii.ppm')
    pyplot.imshow(cv2.cvtColor(image_from_file, cv2.COLOR_BGR2RGB))
    pyplot.show()

    #
    # Display image
    #
    image_from_file = cv2.imread('lab4-binary.ppm')
    pyplot.imshow(cv2.cvtColor(image_from_file, cv2.COLOR_BGR2RGB))
    pyplot.show()


amount = 32
rainbow_width = 7 * amount # = 224
rainbow_height = 32


def zad2(show=True):
    ppm_ascii_header = f"P3 {rainbow_width} {rainbow_height} 255 "

    image = np.linspace([0, 0, 0], [0, 0, 255], amount, dtype=np.uint8, endpoint=False) # czarny -> niebieski
    image = np.concatenate(
        (image, np.linspace([0, 0, 255], [0, 255, 255], amount, dtype=np.uint8, endpoint=False))) # niebieski -> cyjan
    image = np.concatenate(
        (image, np.linspace([0, 255, 255], [0, 255, 0], amount, dtype=np.uint8, endpoint=False))) # cyjan -> zielony
    image = np.concatenate(
        (image, np.linspace([0, 255, 0], [255, 255, 0], amount, dtype=np.uint8, endpoint=False))) # zielony -> żółty
    image = np.concatenate(
        (image, np.linspace([255, 255, 0], [255, 0, 0], amount, dtype=np.uint8, endpoint=False))) # żółty -> czerwony
    image = np.concatenate(
        (image, np.linspace([255, 0, 0], [255, 0, 255], amount, dtype=np.uint8, endpoint=False))) # czerwony -> purpura
    image = np.concatenate(
        (image, np.linspace([255, 0, 255], [255, 255, 255], amount, dtype=np.uint8))) # purpura -> biały

    if not show:
        return image

    with open('lab4-rainbow.ppm', 'w') as fh:
        fh.write(ppm_ascii_header)
        for i in range(rainbow_height):
            image.tofile(fh, sep=' ')
            fh.write('\n')

    #
    # Display image
    #
    image_from_file = cv2.imread('lab4-rainbow.ppm')
    pyplot.imshow(cv2.cvtColor(image_from_file, cv2.COLOR_BGR2RGB))
    pyplot.show()


def zad3(show=True):
    #
    # Image data
    #
    image = zad2(show=False)

    #
    # Construct signature
    #
    png_file_signature = b'\x89PNG\x0D\x0A\x1A\x0A'

    #
    # Construct header
    #
    header_id = b'IHDR'

    header_content = struct.pack("!IIBBBBB",
                             rainbow_width, rainbow_height, # szerokość i wysokość - po 4B
                             8,     # głębia - 1B
                             2,     # model kolorów - 1B
                             0,     # kompresja - 1B
                             0,     # filtr - 1B
                             0)     # interlace - 1B
    header_size = struct.pack('!I', len(header_content))
    header_crc = struct.pack('!I', zlib.crc32(header_id + header_content))
    png_file_header = header_size + header_id + header_content + header_crc

    #
    # Construct data
    #
    data_id = b'IDAT'
    data_content = zlib.compress(b''.join([b'\x00' + bytes(image) for _ in range(rainbow_height)]))
    data_size = struct.pack('!I', len(data_content))
    data_crc = struct.pack('!I', zlib.crc32(data_id + data_content))
    png_file_data = data_size + data_id + data_content + data_crc

    #
    # Consruct end
    #
    end_id = b'IEND'
    end_content = b''
    end_size = struct.pack('!I', len(end_content))
    end_crc = struct.pack('!I', zlib.crc32(end_id + end_content))
    png_file_end = end_size + end_id + end_content + end_crc

    #
    # Save the PNG image as a binary file
    #
    with open('lab4.png', 'wb') as fh:
        fh.write(png_file_signature)
        fh.write(png_file_header)
        fh.write(png_file_data)
        fh.write(png_file_end)

    #
    # Display image
    #
    image_from_file = cv2.imread('lab4.png')
    if not show:
        return image_from_file

    pyplot.imshow(cv2.cvtColor(image_from_file, cv2.COLOR_BGR2RGB))
    pyplot.show()


# Funkcje pomcnicze do zad 4 i 5:
#
# 2d Discrete Cosinus Transform
#
def dct2(array):
    return dct(dct(array, axis=0, norm='ortho'), axis=1, norm='ortho')


def idct2(array):
    return idct(idct(array, axis=0, norm='ortho'), axis=1, norm='ortho')


#
# Calculate quantisation matrices
#
# Based on: https://www.hdm-stuttgart.de/~maucher/Python/MMCodecs/html/jpegUpToQuant.html
#           #step-3-and-4-discrete-cosinus-transform-and-quantisation
#
_QY = np.array([[16, 11, 10, 16, 24, 40, 51, 61],
                [12, 12, 14, 19, 26, 48, 60, 55],
                [14, 13, 16, 24, 40, 57, 69, 56],
                [14, 17, 22, 29, 51, 87, 80, 62],
                [18, 22, 37, 56, 68, 109, 103, 77],
                [24, 35, 55, 64, 81, 104, 113, 92],
                [49, 64, 78, 87, 103, 121, 120, 101],
                [72, 92, 95, 98, 112, 100, 103, 99]])

_QC = np.array([[17, 18, 24, 47, 99, 99, 99, 99],
                [18, 21, 26, 66, 99, 99, 99, 99],
                [24, 26, 56, 99, 99, 99, 99, 99],
                [47, 66, 99, 99, 99, 99, 99, 99],
                [99, 99, 99, 99, 99, 99, 99, 99],
                [99, 99, 99, 99, 99, 99, 99, 99],
                [99, 99, 99, 99, 99, 99, 99, 99],
                [99, 99, 99, 99, 99, 99, 99, 99]])


def _scale(QF):
    if QF < 50 and QF >= 1:
        scale = np.floor(5000 / QF)
    elif QF < 100:
        scale = 200 - 2 * QF
    else:
        raise ValueError('Quality Factor must be in the range [1..99]')

    scale = scale / 100.0
    return scale


def QY(QF=85):
    return _QY * _scale(QF)


def QC(QF=85):
    return _QC * _scale(QF)


# Więcej funkcji pomocniczych

# Step 3
def produce_8x8_blocks(channel):
    height, width = channel.shape
    blocks = [channel[i:i + 8, j:j + 8] for i in range(0, height, 8) for j in range(0, width, 8)]
    return blocks


# Step 7
def zigzag(block):
    index = x = y = 0 # Początek w pukncie (0, 0)
    result = np.zeros(64, dtype=np.uint8)

    while index < 64 :
        # W lewo i w dół
        while x > -1 and y < 8:
            result[index] = block[x, y]
            x -= 1
            y += 1
            index += 1
        x += 1
        if y == 8: # Ostatni wiersz -> krok w prawo zamiast w dół
            y -= 1
            x += 1

        # W prawo i w górę
        while y > -1 and x < 8:
            result[index] = block[x, y]
            x += 1
            y -= 1
            index += 1
        y += 1
        if x == 8: # Ostatnia kolumna -> krok w dół zamiast w prawo
            x -= 1
            y += 1
    return result


# Step 3'
def combine_blocks(blocks, height, width):
    image = np.zeros((height, width), dtype=np.uint8)
    index = 0
    for i in range(0, height, 8):
        for j in range(0, width, 8):
            image[i:i+8, j:j+8] = blocks[index]
            index += 1
    return image


# Step 2'
def upsample(channel, sample_rate):
    height, width = channel.shape[:2]
    return cv2.resize(channel, (width * sample_rate, height * sample_rate), interpolation=cv2.INTER_CUBIC)


def zad4(sample_rate=2):
    #
    # 0. Image data
    #
    image_data = zad3(show=False)

    #
    # 1. Convert RGB to YCbCr
    #
    ycbcr = cv2.cvtColor(image_data, cv2.COLOR_BGR2YCrCb)

    #
    # 2. Downsampling on Cb and Cr channels
    #
    y  = ycbcr[:, :, 0]
    cb = ycbcr[:, :, 1][::sample_rate, ::sample_rate]
    cr = ycbcr[:, :, 2][::sample_rate, ::sample_rate]

    #
    # 3. Produce 8x8 blocks
    #
    y_blocks  = produce_8x8_blocks(y)
    cb_blocks = produce_8x8_blocks(cb)
    cr_blocks = produce_8x8_blocks(cr)

    #
    # 4. Calculate DCT on each block
    #
    # TODO: implement (zad. 5)

    #
    # 5. Divide each block by quantisation matrix
    #
    # TODO: implement (zad. 5)

    #
    # 6. Round values in each block to integers
    #
    # TODO: implement (zad. 5)

    #
    # 7. Zig Zag
    #
    y_zigzag  = [zigzag(block) for block in y_blocks]
    cb_zigzag = [zigzag(block) for block in cb_blocks]
    cr_zigzag = [zigzag(block) for block in cr_blocks]

    #
    # 8. Flatten, concatenate, compress and calculate the size -- how many bytes?
    #
    flattened = np.concatenate([block.flatten() for block in y_zigzag + cb_zigzag + cr_zigzag])
    compressed = zlib.compress(flattened.tobytes())
    print(f'Skompresowany rozmiar: {len(compressed)} bajty')
    # Obserwacje:
    # Bez próbkowania    = 2078 bajty
    # Co drugi element   = 1392 bajty
    # Co czwarty element = 1057 bajty

    #
    # 7'. Undo Zig Zag
    #
    # We can skip it in this exercise! We did Zig Zag only for analysis in step 8.
    # You can continue with result from step 6. instead of implementing undo here.
    #

    #
    # 6'. Nothing to do here   ¯\_(ツ)_/¯
    #
    # No conversion is really needed here, just proceed to the next step.
    #

    #
    # 5'. Reverse division by quantisation matrix -- multiply
    #
    # TODO: implement (zad. 5)

    #
    # 4'. Reverse DCT
    #
    # TODO: implement (zad. 5)

    #
    # 3'. Combine 8x8 blocks to original image
    #
    height, width = ycbcr.shape[:2]
    reconstructed_y  = combine_blocks(y_blocks,  height, width)
    reconstructed_cb = combine_blocks(cb_blocks, height // sample_rate, width // sample_rate)
    reconstructed_cr = combine_blocks(cr_blocks, height // sample_rate, width // sample_rate)

    #
    # 2'. Upsampling on Cb and Cr channels
    #
    upsampled_cb = upsample(reconstructed_cb, sample_rate)
    upsampled_cr = upsample(reconstructed_cr, sample_rate)

    #
    # 1'. Convert YCbCr to RGB
    #
    reconstructed_ycbcr = cv2.merge((reconstructed_y, upsampled_cb, upsampled_cr))
    reconstructed_rgb = cv2.cvtColor(reconstructed_ycbcr, cv2.COLOR_YCrCb2RGB)

    #
    # 0'. Save the decoded image -- as PPM or PNG
    #
    cv2.imwrite('lab4-po-kompresji-i-dekompresji-jpeg.png', cv2.cvtColor(reconstructed_rgb, cv2.COLOR_RGB2BGR))

    #
    # Display image
    #
    image_from_file = cv2.imread('lab4-po-kompresji-i-dekompresji-jpeg.png')
    pyplot.imshow(cv2.cvtColor(image_from_file, cv2.COLOR_BGR2RGB))
    pyplot.show()


def main():
    print("Wybierz zadanie:")
    print("1. Format PPM")
    print("2. Przestrzeń barw RGB")
    print("3. Tworzenie pliku PNG")
    print("4. Część algorytmu JPEG")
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
                while True:
                    sample_rate = input('Podaj częstotliwość próbkowania (1, 2, 4): ')
                    if sample_rate != "1" and sample_rate != "2" and sample_rate != "4":
                        print('Niepoprawny wybór!')
                        continue
                    zad4(int(sample_rate))
                    break
            case "Q" | "q":
                break
            case _:
                print("Niepoprawny wybór!")

    # Test zigzag
    # matrix = np.arange(64).reshape(8, 8)
    # print("8x8 matrix:")
    # print(matrix)
    #
    # zig = zigzag(matrix)
    # print("Zigzag matrix:")
    # print(zig)


if __name__ == '__main__':
    main()