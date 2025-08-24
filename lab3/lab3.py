import cv2
from matplotlib import pyplot
import numpy as np
from scipy.fftpack import dct
from scipy.fftpack import idct
import struct
import zlib

#
# Lab2 - zad5
#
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


# Step 4
def apply_dct(blocks):
    return [dct2(block) for block in blocks]


# Step 5
def quantize(blocks, q_matrix):
    return [np.round(block / q_matrix).astype(np.int32) for block in blocks]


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


# Step 5'
def dequantize(blocks, q_matrix):
    return [block * q_matrix for block in blocks]


# Step 4'
def apply_idct(blocks):
    return [idct2(block) for block in blocks]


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


def jpeg(qf, sample_rate=2):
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
    dct_y  = apply_dct(y_blocks)
    dct_cb = apply_dct(cb_blocks)
    dct_cr = apply_dct(cr_blocks)

    #
    # 5. Divide each block by quantisation matrix
    #
    qy = QY(qf)
    qc = QC(qf)
    #print("QY:")
    #print(qy)
    #print("QC:")
    #print(qc)

    #print("Y:")
    quant_y  = quantize(dct_y,  qy)
    #print(quant_y)
    #print("CB:")
    quant_cb = quantize(dct_cb, qc)
    #print(quant_cb)
    #print("CR:")
    quant_cr = quantize(dct_cr, qc)
    #print(quant_cr)

    #
    # 6. Round values in each block to integers
    #
    # W kroku wyżej

    #
    # 7. Zig Zag
    #
    y_zigzag  = [zigzag(block) for block in quant_y]
    cb_zigzag = [zigzag(block) for block in quant_cb]
    cr_zigzag = [zigzag(block) for block in quant_cr]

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
    dequant_y = dequantize(quant_y, qy)
    dequant_cb = dequantize(quant_cb, qc)
    dequant_cr = dequantize(quant_cr, qc)

    #
    # 4'. Reverse DCT
    #
    idct_y = apply_idct(dequant_y)
    idct_cb = apply_idct(dequant_cb)
    idct_cr = apply_idct(dequant_cr)

    #
    # 3'. Combine 8x8 blocks to original image
    #
    height, width = ycbcr.shape[:2]
    reconstructed_y  = combine_blocks(idct_y,  height, width)
    reconstructed_cb = combine_blocks(idct_cb, height // sample_rate, width // sample_rate)
    reconstructed_cr = combine_blocks(idct_cr, height // sample_rate, width // sample_rate)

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
    cv2.imwrite(f'qf/{qf}.png', cv2.cvtColor(reconstructed_rgb, cv2.COLOR_RGB2BGR))

    #
    # Display image
    #
    image_from_file = cv2.imread('lab4-po-kompresji-i-dekompresji-jpeg.png')
    pyplot.imshow(cv2.cvtColor(image_from_file, cv2.COLOR_BGR2RGB))
    pyplot.show()

################################################################################################################
#
# Lab 3
#
"""Function definitions that are used in LSB steganography."""
from matplotlib import pyplot as plt
import numpy as np
import binascii
import cv2 as cv
import math

plt.rcParams["figure.figsize"] = (18, 10)


def encode_as_binary_array(msg):
    """Encode a message as a binary string."""
    msg = msg.encode("utf-8")
    msg = msg.hex()
    msg = [msg[i:i + 2] for i in range(0, len(msg), 2)]
    msg = ["{:08b}".format(int(el, base=16)) for el in msg]
    return "".join(msg)


def decode_from_binary_array(array):
    """Decode a binary string to utf8."""
    array = [array[i:i + 8] for i in range(0, len(array), 8)]
    if len(array[-1]) != 8:
        array[-1] = array[-1] + "0" * (8 - len(array[-1]))
    array = ["{:02x}".format(int(el, 2)) for el in array]
    array = "".join(array)
    result = binascii.unhexlify(array)
    return result.decode("utf-8", errors="replace")


def load_image(path, pad=False):
    """Load an image.

    If pad is set then pad an image to multiple of 8 pixels.
    """
    image = cv.imread(path)
    image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    if pad:
        y_pad = 8 - (image.shape[0] % 8)
        x_pad = 8 - (image.shape[1] % 8)
        image = np.pad(
            image, ((0, y_pad), (0, x_pad), (0, 0)), mode='constant')
    return image


def save_image(path, image):
    """Save an image."""
    plt.imsave(path, image)


def clamp(n, minn, maxn):
    """Clamp the n value to be in range (minn, maxn)."""
    return max(min(maxn, n), minn)


def hide_message(image, message, nbits=1):
    """Hide a message in an image (LSB).

    nbits: number of least significant bits
    """
    nbits = clamp(nbits, 1, 8)
    shape = image.shape
    image = np.copy(image).flatten()
    if len(message) > len(image) * nbits:
        raise ValueError("Message is to long :(")

    chunks = [message[i:i + nbits] for i in range(0, len(message), nbits)]
    for i, chunk in enumerate(chunks):
        byte = "{:08b}".format(image[i])
        new_byte = byte[:-nbits] + chunk
        image[i] = int(new_byte, 2)

    return image.reshape(shape)


def reveal_message(image, nbits=1, length=0):
    """Reveal the hidden message.

    nbits: number of least significant bits
    length: length of the message in bits.
    """
    nbits = clamp(nbits, 1, 8)
    shape = image.shape
    image = np.copy(image).flatten()
    length_in_pixels = math.ceil(length / nbits)
    if len(image) < length_in_pixels or length_in_pixels <= 0:
        length_in_pixels = len(image)

    message = ""
    i = 0
    while i < length_in_pixels:
        byte = "{:08b}".format(image[i])
        message += byte[-nbits:]
        i += 1

    mod = length % -nbits
    if mod != 0:
        message = message[:mod]
    return message


def test():
    message = "Moja tajna wiadomość"
    binary = encode_as_binary_array(message)
    print("Binary:", binary)
    message = decode_from_binary_array(binary)
    print("Retrieved message:", message)

    original_image = load_image("images/rembrandt.png")  # Wczytanie obrazka
    # Mnożenie stringów działa jak zwielokratnianie
    message = "Czasie największej rozkoszy w życiu mego narodu - od otwarcia sklepów do ich zamknięcia!" * 1
    n = 1  # liczba najmłodszych bitów używanych do ukrycia wiadomości

    message = encode_as_binary_array(message)  # Zakodowanie wiadomości jako ciąg 0 i 1
    image_with_message = hide_message(original_image, message, n)  # Ukrycie wiadomości w obrazku

    save_image("images/image_with_message.png", image_with_message)  # Zapisanie obrazka w formacie PNG
    save_image("images/image_with_message.jpg", image_with_message)  # Zapisanie obrazka w formacie JPG

    image_with_message_png = load_image("images/image_with_message.png")  # Wczytanie obrazka PNG
    image_with_message_jpg = load_image("images/image_with_message.jpg")  # Wczytanie obrazka JPG

    secret_message_png = decode_from_binary_array(
        reveal_message(image_with_message_png, nbits=n, length=len(message)))  # Odczytanie ukrytej wiadomości z PNG
    secret_message_jpg = decode_from_binary_array(
        reveal_message(image_with_message_jpg, nbits=n, length=len(message)))  # Odczytanie ukrytej wiadomości z JPG

    print(secret_message_png)
    print(secret_message_jpg)

    # Wyświetlenie obrazków
    f, ar = plt.subplots(2, 2)
    ar[0, 0].imshow(original_image)
    ar[0, 0].set_title("Original image")
    ar[0, 1].imshow(image_with_message)
    ar[0, 1].set_title("Image with message")
    ar[1, 0].imshow(image_with_message_png)
    ar[1, 0].set_title("PNG image")
    ar[1, 1].imshow(image_with_message_jpg)
    ar[1, 1].set_title("JPG image")
    pyplot.show()


def hide_image(image, secret_image_path, nbits=1):
    with open(secret_image_path, "rb") as file:
        secret_img = file.read()

    secret_img = secret_img.hex()
    secret_img = [secret_img[i:i + 2] for i in range(0, len(secret_img), 2)]
    secret_img = ["{:08b}".format(int(el, base=16)) for el in secret_img]
    secret_img = "".join(secret_img)
    return hide_message(image, secret_img, nbits), len(secret_img)


def testHideImage():
    imageeee = load_image("images/rembrandt.png")
    image_with_secret, length_of_secret = hide_image(imageeee, "images/spanish.jpg", 1)
    plt.imshow(image_with_secret)
    plt.show()


"""Function definitions that are used in JPEG LSB steganography."""
from scipy.fftpack import dct
from scipy.fftpack import idct
from PIL import Image

# Quantization matrix
QY_3 = np.array([[16, 11, 10, 16, 24, 40, 51, 61],
               [12, 12, 14, 19, 26, 48, 60, 55],
               [14, 13, 16, 24, 40, 57, 69, 56],
               [14, 17, 22, 29, 51, 87, 80, 62],
               [18, 22, 37, 56, 68, 109, 103, 77],
               [24, 35, 55, 64, 81, 104, 113, 92],
               [49, 64, 78, 87, 103, 121, 120, 101],
               [72, 92, 95, 98, 112, 100, 103, 99]], dtype=np.float64)
QY_3 = np.ceil(QY_3 / 2)


def split_channel_to_blocks(channel):
    """Splits channel into blocks 8x8"""
    blocks = []
    for i in range(0, channel.shape[0], 8):
        for j in range(0, channel.shape[1], 8):
            blocks.append(channel[i:i + 8, j:j + 8])
    return blocks


def merge_blocks_to_channel(blocks, width):
    """Merge 8x8 blocks into """
    step = int(width / 8)
    rows = []
    for i in range(0, len(blocks), step):
        rows.append(np.concatenate(blocks[i:i + step], axis=1))
    channel = np.concatenate(rows, axis=0)
    return channel


def hide_messageV2(blocks, message):
    """Hide a message in blocks."""
    blocks = [b.astype(np.int32) for b in blocks]
    i = 0
    for nb in range(len(blocks)):
        for x, y in [(x, y) for x in range(8) for y in range(8)]:
            value = blocks[nb][x, y]
            if i >= len(message):
                break
            if value == 0 or value == 1:
                continue
            m = message[i]
            i += 1
            v = np.binary_repr(value, width=32)
            new_value = np.int32(int(v[:-1] + m, 2))
            blocks[nb][x, y] = new_value

    if i < len(message):
        print("Could not encode whole message")
    return blocks


def reveal_messageV2(blocks, length=0):
    """Reveal message from blocks.

    length: length of the message in bits
    """
    blocks = [b.astype(np.int32) for b in blocks]
    message = ""
    i = 0
    for block in blocks:
        for x, y in [(x, y) for x in range(8) for y in range(8)]:
            value = block[x, y]
            if value == 0 or value == 1:
                continue
            message += np.binary_repr(value, width=32)[-1]
            i += 1
            if i >= length:
                return message


def y_to_dct_blocks(Y):
    """Convert Y to quantized dct blocks."""
    Y = Y.astype(np.float32)
    blocks = split_channel_to_blocks(Y)
    blocks = [dct2(block) for block in blocks]
    blocks = [np.round(block / QY_3) for block in blocks]
    return blocks


def dct_blocks_to_y(blocks, image_width):
    """Convert quantized dct blocks to Y."""
    blocks = [block * QY_3 for block in blocks]
    blocks = [idct2(block) for block in blocks]
    Y = merge_blocks_to_channel(blocks, image_width).round()
    return Y


def test2():
    message = "Moja tajna wiadomość"
    binary = encode_as_binary_array(message)
    print("Binary:", binary)
    message = decode_from_binary_array(binary)
    print("Retrieved message:", message)

    original_image = load_image("images/rembrandt.png")  # Wczytanie obrazka
    # Mnożenie stringów działa jak zwielokratnianie
    message = "Czasie największej rozkoszy w życiu mego narodu - od otwarcia sklepów do ich zamknięcia!" * 1
    n = 1  # liczba najmłodszych bitów używanych do ukrycia wiadomości

    message = encode_as_binary_array(message)  # Zakodowanie wiadomości jako ciąg 0 i 1
    image_with_message = hide_message(original_image, message, n)  # Ukrycie wiadomości w obrazku

    save_image("images/image_with_message.png", image_with_message)  # Zapisanie obrazka w formacie PNG
    save_image("images/image_with_message.jpg", image_with_message)  # Zapisanie obrazka w formacie JPG

    image_with_message_png = load_image("images/image_with_message.png")  # Wczytanie obrazka PNG
    image_with_message_jpg = load_image("images/image_with_message.jpg")  # Wczytanie obrazka JPG

    secret_message_png = decode_from_binary_array(
        reveal_message(image_with_message_png, nbits=n, length=len(message)))  # Odczytanie ukrytej wiadomości z PNG
    secret_message_jpg = decode_from_binary_array(
        reveal_message(image_with_message_jpg, nbits=n, length=len(message)))  # Odczytanie ukrytej wiadomości z JPG

    print(secret_message_png)
    print(secret_message_jpg)

    # Wyświetlenie obrazków
    f, ar = plt.subplots(2, 2)
    ar[0, 0].imshow(original_image)
    ar[0, 0].set_title("Original image")
    ar[0, 1].imshow(image_with_message)
    ar[0, 1].set_title("Image with message")
    ar[1, 0].imshow(image_with_message_png)
    ar[1, 0].set_title("PNG image")
    ar[1, 1].imshow(image_with_message_jpg)
    ar[1, 1].set_title("JPG image")

    original_image = load_image("images/rembrandt.png", True)
    message = "Ala ma kota"

    # Convert to YCbCr
    image = cv.cvtColor(original_image, cv.COLOR_RGB2YCrCb)

    # Split channels
    Y = image[:, :, 0]
    Cr = image[:, :, 1]
    Cb = image[:, :, 2]

    # Convert Y to quantized dct blocks
    blocks = y_to_dct_blocks(Y)

    # Hide message
    blocks = hide_messageV2(blocks, encode_as_binary_array(message))

    # Check if message is there
    message_from_dct = reveal_messageV2(blocks, len(encode_as_binary_array(message)))
    print("Message from dct: ", decode_from_binary_array(message_from_dct))

    # Retrive Y
    Y = dct_blocks_to_y(blocks, image.shape[1])

    # Merge channels
    image = np.stack([Y, Cr, Cb], axis=2)

    # Convert to RGB
    image = np.clip(image, 0, 255)
    image = image.astype(np.uint8)
    image_with_message = cv.cvtColor(image, cv.COLOR_YCrCb2RGB)

    # Save image as JPEG
    save_image("images/image_with_message2.jpg", image_with_message)

    # Load saved image
    loaded_image_with_message = load_image("images/image_with_message2.jpg", True)

    # Retrive message from loaded image
    loaded_image_with_message = cv.cvtColor(loaded_image_with_message, cv.COLOR_RGB2YCrCb)
    Y = loaded_image_with_message[:, :, 0]
    Cr = loaded_image_with_message[:, :, 1]
    Cb = loaded_image_with_message[:, :, 2]
    blocks = y_to_dct_blocks(Y)
    message_from_dct = reveal_messageV2(blocks, len(encode_as_binary_array(message)))
    print("Message from JPEG file: ", decode_from_binary_array(message_from_dct))

    # Show all images
    f, ar = plt.subplots(3, dpi=150)
    f.tight_layout()
    ar[0].imshow(original_image)
    ar[0].set_title("Original image")
    ar[1].imshow(image_with_message)
    ar[1].set_title("Image with message")
    ar[2].imshow(image_with_message_png)
    ar[2].set_title("Image with message loaded from JPEG")


#
# Lab3 - zad1
#
def zad11():
    original_image = load_image("images/rembrandt.png")

    message = "Dowolna wiadomosc"
    nbits = 1  # Liczba najmłodszych bitów, które są używane do ukrycia wiadomości

    message = encode_as_binary_array(message)  # Zakodowanie wiadomości jako ciąg binarny
    image_with_message = hide_message(original_image, message, nbits)  # Ukrycie wiadomości w obrazku

    save_image("zad1.png", image_with_message)  # Zapisanie obrazka jako PNG
    image_with_message_png = load_image("zad1.png")  # Wczytanie obrazka PNG

    secret_message_png = decode_from_binary_array(
        reveal_message(image_with_message_png, nbits=nbits, length=len(message)))  # Zdekodowanie ukrytej wiadomości z obrazka

    print(secret_message_png)
    plt.imshow(image_with_message_png)
    plt.show()


#
# Lab3 - zad2
#
def zad22():
    original_image = load_image("images/rembrandt.png")
    height, width, _ = original_image.shape

    message = "To jest kolejny test" * int(0.75 * height * width / 45)
    message_bin = encode_as_binary_array(message) # Zakodowanie wiadomości jako ciąg binarny

    nbits = 8
    # Dodawanie wiadomości do obrazów przy zwiększaniu błędu
    images_with_message = [hide_message(original_image, message_bin, nbits=i) for i in range(1, nbits + 1)]

    # Wyświetlanie obrazów
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle('Obrazy z ukrytą wiadomością dla różnych wartości nbits')

    for i, ax in enumerate(axes.flat):
        ax.imshow(images_with_message[i])
        save_image(f'zad2-nbits{i + 1}.png', images_with_message[i])
        ax.set_title(f'nbits = {i + 1}')
        ax.axis('off')
    plt.show()

    # Błąd MSE dla obrazka
    nchannels = 3 # bo RGB ma 3 kanały
    maxMSE = 255 ** 2 # W przypadku kiedy jeden obrazek ma każdą wartość na 0, a drugi na 255 to (0 - 255) ^ 2
    # Obliczenie MSE w procentach
    mse = [((1 / (height * width * nchannels)) * np.sum((original_image - images_with_message[i]) ** 2)) * 100 / maxMSE for i in range(nbits)]
    print("MSE: ", mse)

    # Wykres MSE
    x_axis = np.arange(1, nbits + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(x_axis, mse, marker='o')
    plt.title('MSE w zależności od liczby nbits')
    plt.xlabel('nbits')
    plt.ylabel('MSE [%]')
    plt.xticks(x_axis)
    plt.show()


#
# Lab3 - zad3
#
def hide_message3(image, message, nbits=1, spos=0):
    """Hide a message in an image (LSB).

    nbits: number of least significant bits
    """

    nbits = clamp(nbits, 1, 8)
    shape = image.shape
    image = np.copy(image).flatten()
    # Do punktu spos nie ma zmian - 1. część obrazu
    image_start = image[:spos]
    # Napis będzie dodany po spos - 2. część obrazu
    image = image[spos:]

    if len(message) > len(image) * nbits + spos:
        raise ValueError("Message is to long :(")

    chunks = [message[i:i + nbits] for i in range(0, len(message), nbits)]
    for i, chunk in enumerate(chunks):
        byte = "{:08b}".format(image[i])
        new_byte = byte[:-nbits] + chunk
        image[i] = int(new_byte, 2)

    # Łączenie obrazów
    image = np.concatenate((image_start, image), axis=None)
    return image.reshape(shape)


def reveal_message3(image, nbits=1, length=0, spos=0):
    """Reveal the hidden message.

    nbits: number of least significant bits
    length: length of the message in bits.
    """

    nbits = clamp(nbits, 1, 8)
    shape = image.shape
    image = np.copy(image).flatten()[spos:] # Odcięcie początku obrazu
    length_in_pixels = math.ceil(length / nbits)
    if len(image) < length_in_pixels or length_in_pixels <= 0:
        length_in_pixels = len(image)

    message = ""
    i = 0
    while i < length_in_pixels:
        byte = "{:08b}".format(image[i])
        message += byte[-nbits:]
        i += 1

    mod = length % -nbits
    if mod != 0:
        message = message[:mod]
    return message


def zad33():
    # Test napisanych funkcji
    original_image = load_image("images/spanish.png")

    message = "Test nowych funkcji"
    nbits = 1  # Liczba najmłodszych bitów, które są używane do ukrycia wiadomości
    startPosition = 2

    message = encode_as_binary_array(message)  # Zakodowanie wiadomości jako ciąg binarny
    image_with_message = hide_message3(original_image, message, nbits=nbits, spos=startPosition)  # Ukrycie wiadomości w obrazku

    save_image("zad3.png", image_with_message)  # Zapisanie obrazka jako PNG
    image_with_message_png = load_image("zad3.png")  # Wczytanie obrazka PNG

    secret_message_png = decode_from_binary_array(
        reveal_message3(image_with_message_png, nbits=nbits, length=len(message), spos=startPosition))  # Zdekodowanie ukrytej wiadomości z obrazka

    print(secret_message_png)
    plt.imshow(image_with_message)
    plt.show()


#
# Lab3 - zad4
#
def reveal_image(image, length, nbits=1):
    # Pobranie obrazu jako napis z obrazu (ciąg binarny)
    message = reveal_message(image, length=length, nbits=nbits)
    # Podzielenie ciągu bitów na bajty (grupowanie po 8 bitów)
    message = [message[i:i + 8] for i in range(0, len(message), 8)]
    # Konwersja 8 bitów na liczbę całkowitą, np. "01000001" na 65 ('A' w kodzie ASCII)
    message = [int(element, 2) for element in message]
    # Zamiana listy liczb na obiekt typu bytes (ciąg bajtów):
    message = bytes(message)
    # Zapis bajtów do pliku
    with open("zad4.jpg", "wb") as file:
        file.write(message)
    return load_image("zad4.jpg")


def zad44():
    # Test napisanych funkcji
    original_image = load_image("images/rembrandt.png")
    nbits = 4
    image_secret, length_secret = hide_image(original_image, 'images/spanish.jpg', nbits)
    image = reveal_image(image_secret, length_secret, nbits)
    plt.imshow(image)
    plt.show()


#
# Lab3 - zad5
#
def reveal_message5(image, nbits=1, ):
    """Reveal the hidden message.

    nbits: number of least significant bits
    length: length of the message in bits.
    """

    nbits = clamp(nbits, 1, 8)
    shape = image.shape
    image = np.copy(image).flatten()

    # End Of Image marker = FFD9
    jpg_eoi = bin(255)[2:].zfill(8) + bin(217)[2:].zfill(8)
    message = ""
    i = 0
    while i < len(image):
        byte = "{:08b}".format(image[i])
        message += byte[-nbits:]
        # Sprawdzenie czy znaleziono stopke jpg'a
        if message.endswith(jpg_eoi):
            break
        i += 1

    mod = i % -nbits
    if mod != 0:
        message = message[:mod]
    return message


def reveal_image5(image, nbits=1):
    # Pobranie obrazu jako napis z obrazu (ciąg binarny)
    message = reveal_message5(image, nbits=nbits)
    # Podzielenie ciągu bitów na bajty (grupowanie po 8 bitów)
    message = [message[i:i + 8] for i in range(0, len(message), 8)]
    # Konwersja 8 bitów na liczbę całkowitą, np. "01000001" na 65 ('A' w kodzie ASCII)
    message = [int(element, 2) for element in message]
    # Zamiana listy liczb na obiekt typu bytes (ciąg bajtów):
    message = bytes(message)
    # Zapis bajtów do pliku
    with open("zad5.jpg", "wb") as file:
        file.write(message)
    return load_image("zad5.jpg")


def zad55():
    # Test napisanych funkcji
    original_image = load_image("images/rembrandt.png")
    nbits = 1
    image_secret, lenght_secret = hide_image(original_image, 'images/spanish.jpg', nbits)
    image = reveal_image5(image_secret, nbits)
    plt.imshow(image)
    plt.show()


def main():
    print("Wybierz zadanie:")
    print("0. Pełny algorytm JPEG")
    print("1. Ukryta wiadomość w obrazku")
    print("2. Ukryta wiadomość w obrazku - różne nbits")
    print("3. Dodanie pozycji początkowej w reveal- i hide_message")
    print("4. Ukryty obrazek w obrazku")
    print("5. Ukryty obrazek w obrazku - szukanie stopki")
    print("Q. Wyjście")
    print("")

    while True:
        choice = input('Podaj polecenie: ')
        match choice:
            case "0":
                while True:
                    qf = input('Podaj czynnik QF: ')
                    jpeg(int(qf))
                    break
            case "1":
                zad11()
                #test()
            case "2":
                zad22()
                #test2()
            case "3":
                zad33()
            case "4":
                zad44()
            case "5":
                zad55()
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