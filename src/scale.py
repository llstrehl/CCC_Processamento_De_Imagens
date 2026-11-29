"""Escala: detecta a moeda de referência e converte pixels em milímetros.

A moeda aparece na foto ao lado dos grãos. Como o diâmetro real dela é
conhecido, o raio medido em pixels dá a razão pixels/mm da foto inteira.
"""

import cv2
import numpy as np

from . import config


def detect_coin(image, min_radius=config.COIN_MIN_RADIUS,
                max_radius=config.COIN_MAX_RADIUS):
    """Procura a moeda na imagem e devolve ``(x, y, raio)`` em pixels.

    Devolve ``None`` quando nenhum círculo é encontrado. Entre os círculos
    detectados, assume que a moeda é o de maior raio — ela é bem maior que
    qualquer grão.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    rows = gray.shape[0]

    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1, minDist=rows / 8,
        param1=config.COIN_PARAM1, param2=config.COIN_PARAM2,
        minRadius=min_radius, maxRadius=max_radius,
    )

    if circles is None:
        return None

    x, y, r = max(circles[0], key=lambda c: c[2])
    return float(x), float(y), float(r)


def circularity(contour):
    """Quanto o contorno preenche o menor círculo que cabe em volta dele.

    Vale 1 no círculo perfeito e cai conforme a forma se alonga. Prefiro esta
    medida à clássica ``4·pi·área / perímetro²`` porque o contorno que sai do
    Watershed é serrilhado, e serrilha infla o perímetro: pela fórmula clássica
    uma moeda redonda chega a medir 0,85, no mesmo patamar de um grão oval, e
    as duas coisas deixam de se distinguir.
    """
    (_, _), raio = cv2.minEnclosingCircle(contour)
    if raio <= 0:
        return 0.0
    return float(cv2.contourArea(contour) / (np.pi * raio * raio))


def find_coin(contours, min_ratio=config.COIN_MIN_AREA_RATIO,
              min_circularity=config.COIN_MIN_CIRCULARITY):
    """Acha a moeda entre os objetos já segmentados.

    Devolve ``(índice, (x, y, raio))`` ou ``None``.

    A moeda é procurada entre os contornos reais da foto, e não por detecção
    de círculos na imagem crua. Procurar círculos na imagem crua achava borrão
    de luz e sombra no papel: numa foto sem moeda nenhuma o detector elegia uma
    mancha clara do tamanho de meia imagem, e os grãos debaixo dela sumiam da
    contagem sem ninguém perceber.

    Para ser moeda o objeto precisa das duas coisas ao mesmo tempo: ser bem
    maior que o grão típico do lote e ser redondo de verdade.
    """
    if len(contours) < 2:
        return None

    areas = np.array([cv2.contourArea(c) for c in contours], dtype=np.float64)
    mediana = float(np.median(areas))
    if mediana <= 0:
        return None

    candidatos = [
        indice for indice, contorno in enumerate(contours)
        if areas[indice] >= min_ratio * mediana
        and circularity(contorno) >= min_circularity
    ]
    if not candidatos:
        return None

    indice = max(candidatos, key=lambda i: areas[i])
    momentos = cv2.moments(contours[indice])
    if momentos["m00"] == 0:
        return None

    centro_x = momentos["m10"] / momentos["m00"]
    centro_y = momentos["m01"] / momentos["m00"]
    raio = float(np.sqrt(areas[indice] / np.pi))
    return indice, (centro_x, centro_y, raio)


def validate_coin(coin, contours, min_ratio=2.0):
    """Confere se o círculo detectado é mesmo a moeda, e não um grão.

    A moeda precisa ter área pelo menos ``min_ratio`` vezes maior que a área
    mediana dos grãos. Sem essa checagem, uma foto sem moeda faria o maior
    grão virar referência de escala e toda medida em mm sairia errada.
    """
    if coin is None or not contours:
        return False

    _, _, r = coin
    coin_area = np.pi * r * r
    median_area = float(np.median([cv2.contourArea(c) for c in contours]))
    if median_area <= 0:
        return False
    return coin_area >= min_ratio * median_area


def px_per_mm(coin_radius_px, coin_diameter_mm=config.COIN_DIAMETER_MM):
    """Quantos pixels da foto correspondem a 1 mm."""
    if not coin_diameter_mm or coin_diameter_mm <= 0:
        raise ValueError("coin_diameter_mm precisa ser um número maior que zero")
    if coin_radius_px <= 0:
        raise ValueError("coin_radius_px precisa ser maior que zero")
    return (2.0 * coin_radius_px) / coin_diameter_mm


def grain_size_mm(contour, scale):
    """Comprimento do maior eixo do grão, em milímetros."""
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    return max(w, h) / scale


def grain_width_mm(contour, scale):
    """Largura (menor eixo) do grão, em milímetros."""
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    return min(w, h) / scale


if __name__ == "__main__":
    # Teste rápido sem foto real: um círculo preto de 200 px de diâmetro
    # sobre fundo branco deve ser detectado com raio ~100 px.
    img = np.full((400, 600, 3), 255, np.uint8)
    cv2.circle(img, (150, 200), 100, (0, 0, 0), -1)
    print("moeda detectada:", detect_coin(img))

    escala = px_per_mm(100, 27.0)          # 200 px / 27 mm = 7,41 px/mm
    quadrado = np.array([[[400, 175]], [[450, 175]], [[450, 225]], [[400, 225]]])
    print("tamanho do quadrado de 50 px:", round(grain_size_mm(quadrado, escala), 2), "mm")
