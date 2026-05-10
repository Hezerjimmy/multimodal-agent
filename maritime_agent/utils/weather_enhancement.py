import cv2
import numpy as np


class WeatherEnhancement:

    def dehaze(self, image):

        img_yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)

        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])

        result = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

        return result

    def low_light_enhancement(self, image):

        gamma = 1.5

        table = np.array([
            ((i / 255.0) ** (1.0 / gamma)) * 255
            for i in np.arange(0, 256)
        ]).astype('uint8')

        return cv2.LUT(image, table)
