import cv2
import numpy as np
import matplotlib.pyplot as plt

img = np.linspace(0 , 255 , 256 , dtype = np.uint8)
img = np.tile(img , (256 , 1))

cv2.imshow('OpenCV Test Window', img)
cv2.waitKey(10000)
cv2.destroyAllWindows()

plt.imshow(img , cmap = 'gray')
plt.title('Matplotlib Display Test')
plt.show()

print('Environment test completed successfully')


