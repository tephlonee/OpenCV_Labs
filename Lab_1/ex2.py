import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('logo.jpg')

if img is None:
    raise ValueError('Image not found. Place logo.jpg in the directory of the script')

plt.imshow(cv2.cvtColor(img , cv2.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')
plt.show()


print('Image shape: ' , img.shape)
print('Data type' , img.dtype)
print('Min/Max values: ', img.min() , img.max())

roi = img[50:150 , 100:200]
plt.imshow(cv2.cvtColor(roi , cv2.COLOR_BGR2RGB))
plt.title('ROI')
plt.axis('off')
plt.show()

print(img[50:150 , 50: 150].shape)
img[50:150 , 50: 150] = [0 , 0 , 255]

plt.imshow(cv2.cvtColor(img , cv2.COLOR_BGR2RGB))
plt.title('Modified Image')
plt.axis('off')
plt.show()

cv2.imwrite('modifield_output.jpg' , img)
print('Saved: modifield_output.jpg')