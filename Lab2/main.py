import numpy as np


import cv2

img = cv2.imread('img.tif' , cv2.IMREAD_GRAYSCALE)
print('Original Image Array Values:\n')
print('' * 5 , '='*10)
print(img)
cv2.imshow('Original' , img)


"""
# If you have darker background or a picture with possibly both darker background
Using a image inversions could brigthen the picture to show the object. 

"""
inverse_img = cv2.bitwise_not(img)
cv2.imshow('Inverse image' , inverse_img)

"""
Since the log is the value that raises a number to a certain base. Then
log transformation is used for brightening the lower intensity values. 

Because the log value of a range is small than the real value. 
For example the range 4-256 has a log value range of 1 - 5. Basically it shows that
it scales down the value therefore brightening the lower intensity values. 
Although this depends on the the scale value used. If a lower intensity scale 
value is used such as 2 for an 8 bit image, this result isn't shown. 

"""
import cv2


print('Item image' , img.min() , img.max())
def log_transformations(item , no_constant = False):
    
    item = item.astype(np.float32)
    
    if no_constant:
        result = np.log(item + 1)
        item = np.array(result, dtype = np.uint8)
        print(item.min() , item.max())
        return item
    
    c = 255 /np.log(1 + np.max(item))
    log_image =  c * (np.log(item + 1))
    item = np.array(log_image, dtype = np.uint8)
    print('Log Transformations')
    print(item)
    return item


log_transformed_on_original = log_transformations(img)
cv2.imshow('Log Transformation' , log_transformed_on_original)

log_transformed_on_inverse = log_transformations(inverse_img , no_constant=True)
cv2.imshow('Log Transformation on Inverse' , log_transformed_on_inverse)


"""
For the Gamma transformations, it is based on the idea higher power transformations

of a range of values lead to higher std. Hence, the higher the gamma, the brightening

of the higher pixel intensity and the lower ones mean the brightening of the lower intensity.
Typically less than zero is used for brightening for lower pixel intensity 

"""

def gamma_transformations(item , gamma = 0.5):
    
    item = item.astype(np.float32)
    result = np.array(255*(item / 255) ** gamma, dtype = 'uint8')
    print('Gamma array' , result)
    return result


#Testing the gamma transformation to enhance dark image

gamma_transformed_image = gamma_transformations(img)
cv2.imshow('Gamma Transformed Image' , gamma_transformed_image)

img2 = cv2.imread('gaussianNoiseImg.tif')

def averaging_filter(item):
    
    result = cv2.blur(item , (5 , 5))
    return result


averaging_filter_img = averaging_filter(img2)
cv2.imshow('Average Filtered Image' , img2)

def gaussian_filter(item , std = 0):
    
    result = cv2.GaussianBlur(item , (5 , 5) , std)
    return result
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                
gaussian_filter_img = gaussian_filter(img2)
cv2.imshow('Gaussian Filtered Image' , gaussian_filter_img)

def median_blur(item , threshold_number = 1):
    
    result = cv2.medianBlur(img , threshold_number)
    return result


median_blur_img = median_blur(img2)
cv2.imshow('Median Blur image' , median_blur_img)

median_blur_img_3 = median_blur(img2 , threshold_number=3)
cv2.imshow('Median Blur image 3' , median_blur_img_3)

cv2.imshow('Median Blur image 7' , median_blur(img2 , threshold_number=7))
    
cv2.waitKey(0)