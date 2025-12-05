import cv2
import numpy as np

car_img = cv2.imread('car.png' , cv2.IMREAD_GRAYSCALE)

def get_image_dimensions(img):
    
    height, width = img.shape
    
    print('Height : ' , height)
    print('Width :' , width)
    

get_image_dimensions(car_img)

car_img = cv2.resize(car_img, (0, 0), fx=0.5, fy=0.5)

def gaussianFiltering(img , kernel = (5 , 5)):
    blur = cv2.GaussianBlur(img, kernel , 1)
    return blur

def bilaterialFilter(img , color = 75 , space = 75):
    return cv2.bilateralFilter(img, d=9, sigmaColor=color, sigmaSpace=space)

def prettwiseEdgeDetection(img , 
                          ddepth = -1 , 
                          kernelx = np.array([[-1, 0, 1],
                                     [-1, 0, 1],
                                     [-1, 0, 1]] , dtype = np.float32),
                           
                           kernely = np.array([[ 1,  1,  1],
                                           [ 0,  0,  0],
                                           [-1, -1, -1]] , dtype = np.float32)
                                         
                           ):
    if img is None:
        raise ValueError("Image is None. Check file path.")
        
        
    px = cv2.filter2D(img, ddepth, kernelx)
    py = cv2.filter2D(img, ddepth, kernely)
    
    px = px.astype(np.float32)
    py = py.astype(np.float32)

    prewitt = cv2.sqrt(px**2 + py**2)  # safe alternative to addWeighted + sqrt

    # Optional: convert to uint8 for display
    prewitt = cv2.convertScaleAbs(prewitt)
    
    return prewitt



def sobelDetector(img):

# Load image in grayscal
     
    # Apply Sobel operator
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)  # Horizontal edges
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)  # Vertical edges
     
    # Compute gradient magnitude
    gradient_magnitude = cv2.magnitude(sobelx, sobely)
     
    # Convert to uint8
    gradient_magnitude = cv2.convertScaleAbs(gradient_magnitude)
     
    # Display result
    
    return gradient_magnitude


  

cv2.imshow('Grayscaled Image of the Colored Car image', car_img)

car_img = gaussianFiltering(car_img)

bi_img = bilaterialFilter(car_img)

print('Yes')

prettwise_img = prettwiseEdgeDetection(bi_img)

sobel_img = sobelDetector(car_img)

def cannyEdgeDetection(img , lower_threshold = 50 , higher_threshold = 150):
    
    edges = cv2.Canny(img, lower_threshold, higher_threshold)
    
    return edges

canny_img = cannyEdgeDetection(car_img)


def houghLinesTransformation(edges , img):
    img_copy = img.copy()
    
    lines = cv2.HoughLines(edges, 1, np.pi/180, 150)  # rho=1, theta=1°, threshold=150

    if lines is not None:
        for rho, theta in lines[:,0]:
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a*rho
            y0 = b*rho
            x1 = int(x0 + 1000*(-b))
            y1 = int(y0 + 1000*(a))
            x2 = int(x0 - 1000*(-b))
            y2 = int(y0 - 1000*(a))
            cv2.line(img_copy, (x1,y1), (x2,y2), (0,0,255), 2)
            
    return img_copy
            
def probablisticHoughLineTransformation(edges , img):
    
    img_copy = img.copy()
    
    lines_p = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=50, maxLineGap=10)
    if lines_p is not None:
        for x1, y1, x2, y2 in lines_p[:,0]:
            cv2.line(img_copy, (x1,y1), (x2,y2), (0,255,0), 2)
            
    
    return img_copy
    


#cv2.imshow('Gaussian Blurred Grayscaled Image of the Colored Car image', car_img)

hough_img = houghLinesTransformation(canny_img, car_img)

prob_hough_img = probablisticHoughLineTransformation(canny_img , car_img)

ret, otsu_thresh = cv2.threshold(car_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


def meanAdaptiveThresholding(img):
    
    adaptive_mean = cv2.adaptiveThreshold(
    img, 255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY,
    blockSize=11,  # neighborhood size
    C=2            # constant subtracted from mean
    )
    
    return adaptive_mean

def gaussAdaptiveThresholding(img):
    
    adaptive_gauss = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=11,
        C=2
    )
    
    return adaptive_gauss


mean_adaptive_thres_img = meanAdaptiveThresholding(car_img)

gauss_adaptive_thres_img = gaussAdaptiveThresholding(car_img)

cv2.imshow('Bilaterial Blurred Grayscaled Image of the Colored Car image', car_img)

cv2.imshow('Prettwise Edge Detection Image' , sobel_img)

cv2.imshow('Canny Wise Edge Detection Image' , canny_img)

cv2.imshow('Hough Line transformation' , hough_img)

cv2.imshow('Probablistic Hough Transformation' , prob_hough_img)

cv2.imshow("Otsu Threshold", otsu_thresh)

cv2.imshow("Adaptive Mean", mean_adaptive_thres_img)
cv2.imshow("Adaptive Gaussian", gauss_adaptive_thres_img)




cv2.waitKey(10000)
cv2.destroyAllWindows()