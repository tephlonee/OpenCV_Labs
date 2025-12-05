import numpy as np
import cv2


binary_img = cv2.imread("img1.tif", cv2.IMREAD_GRAYSCALE)

greyscale_img = cv2.imread("img2.tif" , cv2.IMREAD_GRAYSCALE)


def get_structuring_element(size , shape =cv2.MORPH_ELLIPSE):
    
    img = cv2.getStructuringElement(shape , size)
    
    return img


ellipsE_structure = get_structuring_element((5 , 5))


_, greyscale_img = cv2.threshold(greyscale_img, 127, 255, cv2.THRESH_BINARY)

    
greyscale_eroded_image = cv2.erode(greyscale_img , ellipsE_structure)

cv2.imshow('Greyscale Eroded Image' , greyscale_eroded_image)

greyscale_dilated_image = cv2.dilate(greyscale_img , ellipsE_structure)

greyscale_opened_image = cv2.morphologyEx(greyscale_img, cv2.MORPH_OPEN, ellipsE_structure)

greyscale_closed_image = cv2.morphologyEx(greyscale_img, cv2.MORPH_CLOSE, ellipsE_structure)

greyscale_hit_miss_image = cv2.morphologyEx(greyscale_img, cv2.MORPH_HITMISS, ellipsE_structure)

cv2.imshow('Greyscale dilated Image' , greyscale_dilated_image)
cv2.imshow('Greyscale opened image' , greyscale_opened_image)
cv2.imshow('Greyscale closed image' ,  greyscale_closed_image)
cv2.imshow('Greyscale Hit or Miss image' , greyscale_hit_miss_image)



def getContours(img):
    contours, hierarchy = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
        
    return cnt

def getBoundaryBoxes(cnt , img):

    x, y, w, h = cv2.boundingRect(cnt)

    leftmost   = (x, y + h//2)
    rightmost  = (x + w, y + h//2)
    topmost    = (x + w//2, y)
    bottommost = (x + w//2, y + h)
    
    print("Leftmost:", leftmost)
    print("Rightmost:", rightmost)
    print("Topmost:", topmost)
    print("Bottommost:", bottommost)

# -------------------------------
# 2. WIDTH & HEIGHT
# -------------------------------
    width  = rightmost[0] - leftmost[0]
    height = bottommost[1] - topmost[1]

    print("Width:", width)
    print("Height:", height)

# -------------------------------
# 3. CENTROID (using moments)
# -------------------------------
    M = cv2.moments(cnt)

    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = 0, 0  # fallback

    print("Centroid:", (cx, cy))
    
    
    output = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
#Bounding box
    cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 255), 2)


    #cv2.circle(output, leftmost,   5, (0, 0, 255), -1)
    #cv2.circle(output, rightmost,  5, (0, 0, 255), -1)
    #cv2.circle(output, topmost,    5, (0, 255, 0), -1)
    #cv2.circle(output, bottommost, 5, (0, 255, 0), -1)
    cv2.circle(output, (cx, cy),   5, (255, 0, 0), -1)
    
    cv2.imshow("Contour Image", output)
    

cnt = getContours(greyscale_opened_image)

getBoundaryBoxes(cnt , greyscale_img)


cv2.waitKey(0)