import cv2
import numpy as np
#

# Load the image
img = cv2.imread('images/img01.jpg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
largest_contour = max(contours, key=cv2.contourArea)
epsilon = 0.04 * cv2.arcLength(largest_contour, True)
approx = cv2.approxPolyDP(largest_contour, epsilon, True)
epsilon = 0.04 * cv2.arcLength(largest_contour, True)
approx = cv2.approxPolyDP(largest_contour, epsilon, True)

# Compute the homography for image transformation
pts1 = np.float32([approx[0][0], approx[1][0], approx[2][0], approx[3][0]])
pts2 = np.float32([[0, 0], [0, img.shape[0]], [img.shape[1], img.shape[0]], [img.shape[1], 0]])

# Compute the transformation matrix
M = cv2.getPerspectiveTransform(pts1, pts2)

# Compute the inverse transformation matrix
M_inv = np.linalg.inv(M)

# Create a new image for the rectified document
rectified_image = np.zeros_like(img)

# Loop over each pixel in the rectified image
for y in range(rectified_image.shape[0]):
    for x in range(rectified_image.shape[1]):
        # Compute the corresponding pixel in the original image
        p = np.array([x, y, 1])
        p_orig = np.dot(M_inv, p)
        p_orig /= p_orig[2]
        x_orig, y_orig = int(p_orig[0]), int(p_orig[1])
        
        # Copy the pixel value from the original image to the rectified image
        if x_orig >= 0 and x_orig < img.shape[1] and y_orig >= 0 and y_orig < img.shape[0]:
            rectified_image[y, x] = img[y_orig, x_orig]

cv2.imwrite('rectified_document.jpg', rectified_image)
cv2.namedWindow('Rectified Document', cv2.WINDOW_NORMAL)
cv2.imshow('Rectified Document', cv2.resize(rectified_image, (800, 600)))
cv2.waitKey(0)
cv2.destroyAllWindows()
