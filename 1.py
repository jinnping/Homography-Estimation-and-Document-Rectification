import numpy as np
from scipy import linalg
import cv2

def get_sift_correspondences(img1, img2):
    '''
    Input:
        img1: numpy array of the first image
        img2: numpy array of the second image

    Return:
        points1: numpy array [N, 2], N is the number of correspondences
        points2: numpy array [N, 2], N is the number of correspondences
    '''
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    matcher = cv2.BFMatcher()
    matches = matcher.knnMatch(des1, des2, k=2)
    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    good_matches = sorted(good_matches, key=lambda x: x.distance)
    points1 = np.array([kp1[m.queryIdx].pt for m in good_matches])
    points2 = np.array([kp2[m.trainIdx].pt for m in good_matches])
    
    img_draw_match = cv2.drawMatches(img1, kp1, img2, kp2, good_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imshow('match', img_draw_match)
    cv2.waitKey(0)
    return points1, points2

def get_homography(points1, points2):
    '''
    Input:
        points1: numpy array [N, 2], N is the number of correspondences
        points2: numpy array [N, 2], N is the number of correspondences

    Return:
        H: numpy array [3, 3], homography matrix
    '''
    A = []
    for i in range(points1.shape[0]):
        x, y = points1[i]
        u, v = points2[i]
        A.append([x, y, 1, 0, 0, 0, -u*x, -u*y, -u])
        A.append([0, 0, 0, x, y, 1, -v*x, -v*y, -v])
    A = np.asarray(A)
    _, _, V = linalg.svd(A)
    H = V[-1].reshape((3, 3))
    return H

def get_normalized_homography(points1, points2):
    '''
    Input:
        points1: numpy array [N, 2], N is the number of correspondences
        points2: numpy array [N, 2], N is the number of correspondences

    Return:
        H: numpy array [3, 3], homography matrix
    '''
    # Normalize the points
    mean1 = np.mean(points1, axis=0)
    mean2 = np.mean(points2, axis=0)
    std1 = np.std(points1, axis=0)
    std2 = np.std(points2, axis=0)
    T1 = np.array([[1/std1[0], 0, -mean1[0]/std1[0]],
                   [0, 1/std1[1], -mean1[1]/std1[1]],
                   [0, 0, 1]])
    print("This is T1")
    valueT1 = T1[0]
    print(valueT1)

    T2 = np.array([[1/std2[0], 0, -mean2[0]/std2[0]],
                   [0, 1/std2[1], -mean2[1]/std2[1]],
                   [0, 0, 1]])
    

    points1_norm = np.dot(T1, np.concatenate((points1.T, np.ones((1, points1.shape[0]))), axis=1))
    points2_norm = np.dot(T2, np.concatenate((points2.T, np.ones((1, points2.shape[0]))), axis=1))

    
    # Compute homography
    A = []
    for i in range(points1_norm.shape[1]):
        x, y = points1_norm[0, i], points1_norm[1, i]
        u, v = points2_norm[0, i], points2_norm[1, i]
        A.append([x, y, 1, 0, 0, 0, -u*x, -u*y, -u])
        A.append([0, 0, 0, x, y, 1, -v*x, -v*y, -v])
    A = np.asarray(A)

    _, _, V = linalg.svd(A)
    H_norm = V[-1].reshape((3, 3))

    print(H_norm)

    # Denormalize
    H = np.dot(linalg.inv(T2), np.dot(H_norm, T1))
    return H

if __name__ == '__main__':

    img1 = cv2.imread('images/1-0.png')
    img2 = cv2.imread('images/1-1.png')
    img3 = cv2.imread('images/1-2.png')


    gt_points1 = np.load('groundtruth_correspondences/correspondence_01.npy')
    gt_points2 = np.load('groundtruth_correspondences/correspondence_02.npy')
    #

    gt_points1 = np.array(gt_points1, dtype='int32')
    print("This is gt_points1")
    # print(gt_points1)
    gt_points1 = gt_points1.astype('int16') # convert the data type of gt_points1 to int16
    print(gt_points1)          # Displays the data for the array. 
    gt_points1 = np.transpose(gt_points1, (0, 2, 1)) # Transpose the array to have the third dimension at index 1
    print(gt_points1.shape)    # Prints the shape of gt_points1
    # (100, 3)              # The third dimension is removed

    p_s = gt_points1.shape[0]
    print("This is p_s")
    print(p_s)
    
    k_values = [4, 8, 20]
    for k in k_values:
        points1, points2 = get_sift_correspondences(img1, img2)
        H = get_homography(points1[:k], points2[:k])

        gt_points1_k = gt_points1[:k]
        gt_points2_k = gt_points2[:k]
        gt_points1_k = np.concatenate((gt_points1_k, np.ones((k, 1))), axis=2)

        # Reshape gt_points2_k to have 3 dimensions
        gt_points2_k = np.concatenate((gt_points2_k, np.ones((k, 1))), axis=2)
        gt_points2_k_reproj = np.dot(H, gt_points1_k.T).T
        gt_points2_k_reproj /= gt_points2_k_reproj[:, 2].reshape(-1, 1)
        reproj_error = np.linalg.norm(gt_points2_k - gt_points2_k_reproj[:, :2], axis=2).mean()
        print(f'k={k}, reprojection error={reproj_error}')

        H_norm = get_normalized_homography(points1[:k], points2[:k])
        gt_points2_k_reproj_norm = np.dot(H_norm, gt_points1_k.T).T
        gt_points2_k_reproj_norm /= gt_points2_k_reproj_norm[:, 2].reshape(-1, 1)
        reproj_error_norm = np.linalg.norm(gt_points2_k - gt_points2_k_reproj_norm[:, :2], axis=2).mean()
        print(f'k={k}, normalized reprojection error={reproj_error_norm}')
