import scipy.io

try:
    mat = scipy.io.loadmat('dataset63.mat')
    print("Keys:", mat.keys())
    if 'X' in mat:
        print("X shape:", mat['X'].shape)
    if 'y' in mat:
        print("y shape:", mat['y'].shape)
except Exception as e:
    print("Error:", e)
